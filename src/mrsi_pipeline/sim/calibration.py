"""``mrsi-bias calibration``: is LCModel's %SD honest after each processing choice?

LCModel derives %SD (its Cramér-Rao bound) assuming the fitted spectral points
carry independent noise. Anything that correlates the noise across points makes
the bound too small — the fit *looks* more precise than it is. Spectral
apodisation does this by construction, which is why the pipeline never
apodizes (CLAUDE.md; recon-plan §2.4a). Post-zero-fill ECC is the alternative
this project relies on, and recon-plan §2.4c *estimated* that it too
understates %SD, by ~1.14x, because the noise variance steps down where the
residual water dies. Neither was ever measured against a known answer.

This measures it. One noiseless phantom (real eddy transient, per-voxel B0,
residual water) gets ``replicates`` independent noise draws; every draw goes
through every **arm** (a processing chain); every arm's fits are scored by the
**calibration ratio**::

    mean over draws of LCModel's reported SD   (pct_sd / 100 x concentration)
    ---------------------------------------------------------------------------
    SD across draws of the concentration itself

1 means %SD is honest; below 1 means it is understated. Concentration and
lineshape biases are scored alongside, against the truth and against each
arm's own noiseless fit.

🔑 **Apodisation and truncation exist here and nowhere else.** They are
experiment arms, the thing being shown to fail; the recon has no option for
them and must not gain one.

⚠️ **%SD is an integer** in LCModel's output. Averaged over hundreds of draws
the rounding mostly cancels, but a metabolite whose mean %SD is below
:data:`ROUNDING_FLOOR_PCT` is flagged as rounding-limited, not reported plain.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from ..recon.ecc import ECCSettings
from ..recon.fermi import DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT, sage_parameters
from .arm1 import truth_ratios
from .phantom import (DEFAULT_TAPER_PPM, EDDY_COMMON_RAD, EDDY_SPREAD_RAD, EDDY_TAU_S,
                      LOCALISATION_PPM, MIN_WATER_RATIO_FOR_ECC, _phase_encode_noise,
                      build_phantom, eddy_transient)
from .truth import GroundTruth

#: The in-vivo median linewidth (Voigt input, ppm) — RH: one condition first.
DEFAULT_LINEWIDTH_PPM = 0.05
#: Per-voxel LCModel S/N the noise is calibrated to: the study's typical value.
DEFAULT_TARGET_SNR = 8.0
#: Residual water as a multiple of the metabolite peak, as arm 1 and sim_pfile.
WATER_RATIO = 27.0
#: Between-sub-voxel B0 SD (Hz), measured on testcsi53 (build_phantom docstring).
B0_SD_HZ = 2.21
#: Seeds for the fixed field (B0 offsets, eddy amplitudes). Independent of the
#: noise seeds, which are the replicate indices.
FIELD_SEED = 11
#: Truncation control: zero the FID after this (recon-plan §2.4a used 200 ms).
TRUNCATE_MS = 200.0
#: Below this mean %SD, LCModel's integer rounding is a material share of the SD.
ROUNDING_FLOOR_PCT = 5.0
#: LCModel's "could not determine" sentinel.
UNDEFINED_SD = 999.0
#: Metabolites scored. Combinations as the pipeline reports them.
SCORED = ("NAA+NAAG", "Cre+PCr", "Glu", "Gln", "GPC+Pch", "MYO", "NAA", "Glu+Gln")


def scored_truth(truth: GroundTruth) -> dict[str, float]:
    """Truth ratios to Cre+PCr under the names LCModel reports, combinations
    included. PCh is zero in this truth, so GPC+Pch is GPC's (as check_sim_truth)."""
    r = dict(truth_ratios(truth))
    a = truth.amplitudes
    den = a["Cre"] + a["PCr"]
    r["Cre+PCr"] = 1.0
    r["NAA+NAAG"] = (a.get("NAA", 0.0) + a.get("NAAG", 0.0)) / den
    r["GPC+Pch"] = (a.get("GPC", 0.0) + a.get("PCh", a.get("Pch", 0.0))) / den
    return r


# --- the arms ------------------------------------------------------------------


def lorentzian(fids: np.ndarray, lb_hz: float, dwell: float) -> np.ndarray:
    """Exponential line broadening by ``lb_hz`` (adds that Lorentzian FWHM)."""
    t = np.arange(fids.shape[-1]) * dwell
    return fids * np.exp(-np.pi * lb_hz * t)


def gaussian(fids: np.ndarray, gb_hz: float, dwell: float) -> np.ndarray:
    """Gaussian broadening by ``gb_hz`` (adds that Gaussian FWHM)."""
    t = np.arange(fids.shape[-1]) * dwell
    return fids * np.exp(-(np.pi * gb_hz * t) ** 2 / (4.0 * np.log(2.0)))


def truncate(fids: np.ndarray, t_ms: float, dwell: float) -> np.ndarray:
    """Zero every point after ``t_ms``; the length is kept, as a zero-fill would."""
    out = np.array(fids, copy=True)
    out[..., int(round(t_ms * 1e-3 / dwell)):] = 0
    return out


@dataclass(frozen=True)
class Arm:
    """One processing chain: a recon kind, then an optional post-step."""

    name: str
    recon: str                                  # key into RECON_KINDS
    post: Callable[[np.ndarray, float], np.ndarray] | None = None
    describe: str = ""


def recon_kwargs(kind: str, cutoff: float, kt: float, field=None) -> dict:
    """``Phantom.reconstruct`` keyword arguments for a recon kind.

    Fermi 75/40 in every kind, so the arms differ only in ECC placement and
    reference. ``ecc`` is ECC on the acquired (nominal) grid; ``ecc_zf`` is
    after zero-fill, the pipeline's default.
    """
    base = dict(fermi=True, fermi_cutoff=cutoff, fermi_kt=kt)
    if kind == "none":
        return base
    if kind == "nominal":
        return {**base, "ecc": ECCSettings(extrapolation="linear", reference="brick")}
    if kind == "zf_brick":
        return {**base, "ecc_zf": ECCSettings(extrapolation="linear", reference="brick")}
    if kind == "zf_smooth":
        return {**base, "ecc_zf": ECCSettings(extrapolation="linear", reference="smooth")}
    if kind.startswith("kirchner_"):
        # recon/overdiscrete.py: fine-grid alignment + Gaussian target SRF (PSF
        # matched to Fermi 75/40), then brick ECC on the output.
        from ..recon.overdiscrete import OverdiscreteSettings
        source = {"kirchner_nob0": "none", "kirchner_water": "water",
                  "kirchner_true": "given", "kirchner_ecc64": "ecc"}[kind]
        if source == "given" and field is None:
            raise ValueError("kirchner_true needs the phantom's fine-grid field "
                             "(build_setup(intravoxel_field=True))")
        return dict(spatial="kirchner", overdiscrete=OverdiscreteSettings(b0_source=source),
                    field_hz=field if source == "given" else None,
                    ecc_zf=ECCSettings(extrapolation="linear", reference="brick"))
    if kind in MC_KINDS:
        return mc_recon_kwargs(kind, cutoff, kt)
    if kind in SUM_ORDER_KINDS:
        # Their own chain (sim/sum_order.py); recorded for the manifest only.
        return {"sum_order": kind}
    raise ValueError(f"unknown recon kind {kind!r}")


from .sum_order import SUM_ORDER_KINDS  # noqa: E402

#: Spatial polynomial degrees offered as simulation arms.
POLY_ORDERS = (2, 4, 6)

#: Multi-coil kinds (``sim/multicoil.py``): the recon CLI's own settings, coil
#: stage included. Per-coil ECC uses the taper reference, as the CLI does when
#: the post-ZF reference is smooth; the Kirchner output ECC is always brick.
MC_KINDS = ("mc_none", "mc_default", "mc_brick", "mc_pcoff", "mc_prewhite",
            "mc_ecc64", "mc_ecc64_pcoff", "mc_kirchner_water",
            "mc_ecc64_smooth", "mc_ecc64_smooth_pcoff", "mc_kirchner_smooth",
            # Coello-style polynomial references (recon/ecc.spatiotemporal_phase),
            # orders 2/4/6: Fermi path and ECC at 64, per-coil ECC on (taper).
            *(f"mc{path}_poly{o}{v}" for path in ("", "_ecc64") for o in POLY_ORDERS
              for v in ("", "_eddy")),
            # Where the polynomial can act (2026-10-11): with per-coil ECC on, the
            # post-ZF stage sees ~0.03 rad of phase and any reference is inert.
            # "_pcoff": Coello-faithful, per-coil ECC off, post-ZF poly only.
            # "_pcpoly": the polynomial at the per-coil stage too (each coil's
            # weak water borrowing the field's spatial smoothness).
            *(f"mc{stage}_poly{o}{v}" for stage in ("_pcoff", "_pcpoly") for o in POLY_ORDERS
              for v in ("", "_eddy")))


def mc_recon_kwargs(kind: str, cutoff: float, kt: float) -> dict:
    """``reconstruct_coils`` keyword arguments for a multi-coil kind."""
    from ..recon.overdiscrete import OverdiscreteSettings

    smooth = ECCSettings(extrapolation="linear", reference="smooth")
    brick = ECCSettings(extrapolation="linear", reference="brick")
    per_coil = ECCSettings(extrapolation="linear", reference="taper")
    fermi = dict(fermi=True, fermi_cutoff=cutoff, fermi_kt=kt)

    def kirchner(source, ref="brick", order=4):
        # ``ref``: the fine-grid ECC (the "ecc" source) and the output ECC.
        out_ecc = {"brick": brick, "smooth": smooth}.get(ref) or ECCSettings(
            extrapolation="linear", reference=ref, poly_order=order)
        return dict(spatial="kirchner",
                    overdiscrete=OverdiscreteSettings(b0_source=source, ecc_reference=ref,
                                                      ecc_poly_order=order),
                    ecc_zf=out_ecc)

    if "_poly" in kind:
        # mc[_ecc64|_pcoff|_pcpoly]_poly<order>[_eddy]
        stem, _, rest = kind.rpartition("_poly")
        order = int(rest.split("_")[0])
        ref = "poly_eddy" if rest.endswith("_eddy") else "poly"
        zf = ECCSettings(extrapolation="linear", reference=ref, poly_order=order)
        if stem == "mc_ecc64":
            return {**kirchner("ecc", ref, order), "ecc_per_coil": per_coil}
        if stem == "mc_pcoff":
            return {**fermi, "ecc_zf": zf}
        if stem == "mc_pcpoly":
            return {**fermi, "ecc_per_coil": zf, "ecc_zf": zf}
        return {**fermi, "ecc_per_coil": per_coil, "ecc_zf": zf}
    return {
        "mc_none": fermi,
        "mc_default": {**fermi, "ecc_zf": smooth, "ecc_per_coil": per_coil},
        "mc_brick": {**fermi, "ecc_zf": brick, "ecc_per_coil": brick},
        "mc_pcoff": {**fermi, "ecc_zf": smooth},
        "mc_prewhite": {**fermi, "ecc_zf": smooth, "ecc_per_coil": per_coil,
                        "prewhiten": True},
        "mc_ecc64": {**kirchner("ecc"), "ecc_per_coil": per_coil},
        "mc_ecc64_pcoff": kirchner("ecc"),
        "mc_kirchner_water": {**kirchner("water"), "ecc_per_coil": per_coil},
        # Brick-free overdiscrete (RH, 2026-10-10): smooth everywhere.
        "mc_ecc64_smooth": {**kirchner("ecc", "smooth"), "ecc_per_coil": per_coil},
        "mc_ecc64_smooth_pcoff": kirchner("ecc", "smooth"),
        "mc_kirchner_smooth": {**kirchner("water", "smooth"), "ecc_per_coil": per_coil},
    }[kind]


RECON_KINDS = ("none", "nominal", "zf_brick", "zf_smooth",
               "kirchner_nob0", "kirchner_water", "kirchner_true", "kirchner_ecc64",
               *MC_KINDS, *SUM_ORDER_KINDS)

ARMS: tuple[Arm, ...] = (
    Arm("none", "none", describe="no ECC"),
    Arm("ecc_nominal", "nominal", describe="ECC on the acquired grid"),
    Arm("zfecc_brick", "zf_brick", describe="post-zero-fill ECC, brick-wall reference"),
    Arm("zfecc_smooth", "zf_smooth", describe="post-zero-fill ECC, smooth reference (default)"),
    Arm("lor1", "zf_smooth", lambda f, d: lorentzian(f, 1.0, d), "default + Lorentzian 1 Hz"),
    Arm("lor2", "zf_smooth", lambda f, d: lorentzian(f, 2.0, d), "default + Lorentzian 2 Hz"),
    Arm("lor4", "zf_smooth", lambda f, d: lorentzian(f, 4.0, d), "default + Lorentzian 4 Hz"),
    Arm("gau2", "zf_smooth", lambda f, d: gaussian(f, 2.0, d), "default + Gaussian 2 Hz"),
    Arm("gau4", "zf_smooth", lambda f, d: gaussian(f, 4.0, d), "default + Gaussian 4 Hz"),
    Arm("trunc200", "zf_smooth", lambda f, d: truncate(f, TRUNCATE_MS, d),
        "default + truncation at 200 ms (known-bad control)"),
    Arm("kirchner_nob0", "kirchner_nob0",
        describe="Kirchner path, no alignment (= Gaussian k-space filter; the null)"),
    Arm("kirchner_water", "kirchner_water",
        describe="Kirchner overdiscrete, B0 from each fine sub-voxel's residual water"),
    Arm("kirchner_true", "kirchner_true",
        describe="Kirchner overdiscrete, the phantom's true field (the ceiling)"),
    Arm("kirchner_ecc64", "kirchner_ecc64",
        describe="zero-fill to 64, brick ECC per fine sub-voxel, then the same SRF"),
    # Multi-coil (--multicoil): the coil stage is part of the arm.
    Arm("mc_none", "mc_none", describe="multi-coil, no ECC anywhere"),
    Arm("mc_default", "mc_default",
        describe="multi-coil default: per-coil ECC (taper) + smooth post-ZF ECC"),
    Arm("mc_brick", "mc_brick", describe="multi-coil, per-coil + post-ZF ECC, brick"),
    Arm("mc_pcoff", "mc_pcoff", describe="multi-coil default without per-coil ECC"),
    Arm("mc_prewhite", "mc_prewhite", describe="multi-coil default + prewhitening"),
    Arm("mc_ecc64", "mc_ecc64", describe="multi-coil, ECC at 64, per-coil ECC on"),
    Arm("mc_ecc64_pcoff", "mc_ecc64_pcoff", describe="multi-coil, ECC at 64, per-coil off"),
    Arm("mc_kirchner_water", "mc_kirchner_water",
        describe="multi-coil, Kirchner with water B0, per-coil ECC on"),
    Arm("mc_ecc64_smooth", "mc_ecc64_smooth",
        describe="multi-coil, ECC at 64 with the smooth reference throughout, per-coil on"),
    Arm("mc_ecc64_smooth_pcoff", "mc_ecc64_smooth_pcoff",
        describe="multi-coil, ECC at 64 smooth throughout, per-coil off"),
    Arm("mc_kirchner_smooth", "mc_kirchner_smooth",
        describe="multi-coil, Kirchner water B0, smooth output ECC, per-coil on"),
    *(Arm(k, k, describe=("multi-coil, " + ("ECC at 64, " if "_ecc64" in k else "Fermi, ")
                          + "Coello-style polynomial reference, order "
                          + k.rpartition("_poly")[2].split("_")[0]
                          + (", eddy terms only" if k.endswith("_eddy") else "")
                          + {"mc_pcoff": ", per-coil ECC off",
                             "mc_pcpoly": ", the same polynomial at the per-coil stage"}.get(
                              k.rpartition("_poly")[0], ", per-coil on (taper)")))
      for k in MC_KINDS if "_poly" in k),
    # Before vs after a sum (sim/sum_order.py): the same correction at each
    # point in the chain, estimated or from the noiseless phantom (oracle).
    *(Arm(k, k, describe="sum order: " + k[3:].replace("_", " ")) for k in SUM_ORDER_KINDS),
)
#: The original ten arms: what a run without --arms does, unchanged.
DEFAULT_ARMS = tuple(a for a in ARMS if not a.name.startswith(("kirchner_", "mc_", "bs_")))
#: What a --multicoil run does without --arms (the polynomial arms are opt-in).
MC_ARMS = tuple(a for a in ARMS if a.name.startswith("mc_") and "_poly" not in a.name)
#: The before-vs-after-sum experiment (``--arms`` these, with --multicoil).
SUM_ORDER_ARMS = tuple(a for a in ARMS if a.name in SUM_ORDER_KINDS)


# --- estimators: which FIDs are fitted ------------------------------------------


def estimators(volume: np.ndarray, centre: int, voxels: int) -> dict[str, np.ndarray]:
    """Per-voxel FIDs (centre ``voxels`` x ``voxels``) and the summed 3x3/5x5/7x7.

    ``volume`` is ``[row, col, t]`` (``recon.voxel``). Sums are sum-then-fit,
    as arms 1-3 and the regional fits do.
    """
    out = {}
    h = voxels // 2
    for dr in range(-h, h + 1):
        for dc in range(-h, h + 1):
            out[f"voxel_r{dr:+d}c{dc:+d}"] = volume[centre + dr, centre + dc]
    for n in (3, 5, 7):
        k = n // 2
        block = volume[centre - k:centre + k + 1, centre - k:centre + k + 1]
        out[f"sum{n}x{n}"] = block.reshape(-1, block.shape[-1]).sum(axis=0)
    return out


def hsvd_region(volume: np.ndarray, centre: int, sw: float, half: int = 3) -> np.ndarray:
    """HSVD water removal on the centre 7x7 (``half`` 3: all a default estimator
    reads; 4 for ``--voxels 9``), in place of the recon CLI's call on every
    analysed sub-voxel, with its defaults."""
    from ..recon.water_removal import remove_water

    out = np.array(volume, copy=True)
    sl = slice(centre - half, centre + half + 1)
    out[sl, sl] = remove_water(volume[sl, sl], sw)
    return out


# --- fitting ---------------------------------------------------------------------


@dataclass
class Fit:
    """One LCModel fit of one estimator, in one arm, for one noise draw."""

    arm: str
    estimator: str
    replicate: int                  # -1 = the noiseless reference fit
    conc: dict[str, float]
    pct_sd: dict[str, float]
    ratio: dict[str, float]
    fwhm_ppm: float
    snr: float
    shift_ppm: float
    phase0_deg: float
    phase1_deg_per_ppm: float


def _fit(fid, tag, work: Path, *, basis: Path, hzppm, dwell, points, lcmodel):
    from ..lcmodel.control import LCModelControl
    from ..lcmodel.raw import write_raw
    from ..lcmodel.runner import run_control
    from ..lcmodel.tab import parse_tab

    raw = write_raw(work / f"{tag}.RAW", np.asarray(fid, dtype=np.complex128), tag)
    # The production template's own defaults (recon.cli builds the same).
    control = LCModelControl(basis=basis, raw=raw, title=tag, tab=work / f"{tag}.tab",
                             csv=work / f"{tag}.csv", hzpppm=hzppm, deltat=dwell,
                             nunfil=points)
    control.write(work / f"{tag}.CONTROL")
    run_control(control, binary=lcmodel)
    return parse_tab(control.tab)


def _to_fit(arm, estimator, replicate, tab) -> Fit:
    by = {c.metabolite: c for c in tab.concentrations}
    return Fit(arm, estimator, replicate,
               conc={m: c.concentration for m, c in by.items()},
               pct_sd={m: c.pct_sd for m, c in by.items()},
               ratio={m: c.ratio for m, c in by.items()},
               fwhm_ppm=tab.fwhm_ppm, snr=tab.snr, shift_ppm=tab.data_shift_ppm,
               phase0_deg=tab.phase0_deg, phase1_deg_per_ppm=tab.phase1_deg_per_ppm)


# --- the experiment ----------------------------------------------------------------


@dataclass
class Setup:
    """The noiseless phantom and everything needed to draw and process noise."""

    phantom: object
    reference: float                 # |k-space| max of the water-free build
    size: int
    centre: int
    cutoff: float
    kt: float
    dwell: float
    points: int
    hzppm: float
    meta: dict = field(default_factory=dict)
    #: The phantom's continuous B0 field on its fine grid (Hz), when built with
    #: intravoxel variation; what kirchner_true aligns with.
    true_field: np.ndarray | None = None
    #: Multi-coil (``sim/multicoil.py``): the array model, and the template's
    #: layout and geometry that ``reconstruct_coils`` needs. ``phantom.kspace``
    #: is then (n_coils, nx, ny, t).
    coils: object | None = None
    layout: object | None = None
    geometry: object | None = None
    #: A second water pool (n_coils, nx, ny, t) whose encodes are rotated by a
    #: per-draw random phase of SD ``pool_jitter_rad`` (pulsatile CSF).
    pool_kspace: np.ndarray | None = None
    pool_jitter_rad: float = 0.0
    #: The moving tissue compartment (n_coils, nx, ny, t) and its per-draw
    #: encode jitter; a global jitter rotates every compartment.
    moving_kspace: np.ndarray | None = None
    deep_jitter_rad: float = 0.0
    global_jitter_rad: float = 0.0
    #: HSVD water removal before fitting (the recon default). Off leaves the
    #: residual water in, to separate the water removal's own effect.
    hsvd: bool = True

    @property
    def multicoil(self) -> bool:
        return self.coils is not None


def build_setup(truth: GroundTruth, *, basis, points: int, dwell: float, hzppm: float,
                linewidth_ppm: float = DEFAULT_LINEWIDTH_PPM,
                matrix=(16, 16), fov_mm=(160.0, 160.0), box_mm=(45.0, 50.0),
                eddy_scale: float = 1.0, b0_sd_hz: float = B0_SD_HZ,
                taper_ppm: float = DEFAULT_TAPER_PPM,
                intravoxel_field: bool = False, oversample: int = 4,
                coils=None, layout=None, geometry=None,
                csf_fraction: np.ndarray | None = None, suppression: str = "default",
                pool_jitter_rad: float = 0.0, coil_freq_sd_hz: float = 0.0,
                motion_fraction: np.ndarray | None = None, deep_jitter_rad: float = 0.0,
                global_jitter_rad: float = 0.0, hsvd: bool = True) -> Setup:
    """One noiseless phantom with a real eddy transient, per-voxel B0 and residual
    water at :data:`WATER_RATIO`. Built once; every draw and arm reuses it.

    ``coils`` (a :class:`~mrsi_pipeline.sim.multicoil.CoilModel`) builds it per
    channel instead; ``layout``/``geometry`` are then the template's.

    ``csf_fraction`` (on the fine grid; multi-coil only) splits the object into
    tissue and a CSF water pool (``multicoil.csf_pool_kspace``), with residual
    water per ``multicoil.SUPPRESSION[suppression]`` and a per-draw encode jitter
    of SD ``pool_jitter_rad`` on the pool (pulsation).
    """
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT, matrix[0])
    rng = np.random.default_rng(FIELD_SEED)
    if intravoxel_field:
        # A continuous field on a 4x object grid, with the same between-voxel SD:
        # the only kind of field an overdiscrete correction can do better on.
        from .phantom import smooth_field
        grid = (matrix[0] * oversample, matrix[1] * oversample)
        offsets = smooth_field(grid, fov_mm, between_voxel_sd_hz=b0_sd_hz,
                               acquired=matrix, seed=FIELD_SEED)
    else:
        offsets = rng.normal(0.0, b0_sd_hz, size=matrix) if b0_sd_hz else None
    eddy = (eddy_transient(matrix, points, dwell, spread_rad=eddy_scale * EDDY_SPREAD_RAD,
                           seed=FIELD_SEED) if eddy_scale else None)
    common = dict(matrix=matrix, fov_mm=fov_mm, box_mm=box_mm, points=points,
                  dwell=dwell, hzppm=hzppm, metabolite_ppm=LOCALISATION_PPM,
                  basis=basis, taper_ppm=taper_ppm, target_ppm=linewidth_ppm,
                  b0_offsets=offsets, eddy_phase=eddy,
                  oversample=oversample if intravoxel_field else 1)
    # Two passes, as arm 1: water_ratio is measured against the metabolite peak.
    unit = build_phantom(truth, water_amplitude=1e6, **common).meta["water_ratio"]
    sens = per_coil_hz = None
    if coils is not None:
        sens = coils.fine(oversample if intravoxel_field else 1)
        if coil_freq_sd_hz:
            from .multicoil import coil_offsets
            per_coil_hz = coil_offsets(coils.n_coils, sens.shape[1:], fov_mm, matrix,
                                       sd_hz=coil_freq_sd_hz, seed=FIELD_SEED)
    water_amplitude = WATER_RATIO * 1e6 / unit
    pool = None
    if csf_fraction is not None:
        from .multicoil import SUPPRESSION, csf_pool_kspace
        from .phantom import shared_gaussian_hz
        if coils is None or not intravoxel_field:
            raise ValueError("a CSF pool needs the multi-coil, fine-grid phantom")
        dose = SUPPRESSION[suppression]
        pool = csf_pool_kspace(
            csf_fraction, water_amplitude=water_amplitude * dose["tissue"],
            share=dose["csf_share"], matrix=matrix, fov_mm=fov_mm, box_mm=box_mm,
            points=points, dwell=dwell,
            gaussian_hz=shared_gaussian_hz(truth, target_ppm=linewidth_ppm, hzppm=hzppm,
                                           points=points, dwell=dwell, basis=basis),
            eddy_phase=eddy, b0_offsets=offsets, coil_sensitivity=sens, factor=oversample)
        water_amplitude *= dose["tissue"]
        common = {**common, "tissue_fraction": 1.0 - csf_fraction}
    moving = None
    if motion_fraction is not None:
        # Tissue motion (Greitz 1992): the tissue splits into a moving
        # compartment (motion_fraction, e.g. the subcortical map) and a static
        # one; each draw rotates the moving one's encodes by its own phase.
        if coils is None or not intravoxel_field:
            raise ValueError("tissue motion needs the multi-coil, fine-grid phantom")
        tf = np.asarray(common.get("tissue_fraction", 1.0), dtype=float)
        m = np.clip(np.asarray(motion_fraction, dtype=float), 0.0, 1.0)
        moving = build_phantom(truth, water_amplitude=water_amplitude, coil_sensitivity=sens,
                               coil_offsets_hz=per_coil_hz,
                               **{**common, "tissue_fraction": tf * m}).kspace
        common = {**common, "tissue_fraction": tf * (1.0 - m)}
    phantom = build_phantom(truth, water_amplitude=water_amplitude,
                            coil_sensitivity=sens, coil_offsets_hz=per_coil_hz, **common)
    assert phantom.meta["water_ratio"] >= MIN_WATER_RATIO_FOR_ECC
    # The reference scale is the WHOLE object's, whatever the compartments.
    ref_common = {k: v for k, v in common.items() if k != "tissue_fraction"}
    if csf_fraction is not None:
        ref_common["tissue_fraction"] = 1.0 - csf_fraction
    reference = float(np.abs(build_phantom(truth, water_amplitude=0.0,
                                           **ref_common).kspace).max())
    meta = dict(linewidth_ppm=linewidth_ppm, hsvd=hsvd, matrix=list(matrix), fov_mm=list(fov_mm),
                box_mm=list(box_mm), water_ratio=phantom.meta["water_ratio"],
                b0_sd_hz=b0_sd_hz, eddy_spread_rad=eddy_scale * EDDY_SPREAD_RAD,
                eddy_common_rad=EDDY_COMMON_RAD if eddy_scale else 0.0,
                eddy_tau_s=EDDY_TAU_S, field_seed=FIELD_SEED,
                fermi_diameter_pct=DEFAULT_DIAMETER_PCT,
                fermi_transition_pct=DEFAULT_TRANSITION_PCT, taper_ppm=taper_ppm,
                intravoxel_field=intravoxel_field,
                oversample=oversample if intravoxel_field else 1,
                multicoil=None if coils is None else dict(
                    n_coils=coils.n_coils, template=coils.source,
                    psi_mean_offdiag=float(_offdiag(coils.psi))),
                coil_freq_sd_hz=coil_freq_sd_hz,
                tissue_motion=None if moving is None and not global_jitter_rad else dict(
                    deep_jitter_rad=deep_jitter_rad, global_jitter_rad=global_jitter_rad,
                    mean_moving=None if motion_fraction is None
                    else float(np.mean(motion_fraction))),
                csf_pool=None if pool is None else dict(
                    suppression=suppression, pool_jitter_rad=pool_jitter_rad,
                    mean_csf=float(csf_fraction.mean())))
    return Setup(phantom, reference, 2 * matrix[0], matrix[0], cutoff, kt, dwell,
                 points, hzppm, meta,
                 true_field=offsets if intravoxel_field else None,
                 coils=coils, layout=layout, geometry=geometry,
                 pool_kspace=pool, pool_jitter_rad=pool_jitter_rad,
                 moving_kspace=moving, deep_jitter_rad=deep_jitter_rad,
                 global_jitter_rad=global_jitter_rad, hsvd=hsvd)


def _offdiag(psi: np.ndarray) -> float:
    d = np.sqrt(np.abs(np.diag(psi)))
    c = np.abs(psi / np.outer(d, d))
    return float(c[~np.eye(len(c), dtype=bool)].mean())


def draw_volume(setup: Setup, kind: str, replicate: int, sigma: float) -> np.ndarray:
    """Draw noise ``replicate`` (none for -1) and reconstruct; no water removal.

    The one place a draw is made, single- or multi-coil, so the fits and the
    noise-structure test see identical data.
    """
    if kind in SUM_ORDER_KINDS:
        from .sum_order import sum_order_volume
        return sum_order_volume(setup, kind, replicate, sigma)
    kwargs = recon_kwargs(kind, setup.cutoff, setup.kt, setup.true_field)
    if not setup.multicoil:
        if kind in MC_KINDS:
            raise ValueError(f"{kind} needs a multi-coil setup (--multicoil)")
        ph = setup.phantom
        if replicate >= 0:
            ph = replace(ph, kspace=ph.kspace + _phase_encode_noise(
                ph.kspace.shape, setup.reference * sigma, replicate))
        return ph.reconstruct(setup.size, **kwargs)

    from ..recon.recon import reconstruct_coils
    from .multicoil import coil_noise, coil_source, encode_jitter

    k = setup.phantom.kspace
    noise = (coil_noise(k.shape, setup.coils.chol, setup.reference * sigma, replicate)
             if replicate >= 0 else None)
    jit = replicate >= 0
    phase = (encode_jitter(k.shape[1:3], setup.pool_jitter_rad, replicate, "csf")
             if setup.pool_kspace is not None and jit else None)
    m_phase = (encode_jitter(k.shape[1:3], setup.deep_jitter_rad, replicate, "deep")
               if setup.moving_kspace is not None and jit else None)
    g_phase = (encode_jitter(k.shape[1:3], setup.global_jitter_rad, replicate, "global")
               if setup.global_jitter_rad and jit else None)
    source = coil_source(k, noise=noise, pool=setup.pool_kspace, pool_phase=phase,
                         moving=setup.moving_kspace, moving_phase=m_phase,
                         global_phase=g_phase)
    if kwargs.get("prewhiten") and noise is None:
        # Noiseless: the data's noise band is empty, so give it the true Ψ.
        from ..recon.prewhiten import NoiseStats
        kwargs = {**kwargs, "noise_stats": NoiseStats(setup.coils.psi, 0)}
    result = reconstruct_coils(source, setup.layout, setup.geometry, name="multicoil phantom",
                               hzppm=setup.hzppm, **kwargs)
    return result.volume


def _process(setup: Setup, kind: str, replicate: int, sigma: float,
             half: int = 3) -> np.ndarray:
    """Draw noise ``replicate`` (or none for -1), reconstruct, remove water."""
    volume = draw_volume(setup, kind, replicate, sigma)
    if not setup.hsvd:
        return volume
    return hsvd_region(volume, setup.centre, 1.0 / setup.dwell, half=half)


def choose_sigma(setup: Setup, *, basis_path: Path, work: Path, lcmodel=None,
                 target_snr: float = DEFAULT_TARGET_SNR, trial: float = 1e-3,
                 seeds: int = 4, workers: int = 4,
                 kind: str | None = None) -> tuple[float, float]:
    """Relative k-space noise SD giving centre-voxel LCModel S/N ~``target_snr``.

    S/N scales roughly as 1/sigma, so each step rescales sigma by the measured
    S/N over the target (median over a few seeds, default arm), until within
    5 % or three steps. Returns (sigma, the S/N it measured). ``kind`` defaults
    to the pipeline default: ``zf_smooth``, or ``mc_default`` when multi-coil.
    """
    work.mkdir(parents=True, exist_ok=True)
    kind = kind or ("mc_default" if setup.multicoil else "zf_smooth")

    def snr_at(sigma):
        def one(seed):
            vol = _process(setup, kind, 10_000 + seed, sigma)
            tab = _fit(vol[setup.centre, setup.centre], f"cal{seed}_{sigma:.3e}", work,
                       basis=basis_path, hzppm=setup.hzppm, dwell=setup.dwell,
                       points=setup.points, lcmodel=lcmodel)
            return tab.snr
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return float(np.median(list(pool.map(one, range(seeds)))))

    sigma, snr = trial, snr_at(trial)
    for _ in range(3):
        if abs(snr - target_snr) / target_snr < 0.05:
            break
        sigma *= snr / target_snr
        snr = snr_at(sigma)
    return sigma, snr


def lcmodel_version(work: Path) -> str | None:
    """The version string of the first .tab left in ``work`` (the sigma pilot's)."""
    from ..lcmodel.tab import parse_tab

    for tab in sorted(Path(work).glob("*.tab")):
        return parse_tab(tab).version or None
    return None


def run_calibration(setup: Setup, out: Path, *, basis_path: Path, sigma: float,
                    replicates: int, voxels: int = 3, arms=DEFAULT_ARMS, workers: int = 10,
                    lcmodel=None, keep_fits: bool = False, progress=None) -> list[Fit]:
    """Every arm on every draw (plus a noiseless reference per arm).

    One job = one (draw, recon kind): reconstruct and remove water once, then
    every arm built on that recon applies its post-step. The fits go to a
    separate pool, so a job with many arms does not serialise its fits.
    """
    work_root = out / "fits"
    by_kind = {k: [a for a in arms if a.recon == k] for k in RECON_KINDS}
    jobs = [(r, k) for r in range(-1, replicates) for k in RECON_KINDS if by_kind[k]]

    fit_pool = ThreadPoolExecutor(max_workers=workers)

    def fit_one(arm, est, replicate, fid, work):
        from mrs_core.lcmodel.tab import NoConcentrations

        x = arm.post(fid, setup.dwell) if arm.post else fid
        try:
            tab = _fit(x, f"{arm.name}_{est}", work, basis=basis_path, hzppm=setup.hzppm,
                       dwell=setup.dwell, points=setup.points, lcmodel=lcmodel)
        except NoConcentrations as exc:
            # One LCModel FATAL (e.g. TWOREG 4 on a noisy voxel) used to abort a
            # whole multi-hour run, and the seeded draws made a rerun fail at the
            # same fit. It is a failed fit, not a failed experiment: dropped from
            # the fits table (that draw is missing for that estimator) and counted.
            print(f"# fit failed, dropped: {arm.name} {est} r{replicate}: {exc}",
                  file=sys.stderr)
            return None
        return _to_fit(arm.name, est, replicate, tab)

    def one(job) -> list[Fit]:
        replicate, kind = job
        work = work_root / f"r{replicate}_{kind}"
        work.mkdir(parents=True, exist_ok=True)
        volume = _process(setup, kind, replicate, sigma, half=max(3, voxels // 2))
        fids = estimators(volume, setup.centre, voxels)
        futures = [fit_pool.submit(fit_one, arm, est, replicate, fid, work)
                   for arm in by_kind[kind] for est, fid in fids.items()]
        fits = [f for f in (fu.result() for fu in futures) if f is not None]
        if not keep_fits:
            shutil.rmtree(work, ignore_errors=True)
        return fits

    fits: list[Fit] = []
    # Few recon threads (each holds one volume) feeding many fit threads.
    try:
        with ThreadPoolExecutor(max_workers=max(2, min(6, workers // 3))) as pool:
            for done, batch in enumerate(pool.map(one, jobs), start=1):
                fits.extend(batch)
                if progress:
                    progress(done, len(jobs))
    finally:
        fit_pool.shutdown(wait=True)
    return fits


# --- scoring -------------------------------------------------------------------------


def calibration_ratio(conc: np.ndarray, pct_sd: np.ndarray) -> float:
    """mean(reported SD) / empirical SD, over draws. 999 %SD must be dropped first."""
    conc, pct_sd = np.asarray(conc, float), np.asarray(pct_sd, float)
    if len(conc) < 3:
        return float("nan")
    empirical = conc.std(ddof=1)
    return float(np.mean(pct_sd / 100.0 * conc) / empirical) if empirical > 0 else float("nan")


def bootstrap_ci(conc, pct_sd, *, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile interval of :func:`calibration_ratio`, resampling draws."""
    conc, pct_sd = np.asarray(conc, float), np.asarray(pct_sd, float)
    if len(conc) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(conc), size=(n, len(conc)))
    vals = np.array([calibration_ratio(conc[i], pct_sd[i]) for i in idx])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _family(estimator: str) -> str:
    return "voxel" if estimator.startswith("voxel") else estimator


def summarise(fits: list[Fit], truth_ratio: dict[str, float], *,
              metabolites=SCORED, nominal_fwhm_ppm: float = DEFAULT_LINEWIDTH_PPM,
              ci_draws: int = 2000) -> list[dict]:
    """One row per arm x estimator family x metabolite.

    Per-voxel estimators are scored voxel by voxel (each against its own draws)
    and the ratios then averaged, so the pooling never mixes voxels whose true
    concentrations differ. Concentration bias is reported on the ratio to
    Cre+PCr (against the truth) and on the absolute concentration (against the
    arm's own noiseless fit).
    
    ``reported_sd`` / ``empirical_sd`` (concentration units) are the columns to
    compare ACROSS arms. The ``_pct`` columns divide by each arm's own mean, so
    an arm that biases a metabolite low reads as less precise for the same
    absolute error. ``*_sd_tcr`` divide instead by the arm's own NOISELESS tCr,
    one number per arm and estimator: it removes a difference in global signal
    scale between arms without dividing by the metabolite's own mean.
    """
    noiseless = {(f.arm, f.estimator): f for f in fits if f.replicate < 0}
    noisy = [f for f in fits if f.replicate >= 0]
    groups: dict[tuple, list[Fit]] = {}
    for f in noisy:
        groups.setdefault((f.arm, f.estimator), []).append(f)
    rows = []
    families = sorted({(a, _family(e)) for a, e in groups})
    for arm, family in families:
        members = [e for (a, e) in groups if a == arm and _family(e) == family]
        for m in metabolites:
            ratios, cis, n_kept, n_undef, sd_means = [], [], 0, 0, []
            empirical_cv, reported_cv = [], []
            empirical_abs, reported_abs = [], []
            empirical_tcr, reported_tcr = [], []
            biases, abs_biases = [], []
            for est in members:
                fs = [f for f in groups[(arm, est)] if m in f.conc]
                if not fs:
                    continue
                sd = np.array([f.pct_sd[m] for f in fs])
                keep = sd < UNDEFINED_SD
                n_undef += int((~keep).sum())
                conc = np.array([f.conc[m] for f in fs])[keep]
                sd = sd[keep]
                n_kept += len(conc)
                if len(conc) < 3:
                    continue
                ratios.append(calibration_ratio(conc, sd))
                # The two sides of the ratio, as %: which one an arm moves.
                # 🔑 ABSOLUTE SDs are the comparison across arms (RH, 2026-10-09).
                # %SD and CV divide by each arm's own mean, so an arm that biases a
                # metabolite low looks less precise with the same absolute error.
                empirical_abs.append(float(conc.std(ddof=1)))
                reported_abs.append(float(np.mean(sd / 100.0 * conc)))
                # The same in units of this arm's own noiseless tCr: arms differ
                # in global signal scale (Roemer vs magnitude-weighted combine,
                # Gaussian SRF vs Fermi: up to ~7 %), which absolute units carry.
                tcr = noiseless.get((arm, est))
                tcr = tcr.conc.get("Cre+PCr") if tcr is not None else None
                if tcr:
                    empirical_tcr.append(empirical_abs[-1] / tcr)
                    reported_tcr.append(reported_abs[-1] / tcr)
                empirical_cv.append(100.0 * conc.std(ddof=1) / conc.mean())
                reported_cv.append(float(np.mean(sd / 100.0 * conc) / conc.mean() * 100.0))
                if family != "voxel":
                    cis.append(bootstrap_ci(conc, sd, n=ci_draws))
                sd_means.append(sd.mean())
                rat = np.array([f.ratio.get(m, np.nan) for f in fs])[keep]
                if m in truth_ratio and truth_ratio[m]:
                    biases.append(100.0 * (np.nanmean(rat) / truth_ratio[m] - 1.0))
                ref = noiseless.get((arm, est))
                if ref is not None and ref.conc.get(m):
                    abs_biases.append(100.0 * (conc.mean() / ref.conc[m] - 1.0))
            if not ratios:
                continue
            fam_fits = [f for e in members for f in groups[(arm, e)]]
            mean_sd = float(np.mean(sd_means))
            rows.append(dict(
                arm=arm, estimator=family, metabolite=m, n_estimators=len(ratios),
                n_draws=n_kept, n_undefined=n_undef,
                calibration=float(np.mean(ratios)),
                ci_low=cis[0][0] if cis else float("nan"),
                ci_high=cis[0][1] if cis else float("nan"),
                calibration_spread=float(np.std(ratios)) if len(ratios) > 1 else 0.0,
                reported_sd=float(np.mean(reported_abs)),
                empirical_sd=float(np.mean(empirical_abs)),
                reported_sd_tcr=float(np.mean(reported_tcr)) if reported_tcr else float("nan"),
                empirical_sd_tcr=float(np.mean(empirical_tcr)) if empirical_tcr else float("nan"),
                mean_conc=float(np.mean([np.mean([f.conc[m] for f in groups[(arm, e)]
                                                  if m in f.conc]) for e in members])),
                reported_sd_pct=float(np.mean(reported_cv)),
                empirical_sd_pct=float(np.mean(empirical_cv)),
                mean_pct_sd=mean_sd, rounding_limited=mean_sd < ROUNDING_FLOOR_PCT,
                bias_vs_truth_pct=float(np.mean(biases)) if biases else float("nan"),
                bias_vs_noiseless_pct=float(np.mean(abs_biases)) if abs_biases else float("nan"),
                fwhm_ppm=float(np.mean([f.fwhm_ppm for f in fam_fits])),
                fwhm_bias_pct=100.0 * (np.mean([f.fwhm_ppm for f in fam_fits])
                                       / nominal_fwhm_ppm - 1.0),
                snr=float(np.mean([f.snr for f in fam_fits])),
                shift_ppm=float(np.mean([f.shift_ppm for f in fam_fits])),
                phase0_deg=float(np.mean([f.phase0_deg for f in fam_fits])),
            ))
    # Relative to the no-ECC arm of the same estimator and metabolite: LCModel
    # is not calibrated at 1 even unprocessed (its regularised fit can scatter
    # less than its own CRLB), so the comparison that isolates an arm is this.
    # (``mc_none`` for a multi-coil run.)
    base_arm = "none" if any(r["arm"] == "none" for r in rows) else "mc_none"
    base = {(r["estimator"], r["metabolite"]): r["calibration"] for r in rows
            if r["arm"] == base_arm}
    for r in rows:
        b = base.get((r["estimator"], r["metabolite"]))
        r["calibration_vs_none"] = r["calibration"] / b if b else float("nan")
    return rows


# --- output ---------------------------------------------------------------------------


def write_fits(fits: list[Fit], path: Path) -> Path:
    """Long format: one row per fit x metabolite."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "estimator", "replicate", "metabolite", "conc", "pct_sd",
                    "ratio", "fwhm_ppm", "snr", "shift_ppm", "phase0_deg",
                    "phase1_deg_per_ppm"])
        for f in fits:
            for m in f.conc:
                w.writerow([f.arm, f.estimator, f.replicate, m, f.conc[m], f.pct_sd[m],
                            f.ratio.get(m), f.fwhm_ppm, f.snr, f.shift_ppm, f.phase0_deg,
                            f.phase1_deg_per_ppm])
    return path


def read_fits(path: Path) -> list[Fit]:
    """Inverse of :func:`write_fits`, so a summary can be redone without refitting."""
    fits: dict[tuple, Fit] = {}
    for r in csv.DictReader(open(path)):
        key = (r["arm"], r["estimator"], int(r["replicate"]))
        f = fits.get(key)
        if f is None:
            f = fits[key] = Fit(r["arm"], r["estimator"], int(r["replicate"]), {}, {}, {},
                                float(r["fwhm_ppm"]), float(r["snr"]), float(r["shift_ppm"]),
                                float(r["phase0_deg"]), float(r["phase1_deg_per_ppm"]))
        f.conc[r["metabolite"]] = float(r["conc"])
        f.pct_sd[r["metabolite"]] = float(r["pct_sd"])
        f.ratio[r["metabolite"]] = float(r["ratio"]) if r["ratio"] not in ("", "None") else np.nan
    return list(fits.values())


def write_summary(rows: list[dict], path: Path) -> Path:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def plot_summary(rows: list[dict], path: Path, *, estimator: str = "sum5x5",
                 metabolites=("NAA+NAAG", "Cre+PCr", "Glu", "GPC+Pch", "MYO")) -> Path:
    """Calibration ratio per arm (x) and metabolite (series), one estimator."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [a.name for a in ARMS if any(r["arm"] == a.name for r in rows)]
    fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
    x = np.arange(len(arms))
    width = 0.8 / len(metabolites)
    for i, m in enumerate(metabolites):
        sel = {r["arm"]: r for r in rows if r["estimator"] == estimator and r["metabolite"] == m}
        y = np.array([sel[a]["calibration"] if a in sel else np.nan for a in arms])
        lo = np.array([sel[a]["ci_low"] if a in sel else np.nan for a in arms])
        hi = np.array([sel[a]["ci_high"] if a in sel else np.nan for a in arms])
        ax.errorbar(x + (i - (len(metabolites) - 1) / 2) * width, y,
                    yerr=[y - lo, hi - y], fmt="o", ms=4, capsize=2, label=m)
    ax.axhline(1.0, color="0.4", lw=0.8, ls="--")
    ax.set_xticks(x, arms, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("reported SD / empirical SD")
    ax.set_title(f"LCModel %SD calibration, {estimator}", fontsize=9)
    ax.legend(fontsize=7, ncol=len(metabolites), loc="lower left")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def write_manifest(path: Path, setup: Setup, *, sigma, snr, replicates, voxels, arms,
                   basis_path, lcmodel, started, fits, version=None,
                   extra: dict | None = None) -> Path:
    from .. import __version__

    path.write_text(json.dumps(dict(
        pipeline_version=__version__, started=started, finished=time.time(),
        phantom=setup.meta, sigma_relative=sigma, measured_centre_snr=snr,
        replicates=replicates, per_voxel_block=voxels,
        arms=[dict(name=a.name, recon=a.recon, describe=a.describe) for a in arms],
        recon_kwargs={k: {kk: (vv.__dict__ if hasattr(vv, "__dict__") else vv)
                          for kk, vv in recon_kwargs(k, setup.cutoff, setup.kt,
                                                 setup.true_field).items()
                      if kk != "field_hz"}
                      for k in sorted({a.recon for a in arms})},
        basis=str(basis_path), lcmodel=str(lcmodel) if lcmodel else None,
        truncate_ms=TRUNCATE_MS, rounding_floor_pct=ROUNDING_FLOOR_PCT,
        n_fits=len(fits), lcmodel_version=version, **(extra or {}),
    ), indent=2, default=str))
    return path


# --- mechanism: the structure of the noise each recon leaves ---------------------

#: FID windows (ms) the noise structure is reported in. The residual water is
#: measured early; past ~200 ms ECC only extrapolates and the signal is gone.
NOISE_WINDOWS_MS = ((0.0, 100.0), (100.0, 200.0), (200.0, 400.0), (400.0, 819.2))
#: Spectral band (ppm) for the spectral-point correlation: where LCModel fits.
FIT_BAND_PPM = (0.2, 4.2)


def noise_structure(setup: Setup, *, sigma: float, replicates: int,
                    kinds=("none", "zf_brick", "zf_smooth"), block: int = 5,
                    workers: int = 6) -> list[dict]:
    """How each recon shapes the noise, measured directly.

    Noise = noisy recon - that kind's noiseless recon, per draw, over the centre
    ``block`` x ``block`` (before HSVD, which only subtracts a water model).
    Reported per kind and FID window:

    * ``adjacent_corr`` -- mean real correlation between horizontally and
      vertically adjacent sub-voxels (zero-filling alone makes this large);
    * ``sum_variance_gain`` -- var(block sum) / sum of per-voxel variances:
      1 if independent, ``block²``-ish if fully correlated. ECC that randomises
      phase between sub-voxels pulls it down where it acts;
    * ``sum_variance_rel`` -- the summed noise variance in this window relative
      to the first window: a step here is time-varying noise variance;

    and once per kind, over the summed noise spectrum in :data:`FIT_BAND_PPM`,
    ``spectral_lag1`` -- correlation between adjacent spectral points (0 =
    white, which LCModel assumes).
    """
    c, h = setup.centre, block // 2
    sl = slice(c - h, c + h + 1)
    t_ms = np.arange(setup.points) * setup.dwell * 1e3
    freq = np.fft.fftshift(np.fft.fftfreq(setup.points, setup.dwell))
    ppm = 4.7 - freq / setup.hzppm          # carrier at water, as the recon
    band = (ppm > FIT_BAND_PPM[0]) & (ppm < FIT_BAND_PPM[1])

    def draw(args):
        kind, r = args
        return draw_volume(setup, kind, r, sigma)[sl, sl]

    rows = []
    for kind in kinds:
        clean = draw_volume(setup, kind, -1, sigma)[sl, sl]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            noise = np.stack(list(pool.map(draw, [(kind, r) for r in range(replicates)])))
        noise -= clean[None]                           # (R, b, b, T)
        total = noise.sum(axis=(1, 2))                 # (R, T)
        var_vox = (np.abs(noise) ** 2).mean(axis=0)    # (b, b, T)
        var_sum = (np.abs(total) ** 2).mean(axis=0)    # (T,)

        def corr(a, b):
            num = np.real(a * np.conj(b)).mean(axis=0)
            den = np.sqrt((np.abs(a) ** 2).mean(axis=0) * (np.abs(b) ** 2).mean(axis=0))
            return num / den
        adj = np.concatenate([
            corr(noise[:, :, :-1], noise[:, :, 1:]).reshape(-1, setup.points),
            corr(noise[:, :-1, :], noise[:, 1:, :]).reshape(-1, setup.points)])
        spec = np.fft.fftshift(np.fft.fft(total, axis=-1), axes=-1)[:, band]
        lag1 = float(np.mean([np.corrcoef(s.real[:-1], s.real[1:])[0, 1] for s in spec]))
        first = None
        for lo, hi in NOISE_WINDOWS_MS:
            w = (t_ms >= lo) & (t_ms < hi)
            gain = float(var_sum[w].mean() / var_vox[..., w].sum(axis=(0, 1)).mean())
            vs = float(var_sum[w].mean())
            first = first or vs
            rows.append(dict(kind=kind, window_ms=f"{lo:.0f}-{hi:.0f}",
                             adjacent_corr=float(adj[:, w].mean()),
                             sum_variance_gain=gain, sum_variance_rel=vs / first,
                             spectral_lag1=lag1))
    return rows
