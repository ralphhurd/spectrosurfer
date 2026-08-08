"""A matched no-ECC / +ECC pair of LCModel plots from one phantom.

For putting a simulated panel beside a real one. The whole point is that **both
conditions see the same k-space** — one phantom, one noise realisation,
reconstructed twice — so the only difference in the two plots is the correction.
Running the phantom twice with independent noise would not show that.

Summed over the **full analysed 9x9, ungated**, to match a real regional fit run
with the gates opened (`--denom-crlb 999 --tissue-threshold 0`). The default
gates cut the real study to n=60 and n=61 *with different membership per
condition*, which makes the two panels incomparable before anything else does.

Titles are stamped **SIMULATED** so a stray PDF cannot be mistaken for data.

⚠️ **n = 1. Do not quote this module's concentrations as bias.** One noise
realisation, and Glu carries ~6 % (1 sd) of realisation scatter at S/N 23 — a
single draw lands anywhere from +1 to +13 %. Worse, **both conditions share that
one realisation by construction**, so a no-ECC and +ECC panel agreeing with each
other is the same noise twice, not corroboration. Measured at this exact
configuration (9x9, b0 3.55 Hz + transient, fermi, 8 replicates):

===== ===================
 S/N   Glu bias
===== ===================
  6    +24.4 % +/- 5.7
 12    +11.3 % +/- 3.1
 24     +7.2 % +/- 2.1
 40     +7.0 % +/- 1.6
===== ===================

which is arm 1's locus. **Quote arm 1; this module is a picture.**

**The default linewidth is the simulated Voigt *input*, not what LCModel will
report.** LCModel under-reports FWHM by ~18 %, so a target of **0.060 ppm comes
back as 0.048** — which is what `testcsi53` reports. Matched against the real
panels this gives FWHM 0.048/0.048 and S/N 23/32 against a real 0.048/0.048 and
23/33, and the ECC condition stays at 0.048 rather than narrowing, as the real
one does. A target of 0.05 reports 0.043 and narrows to 0.038 under ECC, which
is visibly sharper than the data.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..recon.ecc import ECCSettings
from ..recon.fermi import (DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                           sage_parameters)
from .arm1 import ARM1_WATER_RATIO
from .phantom import (ILLUSTRATION_TAPER_PPM, LOCALISATION_PPM, build_phantom,
                      eddy_transient, _phase_encode_noise)
from .truth import GroundTruth

#: Analysed grid summed for the plot: the central 9x9 sub-voxels, all of them.
ANALYSED = 9

#: Conditions, in the order the plots are produced. The label is what appears
#: in the title, matching the real pipeline's own wording.
CONDITIONS = (("fermi", "noecc", False), ("fermi+zfecc", "withecc", True))

#: Input concentration multipliers. **Empty, and it should stay that way.**
#:
#: A previous default of ``{"Glu": 0.8, "Gln": 0.8}`` existed to close a Glx gap
#: against a real *n=60 gated no-ECC* panel — but the truth was built from the
#: *n=81 ungated +ECC* sum, so **half that gap was the condition mismatch, not
#: the simulation**: truth Glu 0.763 against that panel's 0.651 before anything
#: was simulated. Build the truth under the same condition as the panel
#: (``mrsi-truth --no-ecc-zf`` for a no-ECC panel) and the fitted Glu lands
#: +16 % on both arms with no scaling at all. **Match the condition, do not
#: scale the input.** Kept only so ``--scale`` has somewhere to land.
DEFAULT_SCALE: dict[str, float] = {}


@dataclass
class PairResult:
    """One condition's fit and the file it was drawn to."""

    label: str
    snr: float
    fwhm_ppm: float
    n_knots: int
    ratios: dict[str, float]
    pdf: Path


def _summed_fid(phantom, sigma_scale: float, reference: float, seed: int,
                *, size: int, points: int, cutoff, kt, ecc: bool):
    noisy = replace(phantom, kspace=phantom.kspace + _phase_encode_noise(
        phantom.kspace.shape, reference * sigma_scale, seed))
    extra = {"ecc_zf": ECCSettings(extrapolation="linear")} if ecc else {}
    volume = noisy.reconstruct(size, fermi=True, fermi_cutoff=cutoff,
                               fermi_kt=kt, **extra)
    start = size // 2 - ANALYSED // 2
    block = volume[start:start + ANALYSED, start:start + ANALYSED]
    return block.reshape(-1, points).sum(axis=0)


def illustrate_pair(
    truth: GroundTruth,
    out_dir: Path,
    *,
    basis_path: Path,
    basis,
    points: int,
    dwell: float,
    hzppm: float,
    linewidth_ppm: float = 0.060,
    sigma: float = 4.2e-3,
    target_snr: float | None = None,
    seed: int = 7,
    scan_label: str = "testcsi53 truth",
    matrix: tuple[int, int] = (16, 16),
    fov_mm: tuple[float, float] = (160.0, 160.0),
    box_mm: tuple[float, float] = (45.0, 50.0),
    b0_sd_hz: float = 3.55,
    eddy_scale: float = 1.0,
    scale: dict[str, float] | None = None,
    lcmodel: Path | None = None,
) -> list[PairResult]:
    """Build the phantom once and draw both conditions from it.

    ``target_snr`` calibrates ``sigma`` against the **no-ECC** condition, since
    that is the one a real no-ECC panel is matched to; a couple of extra fits.

    ``scale`` multiplies a metabolite's input concentration. **It defaults to
    nothing, and the way to make a panel match is to build its truth under the
    same recon condition** — see :data:`DEFAULT_SCALE`. Nothing that scores bias
    may use it.
    """
    from ..lcmodel.control import LCModelControl
    from ..lcmodel.plots import ps_to_pdf
    from ..lcmodel.raw import write_raw
    from ..lcmodel.runner import run_control
    from ..lcmodel.tab import parse_tab

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                                 matrix[0])
    size = 2 * matrix[0]
    common = dict(matrix=matrix, fov_mm=fov_mm, box_mm=box_mm, points=points,
                  dwell=dwell, hzppm=hzppm, metabolite_ppm=LOCALISATION_PPM,
                  basis=basis, target_ppm=linewidth_ppm,
                  scale=DEFAULT_SCALE if scale is None else scale,
                  # The arms keep taper 0.0 for back-comparability; a picture
                  # has nothing to compare back to, and 0.0 puts a visible
                  # spike at both ends of every panel. See DEFAULT_TAPER_PPM.
                  taper_ppm=ILLUSTRATION_TAPER_PPM)
    if b0_sd_hz:
        common["b0_offsets"] = np.random.default_rng(11).normal(
            0.0, b0_sd_hz, size=matrix)
    if eddy_scale:
        common["eddy_phase"] = eddy_scale * eddy_transient(matrix, points,
                                                           dwell, seed=11)

    probe = build_phantom(truth, water_amplitude=1e6, **common)
    phantom = build_phantom(
        truth, water_amplitude=ARM1_WATER_RATIO * 1e6 / probe.meta["water_ratio"],
        **common)
    reference = float(np.abs(build_phantom(
        truth, water_amplitude=0.0, **common).kspace).max())

    def fit(fid, name, title, dry=False):
        raw = write_raw(out_dir / f"{name}.RAW", fid.astype(np.complex128), name)
        control = LCModelControl(
            basis=basis_path, raw=raw, title=title,
            tab=out_dir / f"{name}.tab", csv=out_dir / f"{name}.csv",
            ps=None if dry else out_dir / f"{name}.PS",
            hzpppm=hzppm, deltat=dwell, nunfil=points)
        control.write(out_dir / f"{name}.CONTROL")
        run_control(control, binary=lcmodel)
        return parse_tab(control.tab), control

    if target_snr:
        # S/N is inversely proportional to sigma, so one measurement sets the
        # scale and a second confirms it. Calibrated on no-ECC.
        for attempt in range(2):
            probe_fid = _summed_fid(phantom, sigma, reference, seed, size=size,
                                    points=points, cutoff=cutoff, kt=kt,
                                    ecc=False)
            tab, _ = fit(probe_fid, f"_calib{attempt}", "calibration", dry=True)
            if not tab.snr:
                break
            sigma *= tab.snr / target_snr

    results: list[PairResult] = []
    for label, tag, ecc in CONDITIONS:
        fid = _summed_fid(phantom, sigma, reference, seed, size=size,
                          points=points, cutoff=cutoff, kt=kt, ecc=ecc)
        name = f"SIMULATED_{scan_label.split()[0]}_all_{tag}"
        title = (f"SIMULATED phantom, {scan_label}  all n={ANALYSED ** 2} "
                 f"eff={ANALYSED ** 2:.2f} {label}")
        tab, control = fit(fid, name, title)
        pdf = ps_to_pdf(control.ps, out_dir / f"{name}.pdf")
        results.append(PairResult(
            label=label, snr=tab.snr, fwhm_ppm=tab.fwhm_ppm,
            n_knots=tab.n_knots,
            ratios={c.metabolite: c.ratio for c in tab.concentrations},
            pdf=pdf))
    return results
