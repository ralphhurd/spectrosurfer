r"""A two-compartment single voxel: tissue + CSF, with the water displaced.

**Why this exists.** The first SVS-vs-MRSI comparison showed the caudate voxel
failing where the MRSI region over the same anatomy fits, and ruled out the two
obvious causes: it is not SNR (8 against 7, matched) and it is not CSF fraction
(the MRSI region is 36.3 % CSF against the voxel's 12.1 % and fits everything).
Two candidates remain entangled in the real data, and **no amount of further
scanning separates them**:

1. CSF is simply *present* in the voxel;
2. the water-selected volume and the metabolite-selected volume are **not the
   same volume** — chemical shift displacement, 0.56 mm on a 13 mm box at
   8 kHz — so ECC's phase and PWS's scale are measured on tissue the
   metabolites did not come from.

Here they are independent knobs.

## The model

::

    tissue      metabolites at truth amplitudes  +  tissue water
    CSF         NO metabolites                   +  narrower water (long T2)

A **planar boundary**: CSF fills a slab of fractional thickness ``f`` against one
face. Displacing the water-selected box by ``delta`` mm along that face's normal
changes the CSF fraction the *water* sees and nothing else::

    f_water = clip(f + delta / L, 0, 1)

``delta`` is **signed**, and both signs matter: whether displacement carries the
water into or out of the CSF depends on which face the ventricle is on, which is
a property of the subject and not of the sequence.

⚠️ **This is the whole experiment, so be clear what it can show.** ``delta = 0``
is the co-localised case — CSF present, water and metabolites still sampling the
same volume. Any degradation there is dilution and noise alone. Everything above
that at ``delta != 0`` is attributable to the volumes differing.

## What the null result would be

Ratios are reported to Cre+PCr, so they are **dilution-invariant**: both
numerator and denominator scale by ``(1 - f)``. Sweeping ``f`` at ``delta = 0``
should therefore leave the ratios flat and cost only SNR. If it does not, this
model is wrong before any conclusion is drawn from it — which is why
:func:`build_voxel` is exercised by a noiseless dilution test.

Frames are assembled in the **real acquisition's structure** (8 water frames in
the measured 4-pair phase cycle, then the suppressed averages) and pushed through
:func:`mrsi_pipeline.svs.recon.reconstruct` unchanged. The phase-cycle handling,
the per-frame ECC and PWS are exactly what is under test, so a simulator that
bypassed them would be testing a different pipeline from the one the real data
goes through.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..svs.pfile import WATER_PAIRS_8
from ..svs.recon import SVSResult, reconstruct
from .lineshape import METABOLITE_T2_HZ
from .phantom import WATER_T2_HZ, truth_fids, water_fid
from .truth import GroundTruth

#: CSF water is narrower than tissue water: far longer T2, essentially free
#: fluid. 0.4 Hz against tissue's 2.0 Hz Lorentzian.
CSF_WATER_T2_HZ = 0.4

#: CSF water sits very slightly off the tissue line. Small, but not zero — it is
#: part of why a displaced reference misdescribes the metabolites' field.
CSF_WATER_OFFSET_HZ = 2.0

#: Residual water left by the suppression, as a fraction of the unsuppressed
#: reference. Matches the real acquisitions (1.90 % and 2.78 %) and the
#: protocol's "1-5 % by design".
DEFAULT_SUPPRESSION = 0.02

#: Voxel dimension the displacement is a fraction of (mm) — series 8 and 9.
DEFAULT_VOXEL_MM = 13.0

#: Unsuppressed water amplitude relative to the composite's first point. The
#: real files show the reference ~40x the suppressed frames' early FID.
DEFAULT_WATER_SCALE = 40.0


def water_csf_fraction(csf_fraction: float, displacement_mm: float,
                       voxel_mm: float = DEFAULT_VOXEL_MM) -> float:
    """CSF fraction seen by the **water**, under the planar-boundary model.

    ``displacement_mm`` is signed. Zero returns ``csf_fraction`` exactly, which
    is what makes the co-localised case an exact control rather than an
    approximation of one.
    """
    if voxel_mm <= 0:
        raise ValueError(f"voxel_mm must be positive; got {voxel_mm}")
    return float(np.clip(csf_fraction + displacement_mm / voxel_mm, 0.0, 1.0))


@dataclass
class Voxel:
    """One simulated voxel's noiseless parts, before frames and noise."""

    metabolites: np.ndarray  # composite metabolite+background FID, tissue only
    water: np.ndarray  # water alone, as the water's displaced volume sees it
    csf_fraction: float
    csf_fraction_water: float
    displacement_mm: float
    suppression: float
    meta: dict = field(default_factory=dict)

    @property
    def reference(self) -> np.ndarray:
        """The **unsuppressed** acquisition: water *and* metabolites.

        🔑 The metabolites belong here. Water suppression does not remove them,
        so a real reference carries them at full amplitude — and that is exactly
        why ``W - S`` cancels them and leaves water alone. Modelling the
        reference as water-only breaks pure water subtraction by construction:
        ``W - S`` then contains **minus the metabolites**, and subtracting a
        multiple of it *adds* metabolite signal. The first version of this file
        did that, and LCModel returned nonsense on the noiseless null cell
        (NAA 0.09 against a truth near 1.1) — which is what the null gate is for.
        """
        return self.water + self.metabolites

    @property
    def suppressed(self) -> np.ndarray:
        """What the suppressed averages actually hold: metabolites + residual."""
        return self.metabolites + self.suppression * self.water


def build_voxel(
    truth: GroundTruth,
    *,
    points: int,
    dwell: float,
    hzppm: float,
    csf_fraction: float = 0.0,
    displacement_mm: float = 0.0,
    voxel_mm: float = DEFAULT_VOXEL_MM,
    suppression: float = DEFAULT_SUPPRESSION,
    water_scale: float = DEFAULT_WATER_SCALE,
    target_ppm: float | None = None,
    basis=None,
) -> Voxel:
    """Assemble the noiseless voxel.

    The **metabolites are scaled by ``(1 - csf_fraction)``** because only tissue
    holds any; the water is a mixture of the two compartments in whatever
    proportion the *water's* displaced volume sees.
    """
    if not 0.0 <= csf_fraction < 1.0:
        raise ValueError(f"csf_fraction must be in [0, 1); got {csf_fraction}")

    # ⚠️ truth_fids returns (per-metabolite FIDs, composite). The composite is
    # the NON-metabolite background alone — baseline, macromolecules, lipids —
    # so the voxel's spectrum is the sum of the metabolites PLUS it. Using the
    # composite by itself simulates a spectrum with no metabolites in it at all,
    # which LCModel duly reported (NAA -100 %, MYO -100 %) on the null cell.
    per_metabolite, background = truth_fids(
        truth, points=points, dwell=dwell, hzppm=hzppm,
        target_ppm=target_ppm, basis=basis)
    spectrum = background + sum(per_metabolite.values())
    tissue = float(1.0 - csf_fraction)
    metabolites = spectrum * tissue

    f_water = water_csf_fraction(csf_fraction, displacement_mm, voxel_mm)
    amplitude = water_scale * float(np.abs(spectrum[0]))
    # Tissue and CSF water differ in T2 and in offset, so a change in their
    # proportion changes the reference's SHAPE, not merely its size. That is
    # what makes a displaced reference misdescribe the metabolites' field.
    w_tissue = water_fid(points, dwell, amplitude=amplitude * (1.0 - f_water),
                         lorentzian_hz=WATER_T2_HZ)
    w_csf = water_fid(points, dwell, amplitude=amplitude * f_water,
                      lorentzian_hz=CSF_WATER_T2_HZ,
                      offset_hz=CSF_WATER_OFFSET_HZ)

    return Voxel(
        metabolites=metabolites, water=w_tissue + w_csf,
        csf_fraction=csf_fraction, csf_fraction_water=f_water,
        displacement_mm=displacement_mm, suppression=suppression,
        meta={"tissue_scale": tissue, "voxel_mm": voxel_mm,
              "water_amplitude": amplitude,
              "metabolite_lorentzian_hz": METABOLITE_T2_HZ},
    )


def build_frames(voxel: Voxel, *, n_water: int = 8, n_average: int = 196,
                 sigma: float = 0.0, seed: int = 0
                 ) -> tuple[np.ndarray, np.ndarray]:
    """``(water_frames, metabolite_frames)`` in the real acquisition's structure.

    🔑 The water frames carry the **measured 4-pair phase cycle** — two at the
    metabolite phase, two inverted, twice over (``WATER_PAIRS_8``). Simulating
    them in phase would quietly skip the step that broke the first working
    version of the recon, and the cycle handling is part of what is under test.

    Noise is drawn **per frame**, which is where it belongs: it is what makes
    196 averages worth more than one, and it is what the per-frame ECC has to
    survive.
    """
    rng = np.random.default_rng(seed)
    points = voxel.metabolites.shape[-1]

    def noise(n):
        if not sigma:
            return np.zeros((n, points), dtype=np.complex128)
        return sigma * (rng.normal(size=(n, points))
                        + 1j * rng.normal(size=(n, points))) / np.sqrt(2.0)

    water = np.repeat(voxel.reference[None, :], n_water, axis=0)
    if n_water == 8:
        inverted = WATER_PAIRS_8["metab_phase"][1] + WATER_PAIRS_8["rx_tx"][1]
        water[inverted] *= -1.0
    water = water + noise(n_water)

    metab = np.repeat(voxel.suppressed[None, :],
                      n_average, axis=0) + noise(n_average)
    return water, metab


def simulate(voxel: Voxel, *, spectral_width: float, hzppm: float,
             n_water: int = 8, n_average: int = 196, sigma: float = 0.0,
             seed: int = 0, n_coils: int = 1, **recon_kwargs) -> SVSResult:
    """Frames through the **real** single-voxel recon, unchanged.

    One coil by default: coil combination is not what is being varied here, and
    a single channel keeps the cell cheap. ``n_coils`` > 1 repeats the same
    voxel with independent noise, which is a fair model of identical coils.
    """
    pairs = [build_frames(voxel, n_water=n_water, n_average=n_average,
                          sigma=sigma, seed=seed + 1000 * c)
             for c in range(n_coils)]
    return reconstruct(pairs, spectral_width=spectral_width, hzppm=hzppm,
                       n_water=n_water, n_average=n_average, **recon_kwargs)
