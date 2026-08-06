"""Per-metabolite selected volume, including chemical shift displacement.

Every metabolite is refocused from a *different* volume: an RF pulse of
bandwidth ``BW`` selects a slab whose position scales with the offset from the
transmit frequency, so a metabolite ``Δf`` away is displaced by ``Δf / BW`` of
the box dimension. A ratio's numerator and denominator therefore come from
partially non-overlapping volumes.

**In the interior this cancels** — a uniform region displaced by half a
millimetre looks the same. **At the box edge it does not**, and that is exactly
the fringe population the gate question is about. For this prescription
(45 x 50 mm box, 12 kHz refocusing, 127.8 Hz/ppm) the displacement relative to
Cre+PCr is 0.54 mm for NAA and 0.36 mm for Glu — 11 % and 7 % of a 5 mm
sub-voxel, which is the same order as the effects §3.11 exists to measure.

**Why 12 kHz, and why in-plane only.** The refocusing pulses define the in-plane
box, so their bandwidth is the one that matters here; the excitation bandwidth
applies to the 10 mm slice, which is unresolved and whose displacement is
therefore invisible. sLASER's adiabatic refocusing is why this is small at 3 T —
with PRESS it would be several times worse.

The box is modelled with **sharp edges**. Real profiles have a finite
transition, so this is the upper bound on the edge effect; adding a transition
width would only soften it, and the displacement itself — the part that matters
— is unaffected.
"""

from __future__ import annotations

import numpy as np

#: In-plane refocusing bandwidth (Hz). **Not vendor-confirmed**: the P-file
#: header carries 8000 and 12000 in ``rhi_user20``/``user21`` and 12000 is taken
#: as the refocusing value, the excitation one applying to the unresolved slice.
#: Displacement scales as ``1/BW``, so a corrected figure rescales every result
#: here linearly — no re-derivation needed.
DEFAULT_REFOCUS_BANDWIDTH_HZ = 12000.0

#: The transmit frequency, in ppm. Displacement is measured from here, so it
#: sets the *absolute* shift of every metabolite. Differences **between**
#: metabolites — what a ratio sees — do not depend on it.
DEFAULT_RF_CENTER_PPM = 4.7


def displacement_mm(
    ppm: float,
    box_mm: float,
    *,
    hzppm: float,
    bandwidth_hz: float = DEFAULT_REFOCUS_BANDWIDTH_HZ,
    rf_center_ppm: float = DEFAULT_RF_CENTER_PPM,
) -> float:
    """How far one metabolite's selected box is displaced, in mm.

    Positive means displaced toward increasing coordinate. The sign convention
    only has to be *consistent* between metabolites for a ratio to be right, but
    it must be consistent with the profile below for the edges to land correctly.
    """
    return (ppm - rf_center_ppm) * hzppm / bandwidth_hz * box_mm


def _overlap_fraction(n: int, fov_mm: float, box_mm: float,
                      center_mm: float, shift_mm: float) -> np.ndarray:
    """Fraction of each of ``n`` voxels lying inside the shifted box, per axis.

    Analytic rather than sampled: a 0.5 mm shift on a 10 mm voxel is 5 % of a
    voxel, which a binary mask on the acquired grid would quantise away
    entirely — the displacement would simply vanish from the simulation.
    """
    voxel = fov_mm / n
    edges = (np.arange(n) - (n - 1) / 2.0) * voxel      # voxel centres, 0 = FOV centre
    lo_v, hi_v = edges - voxel / 2.0, edges + voxel / 2.0
    lo_b = center_mm + shift_mm - box_mm / 2.0
    hi_b = center_mm + shift_mm + box_mm / 2.0
    overlap = np.minimum(hi_v, hi_b) - np.maximum(lo_v, lo_b)
    return np.clip(overlap, 0.0, voxel) / voxel


def selection_profile(
    matrix: tuple[int, int],
    fov_mm: tuple[float, float],
    box_mm: tuple[float, float],
    *,
    shift_mm: tuple[float, float] = (0.0, 0.0),
    center_mm: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """``(nx, ny)`` fraction of each acquired voxel inside the selected box.

    Separable, because the box is axis-aligned: the 2-D fraction is the product
    of the per-axis overlaps.
    """
    fx = _overlap_fraction(matrix[0], fov_mm[0], box_mm[0], center_mm[0], shift_mm[0])
    fy = _overlap_fraction(matrix[1], fov_mm[1], box_mm[1], center_mm[1], shift_mm[1])
    return fx[:, None] * fy[None, :]


def metabolite_profiles(
    ppm_by_name: dict[str, float],
    matrix: tuple[int, int],
    fov_mm: tuple[float, float],
    box_mm: tuple[float, float],
    *,
    hzppm: float,
    bandwidth_hz: float = DEFAULT_REFOCUS_BANDWIDTH_HZ,
    rf_center_ppm: float = DEFAULT_RF_CENTER_PPM,
    center_mm: tuple[float, float] = (0.0, 0.0),
) -> dict[str, np.ndarray]:
    """One spatial profile per metabolite, each displaced by its own shift.

    ``ppm_by_name`` gives the resonance each metabolite is *localised* by — for
    a multiplet, the dominant peak, since that is what the RF sees. Feed the
    result to the phantom as a spatial weight: a metabolite's signal is its
    concentration times its own profile, not one shared box.
    """
    profiles: dict[str, np.ndarray] = {}
    for name, ppm in ppm_by_name.items():
        shift = tuple(
            displacement_mm(ppm, box, hzppm=hzppm, bandwidth_hz=bandwidth_hz,
                            rf_center_ppm=rf_center_ppm)
            for box in box_mm
        )
        profiles[name] = selection_profile(
            matrix, fov_mm, box_mm, shift_mm=shift, center_mm=center_mm)
    return profiles
