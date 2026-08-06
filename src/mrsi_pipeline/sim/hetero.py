"""Heterogeneous phantoms: what a uniform one structurally cannot test.

Arm 1 deliberately used a uniform object, which isolates the SNR mechanism and
makes Jensen's gap exactly zero. Two questions are *null by construction* there
and need composition to vary in space:

* **Is the PRESS-overlap gate worth having?** Each metabolite is refocused from a
  volume displaced by ``df/BW`` of the box (:mod:`.selection`), so a ratio's
  numerator and denominator sample partly different volumes. It is the one gate
  that is pure geometry, known pre-fit, and independent of every measured value;
  ``%SD``, S/N, sigma and FWHM all failed that test.

  ⚠️ **Correcting the premise this module was written on.** Displacement is
  *not* null on a uniform phantom. **The box edge is itself a gradient**, so a
  metabolite displaced across it changes a fringe voxel's ratio even when the
  content inside the box is identical everywhere -- measured at -3.5 points on
  Glu at zero contrast, against -0.6 in the interior. Composition contrast does
  **not** add to that: at contrast 1 and 2 the fringe effect is -2.7 and -2.4
  points, i.e. slightly *smaller*. So the dominant CSDE mechanism is geometric,
  and heterogeneity is not what the gate would be protecting against.
* **What does averaging cost when the region is not uniform?** Summing voxels of
  differing composition hands the fit one lineshape that matches no single
  voxel, a bias the per-voxel path does not pay and which grows with
  heterogeneity. Arm 1 measured only the benefit; this measures the other side,
  and the two together decide whether average-then-fit still wins on real
  anatomy.

**The gradient is taken from the study's own segmentation**, not invented: the
grey-matter fraction per sub-voxel from ``<scan>_percentages_gm.txt``. Its
spatial structure is therefore real, and only the *contrast* between tissue
compositions is a parameter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Grey/white metabolite contrast, as GM-to-WM concentration ratios. Direction
#: from the literature consensus rather than fitted here, and the *direction* is
#: what matters: a gate is worth having only if displacement across a real
#: gradient biases ratios, and the sign of the bias follows the sign of these.
#: Anything absent is treated as uniform across tissue.
GM_WM_RATIO = {
    "Glu": 1.35,     # markedly higher in grey
    "Gln": 1.25,
    "MYO": 1.15,
    "NAA": 1.05,     # nearly flat
    "Cre": 1.15,
    "PCr": 0.85,     # PCr the other way, so tCr moves little
    "GPC": 0.80,     # choline compounds higher in white
    "Pch": 0.80,
    "Tau": 1.20,
    "GABA": 1.30,
}


def read_tissue_fraction(path: str | Path, grid_shape: tuple[int, int]
                         ) -> np.ndarray:
    """A ``<scan>_percentages_*.txt`` file as a dense ``grid_shape`` array.

    ``mask_value`` is a raster index over the analysed grid, columns fastest --
    the same convention as ``ReconResult.fids()`` -- so a missing entry is zero
    tissue rather than missing data.
    """
    from ..io.segmentation_txt import parse_segmentation_txt

    series = parse_segmentation_txt(path, require_contiguous=False)
    out = np.zeros(grid_shape[0] * grid_shape[1], dtype=float)
    for mask_value, fraction in series.items():
        index = int(mask_value) - 1
        if 0 <= index < out.size:
            out[index] = float(fraction)
    return out.reshape(grid_shape)


def composition_maps(gm_fraction: np.ndarray, matrix: tuple[int, int], *,
                     contrast: float = 1.0,
                     ratios: dict[str, float] | None = None,
                     analysed: int = 9, fov_mm: float = 160.0,
                     subvoxel_mm: float = 5.0) -> dict[str, np.ndarray]:
    """Per-metabolite, per-voxel amplitude multipliers from a tissue map.

    ``contrast`` scales the grey/white difference: 0 reproduces a uniform
    phantom exactly (the control every heterogeneous arm needs), 1 uses
    :data:`GM_WM_RATIO` as given, 2 doubles the departure from unity.

    Normalised so the **mean over the analysed extent is 1.0**, which keeps the
    region's average composition equal to the truth. Without that, changing the
    contrast would change the mean as well as the spread and the two effects
    could not be told apart.
    """
    from .arm3 import resample_map

    ratios = GM_WM_RATIO if ratios is None else ratios
    grid = np.asarray(gm_fraction, dtype=float)
    acquired = resample_map(grid.ravel(), matrix, analysed=analysed,
                            fov_mm=fov_mm, subvoxel_mm=subvoxel_mm)
    # Centre the tissue fraction on its own mean so a metabolite's map is
    # symmetric about 1 before the contrast is applied.
    centred = acquired - acquired.mean()
    out = {}
    for name, ratio in ratios.items():
        weights = 1.0 + contrast * (ratio - 1.0) * centred
        out[name] = weights / weights.mean()
    return out


def region_truth(truth_amplitudes: dict[str, float],
                 composition: dict[str, np.ndarray],
                 mask: np.ndarray | None = None) -> dict[str, float]:
    """The true mean composition over a region of a heterogeneous phantom.

    This is what an average-then-fit estimate must be scored against: the
    concentration-weighted mean over the summed voxels, **not** the phantom's
    nominal truth. Getting this wrong would charge the estimator for the
    region's composition rather than for its own error.
    """
    out = {}
    for name, amplitude in truth_amplitudes.items():
        weights = composition.get(name)
        if weights is None:
            out[name] = amplitude
            continue
        w = np.asarray(weights, dtype=float)
        out[name] = float(amplitude * (w.mean() if mask is None
                                       else w[mask].mean()))
    return out


def classify_overlap(matrix: tuple[int, int], fov_mm: tuple[float, float],
                     box_mm: tuple[float, float]
                     ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """``(full_overlap, partial_overlap)`` voxel lists over the box's own extent.

    Use this rather than a fixed analysed window. The box centre need not fall on
    a voxel centre -- on a 32 grid with a 160 mm FOV it lands at 15.5 -- so no
    9x9 window is centred on it, and picking one silently makes the "fringe" a
    single asymmetric edge instead of both.
    """
    from .selection import selection_profile

    profile = selection_profile(matrix, fov_mm, box_mm)
    inside = profile > 0
    full = profile >= 0.999
    return ([tuple(v) for v in np.argwhere(full)],
            [tuple(v) for v in np.argwhere(inside & ~full)])


def overlap_gate(matrix: tuple[int, int], fov_mm: tuple[float, float],
                 box_mm: tuple[float, float], *, threshold: float = 0.9
                 ) -> np.ndarray:
    """Voxels whose PRESS overlap is at least ``threshold`` of the maximum.

    The gate under test. Pure geometry, known before any fit, and independent of
    every measured value -- the property that ``%SD``, S/N, measured sigma and
    FWHM all failed, since each of those correlates with the ratio being
    measured and so selects on it.

    ⚠️ **Measured with the box's own extent and SNR matched: it does not earn
    its place.** Classify by :func:`classify_overlap` rather than by a fixed
    analysed window -- the box holds **100 voxels, 80 at full overlap and 20 at
    exactly 0.50**, and an earlier run that used a 9x9 window offset from the
    box centre (11-20) compared against only 9 asymmetric edge voxels.

    Binned by *achieved* S/N, so the SNR difference between edge and interior
    that arm 1 showed drives Glu bias is removed, fringe voxels are **not more
    biased**: at zero contrast, interior +10.2 % against fringe +5.5 % in the
    S/N 12-25 bin, and +3.9 % against +4.0 % at 25-45. Excluding them would
    remove voxels that are no worse and sometimes better.

    ⚠️ Contrast > 0 needs :func:`region_truth` **per voxel**: with composition
    varying, each voxel's own truth differs from the phantom mean, and scoring
    against the mean charges a voxel for its tissue rather than for the fit.
    That was not done in the first run, so only the zero-contrast rows above are
    quotable.
    """
    from .selection import selection_profile

    profile = selection_profile(matrix, fov_mm, box_mm)
    return profile >= threshold * profile.max()
