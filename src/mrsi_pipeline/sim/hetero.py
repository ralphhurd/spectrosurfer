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


#: Metabolites given block-wise content in :func:`block_composition`, and the
#: fractional departure applied. RH's design: "differing content for the 9 3x3
#: subarrays, and just vary the Glu, NAA and MYO content by 20%".
#:
#: Three metabolites at +-20% gives eight corners of a cube for the eight outer
#: blocks, with the centre block left nominal -- so **every block differs from
#: every neighbour in at least one metabolite**, and the three vary
#: independently, so bleed in one cannot be mistaken for bleed in another.
BLOCK_METABOLITES = ("Glu", "NAA", "MYO")
BLOCK_DELTA = 0.20


def block_composition(matrix: tuple[int, int], *, delta: float = BLOCK_DELTA,
                      metabolites: tuple[str, ...] = BLOCK_METABOLITES,
                      analysed: int = 9, fov_mm: float = 160.0,
                      subvoxel_mm: float = 5.0) -> tuple[dict[str, np.ndarray],
                                                         dict[str, np.ndarray]]:
    """Block-wise content over the nine 3x3 sub-arrays.

    Returns ``(acquired_maps, block_values)``: the per-voxel multipliers to hand
    :func:`~mrsi_pipeline.sim.phantom.build_phantom`, and the 3x3 array of the
    value each block was *given*, which is the truth a block fit is scored
    against.

    **This is the phantom that tests the Fermi choice.** A smooth tissue gradient
    partly hides apodisation, because a blurred voxel's neighbours resemble it;
    sharp block boundaries do not. Fermi is a spatial low-pass, so heavier
    apodisation bleeds content across those boundaries and the reported contrast
    falls short of the contrast put in.

    ⚠️ **But the first run says the acquisition, not the filter, is the binding
    constraint.** A 3x3 block is 3 x 5 mm = **15 mm**, and an acquired voxel is
    160/16 = **10 mm**, so a block is 1.5 acquired voxels across and the pattern
    is barely sampled before any apodisation. Recovered contrast with **no Fermi
    at all** is only 62 % (Glu), 58 % (NAA), 42 % (MYO). The filter choice then
    moves NAA monotonically -- 58 / 53 / 50 / 45 % for none / 90-10 / 75-40 /
    MATLAB -- which is the expected cost, but the whole span is small against
    the ~40 % already lost to the voxel size.

    Glu and MYO are **non-monotonic** across the same filters (Glu 62/67/76/71,
    MYO 42/54/35/27) with five realisations, so they are not resolving the
    filter. Treat NAA as the readable one until the replicate count is raised.
    """
    corners = [(a, b, c) for a in (+1, -1) for b in (+1, -1) for c in (+1, -1)]
    per_block = {name: np.ones((3, 3)) for name in metabolites}
    order = [(r, c) for r in range(3) for c in range(3)]
    centre = (1, 1)
    outer = [pos for pos in order if pos != centre]
    for pos, corner in zip(outer, corners):
        for name, sign in zip(metabolites, corner):
            per_block[name][pos] = 1.0 + sign * delta

    maps = {}
    for name, blocks in per_block.items():
        sub = np.repeat(np.repeat(blocks, 3, axis=0), 3, axis=1)   # 9x9
        maps[name] = _to_acquired(sub, matrix, analysed, fov_mm, subvoxel_mm)
    return maps, per_block


def _to_acquired(sub: np.ndarray, matrix, analysed, fov_mm, subvoxel_mm):
    from .arm3 import resample_map

    out = resample_map(sub.ravel(), matrix, analysed=analysed, fov_mm=fov_mm,
                       subvoxel_mm=subvoxel_mm)
    return out / out.mean()


def acquired_stripes(matrix: tuple[int, int], *, period_voxels: int,
                     delta: float = BLOCK_DELTA,
                     metabolites: tuple[str, ...] = BLOCK_METABOLITES,
                     axis: int = 0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """A square-wave composition defined **on the acquired grid**.

    Returns ``(maps, given)`` with ``given`` the per-acquired-voxel multiplier.
    No resampling is involved, which is the entire point: a pattern specified per
    *sub-voxel* has structure finer than the acquisition and aliases, so the
    recovered contrast is not a measurement of anything. Nine 5 mm analysed rows
    come from 4.5 acquired voxels and collapse onto five distinct reconstructed
    rows; regressing nine given values against five independent measurements
    returned slopes as high as 278 %.

    Defined at the acquired resolution the pattern is sampled by construction, so
    the recovered contrast separates what the **filter** costs from what the
    **voxel size** costs -- which is the question a block phantom was meant to
    answer and could not.

    ⚠️ **AND IT STILL CANNOT MEASURE THE FILTER, for a reason no phantom fixes.**
    The box is 45x50 mm against 10 mm voxels: **4.5 x 5.0 independent samples in
    total**. An MTF needs several cycles of a pattern inside the object; 4.5
    samples holds one to two. Measured contrast recovery is then dominated by
    where the pattern happens to sit relative to the box edge, and comes out
    erratic across periods even in a purely geometric calculation with no noise
    at all (none 54/74/79/90 %, 90-10 31/18/42/36 %, MATLAB 5/62/40/103 %).

    The normalisation is not the problem -- dividing by the uniform-object
    response is exact, a flat pattern giving ``max |r/u - 1| = 0``. The object
    is the problem.

    **Use the PSF metrics instead**, which is what set the 75/40 default in the
    first place: PSF FWHM, sidelobe level and energy beyond +-1 acquired voxel,
    computed analytically from the k-space window. Those need no object at all,
    so they are not limited by its 4.5 samples. This function is kept because a
    pattern at the acquired resolution is the right *construction* -- it is worth
    having if the geometry ever changes -- but on this acquisition the question
    it was built for is already answered by §3.6's PSF table.
    """
    index = np.arange(matrix[axis])
    centre = (matrix[axis] - 1) / 2.0
    half = period_voxels / 2.0
    given = 1.0 + delta * np.where(
        np.floor((index - centre) / half) % 2 == 0, 1.0, -1.0)
    shape = [1, 1]
    shape[axis] = matrix[axis]
    pattern = np.broadcast_to(given.reshape(shape), matrix).astype(float)
    return {name: pattern / pattern.mean() for name in metabolites}, given


def stripe_composition(matrix: tuple[int, int], *, period_subvoxels: int,
                       delta: float = BLOCK_DELTA,
                       metabolites: tuple[str, ...] = BLOCK_METABOLITES,
                       analysed: int = 9, fov_mm: float = 160.0,
                       subvoxel_mm: float = 5.0
                       ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """A square-wave composition along one axis, at a chosen spatial period.

    Returns ``(acquired_maps, given)`` where ``given`` is the multiplier applied
    to each of the ``analysed`` rows -- the truth a per-row fit is scored against.

    **This is what separates filter blur from sampling loss**, which the 3x3
    block phantom could not. Block contrast there was recovered at only ~60 %
    with no apodisation at all, because a 15 mm block is 1.5 acquired voxels; the
    filter's effect sat on top of a much larger sampling loss and could not be
    read off. Sweeping the *period* makes that an MTF: the acquisition sets where
    the curve falls off, and the filter lowers the whole curve. Where the two
    separate, the filter choice is measurable.

    One axis only, so the other can be summed over for SNR without touching the
    pattern.
    """
    rows = np.arange(analysed)
    half = period_subvoxels / 2.0
    given = 1.0 + delta * np.where(np.floor(rows / half) % 2 == 0, 1.0, -1.0)
    grid = np.repeat(given[:, None], analysed, axis=1)
    maps = {name: _to_acquired(grid, matrix, analysed, fov_mm, subvoxel_mm)
            for name in metabolites}
    return maps, given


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


def spatial_response(maps: dict[str, np.ndarray], *, size: int,
                     fermi_cutoff: float | None = None,
                     fermi_kt: float | None = None) -> dict[str, np.ndarray]:
    """Push each metabolite's spatial distribution through the recon's own path.

    **This is what makes a per-voxel truth possible on a heterogeneous phantom.**
    The zero-fill interpolates, so a reconstructed voxel's true content is not
    the acquired voxel's -- it is the PSF-weighted blend of its neighbours, and
    on a composition gradient those neighbours differ. Scoring against the
    acquired map would charge the estimator for the recon's own interpolation.

    The recon is linear in the spatial coordinate, so a metabolite's amplitude
    per reconstructed voxel is its distribution put through the same transforms.
    ECC is omitted: it is phase-only and unit-modulus, so it cannot change an
    amplitude.
    """
    from ..recon.fermi import apply_fermi
    from ..recon.recon import apply_spatial_path, combine_coils
    from ..recon.spatial import image_to_acquired_kspace, kspace_to_image

    out = {}
    for name, weights in maps.items():
        volume = np.repeat(np.asarray(weights, dtype=complex)[:, :, None], 2,
                           axis=2)
        kspace = image_to_acquired_kspace(volume)
        if fermi_cutoff is not None:
            kspace = apply_fermi(kspace, cutoff=fermi_cutoff, kt=fermi_kt)
        combined = combine_coils(iter([kspace_to_image(kspace)]), what="truth")
        out[name] = np.abs(apply_spatial_path(combined, 1.0, size)[:, :, 0])
    return out


def voxel_truth_ratios(amplitudes: dict[str, float],
                       response: dict[str, np.ndarray],
                       names: list[str]) -> dict[str, np.ndarray]:
    """Per-reconstructed-voxel true ratio to Cre+PCr, as a map."""
    denominator = (amplitudes["Cre"] * response["Cre"]
                   + amplitudes["PCr"] * response["PCr"])
    safe = np.where(denominator > 0, denominator, np.nan)
    return {m: amplitudes[m] * response[m] / safe for m in names
            if m in response}


def estimator_truths(amplitudes: dict[str, float],
                     response: dict[str, np.ndarray],
                     names: list[str],
                     region: list[tuple[int, int]]) -> tuple[dict, dict]:
    """The two truths the two estimators are actually estimating.

    §3.1's distinction, and it is **not** a technicality on a heterogeneous
    phantom: fit-then-average estimates the **mean of ratios** over the region,
    average-then-fit the **ratio of means**. They coincide only where the
    denominator is uniform. Scoring both against one number would charge one
    estimator for a difference that is definitional rather than an error.
    """
    rows = np.array([v[0] for v in region])
    cols = np.array([v[1] for v in region])
    per_voxel = voxel_truth_ratios(amplitudes, response, names)
    mean_of_ratios = {m: float(np.nanmean(v[rows, cols]))
                      for m, v in per_voxel.items()}
    denominator = float((amplitudes["Cre"] * response["Cre"][rows, cols]
                         + amplitudes["PCr"] * response["PCr"][rows, cols]).sum())
    ratio_of_means = {m: float(amplitudes[m] * response[m][rows, cols].sum()
                               / denominator)
                      for m in names if m in response}
    return mean_of_ratios, ratio_of_means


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
