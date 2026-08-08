"""Arm 3 of the §3.11 bias study: bias against local shim quality.

RH's item 3: "A spatially varying T2* from the acquired phase map will then be
used to visualize impact of local shim gradients on bias. Analysis by exploring
the 9 3x3 arrays."

This is §3.11's **disqualifying test**. If bias varies with local shim quality
then it varies within a slab and between subjects, and a group difference in Glu
can be manufactured by a difference in shim rather than in biology. The nine 3x3
blocks make it answerable inside one study: testcsi53's blocks span 1.49-3.59 Hz
of local dispersion, a 2.4x range, which is the independent variable.

**Two field statistics, two jobs, and they must not be conflated.** The
*within*-voxel spread (``sd_hz``, 0.73-3.87 Hz here, median 1.83) broadens each
voxel's line -- spatially varying T2\\*, carried by ``extra_gaussian_hz``. The
*between*-voxel spread (``mean_hz``, SD 2.27 Hz) dephases any sum over voxels --
carried by ``b0_offsets``. One costs linewidth, the other costs coherence.

**The map is scaled rather than re-acquired**: x0 is the flat-field control and
must show no trend at all, x0.5 stands for an AC/DC-improved residual, x1 is the
study as measured, x2 a degraded one. Spatial structure stays real and fixed;
only its amplitude moves, so a trend across the scales is attributable to shim
amplitude and nothing else.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..recon.ecc import ECCSettings
from ..recon.fermi import (DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                           sage_parameters)
from .arm1 import (ARM1_WATER_RATIO, _fit, scored_metabolites,
                   summed_absolute_bias, truth_ratios)
from .phantom import (DEFAULT_TAPER_PPM, LOCALISATION_PPM, MIN_WATER_RATIO_FOR_ECC, build_phantom,
                      eddy_transient, _phase_encode_noise)
from .truth import GroundTruth

#: Amplitude multipliers on the measured field map. 0 is the control.
DEFAULT_MAP_SCALES = (0.0, 2.0, 4.0)
#: ⚠️ x1 is NOT the in vivo condition. Per-block LCModel FWHM: x1 gives a median
#: of 0.024 ppm against the observed 0.048, because ``extra_gaussian_hz`` is
#: built from the phase map's *within-voxel* SD alone, which is smoothed
#: relative to true dephasing. **x2 matches** (0.043, knots 35 vs 34) and x4
#: overshoots, so the pair brackets the observed spread. x0 is kept as the
#: flat-field control; x0.5 and x1 are dropped as unphysical.

#: A Gaussian's FWHM is 2*sqrt(2 ln2) times its SD. The within-voxel field
#: spread is quoted as an SD, the apodisation wants a FWHM.
FWHM_PER_SD = 2.0 * np.sqrt(2.0 * np.log(2.0))

#: Analysed grid: 9x9 sub-voxels at the centre of the zero-filled volume, in
#: three-by-three blocks. Labels match ``imaging.labels.macro_position_label``.
BLOCK = 3
BLOCK_LABELS = ("UL", "UC", "UR", "CL", "CC", "CR", "BL", "BC", "BR")


@dataclass
class BlockResult:
    """One 3x3 block under one condition."""

    label: str
    map_scale: float
    sigma: float
    replicate: int
    local_sd_hz: float          # the independent variable
    local_mean_hz: float
    snr: float
    n_knots: int
    #: LCModel's own FWHM. Recorded because arm 3's whole premise is that the
    #: simulated blocks span the observed linewidth range, and the x1 map turned
    #: out to run at half of it — x2 is the condition that matches in vivo.
    fwhm_ppm: float
    ratios: dict[str, float]


def acquired_field_stats(geometry, phase, magnitude=None, *, mask_frac=0.08,
                         analysed: int = 9):
    """Within-voxel field SD sampled over the **acquired** voxel, not the cell.

    ⚠️ **`phase_stats` samples `geom.voxel_size`, which is the analysed 5 mm
    cell** — but the phantom broadens *acquired* 10 mm voxels, and a field
    gradient spreads further across 10 mm than across 5. Feeding the cell-sized
    SD to the phantom therefore under-broadens it. Measured on testcsi53: median
    within-box SD **1.83 Hz over the 5 mm cell against 2.22 Hz over the 10 mm
    voxel**, a factor of 1.21, which carries the simulated linewidth from
    0.0415 to 0.0483 ppm.

    Slice thickness is included either way — that was not the omission.

    ⚠️ **This does not fully close the gap.** The in vivo per-block linewidth is
    0.048 ppm as LCModel reports it, i.e. ~0.0585 true at its ~18 % under-report,
    so ~1.2x remains. `resample_map`'s averaging of the 9x9 map onto the 16x16
    grid smooths the SD further and is the likely remainder; the plan's original
    linewidth budget also predicted the phase map under-representing true
    dephasing (5.11 Hz against an observed 6.13).
    """
    import numpy as np

    from ..imaging.phase_stats import _sample_box

    threshold = None
    if magnitude is not None:
        positive = magnitude.data[magnitude.data > 0]
        if positive.size:
            threshold = mask_frac * float(np.percentile(positive, 95))
    vx, vy = geometry.voxel_size
    # The acquired voxel is two analysed cells across in each direction.
    size = (2.0 * vx, 2.0 * vy, geometry.slice_thickness)
    out = []
    for ix, iy in geometry.analyzed_indices(analysed, analysed):
        values = _sample_box(phase, geometry.cell_center(ix, iy), geometry.row_dir,
                             geometry.col_dir, geometry.normal, size,
                             magnitude=magnitude, mag_thr=threshold)
        out.append(float(np.std(values)) if values.size > 8 else np.nan)
    return np.array(out)


def resample_map(values: np.ndarray, matrix: tuple[int, int], *,
                 analysed: int = 9, fov_mm: float = 160.0,
                 subvoxel_mm: float = 5.0) -> np.ndarray:
    """Put an ``analysed x analysed`` field map onto the acquired matrix.

    The map is measured on the analysed sub-voxel grid (9x9 at 5 mm = 45 mm),
    which covers only the middle of a 160 mm FOV. Each acquired voxel is
    **averaged** over the sub-voxels it covers, which is what an acquired voxel
    physically does to the field, and is not the same as sampling the nearest
    one: with an even matrix the acquired centres fall *between* sub-voxels, so
    nearest-neighbour never reads the central sub-voxel at all.

    Outside the analysed extent the edge value is held rather than extrapolated.
    The phantom's object is the PRESS box, so what happens beyond it is
    unobserved either way, and a smooth extrapolation would put structure in the
    simulation that no measurement supports.
    """
    grid = np.asarray(values, dtype=float).reshape(analysed, analysed)
    acquired_mm = fov_mm / matrix[0]

    # Work in millimetres from the FOV centre, not in index arithmetic. An
    # acquired voxel averages the sub-voxels whose *centres* lie inside it.
    sub_centres = (np.arange(analysed) - (analysed - 1) / 2.0) * subvoxel_mm

    def covered(index: int, count: int) -> np.ndarray:
        centre = (index - (count - 1) / 2.0) * acquired_mm
        # Half-open, so a sub-voxel sitting exactly on the boundary between two
        # acquired voxels is counted once. With an even matrix the two grids are
        # offset by half an acquired voxel and this happens for every other one,
        # so a strict comparison drops them from both.
        offset = sub_centres - centre
        inside = np.flatnonzero((offset >= -acquired_mm / 2.0)
                                & (offset < acquired_mm / 2.0))
        if inside.size:
            return inside
        # Outside the analysed extent: hold the nearest edge rather than
        # extrapolate, since nothing was measured out there.
        return np.array([int(np.argmin(np.abs(sub_centres - centre)))])

    rows_for = [covered(i, matrix[0]) for i in range(matrix[0])]
    cols_for = [covered(j, matrix[1]) for j in range(matrix[1])]
    out = np.empty(matrix, dtype=float)
    for i in range(matrix[0]):
        for j in range(matrix[1]):
            out[i, j] = grid[np.ix_(rows_for[i], cols_for[j])].mean()
    return out


def block_indices(size: int, analysed: int = 9) -> dict[str, tuple[slice, slice]]:
    """Zero-filled-volume slices for each 3x3 block of the analysed grid."""
    start = size // 2 - analysed // 2
    out = {}
    for index, label in enumerate(BLOCK_LABELS):
        row, col = divmod(index, analysed // BLOCK)
        out[label] = (
            slice(start + row * BLOCK, start + (row + 1) * BLOCK),
            slice(start + col * BLOCK, start + (col + 1) * BLOCK),
        )
    return out


def block_field_stats(mean_hz: np.ndarray, sd_hz: np.ndarray, analysed: int = 9
                      ) -> dict[str, tuple[float, float]]:
    """Per-block ``(local sd, local mean)`` from the sub-voxel map."""
    m = np.asarray(mean_hz, float).reshape(analysed, analysed)
    s = np.asarray(sd_hz, float).reshape(analysed, analysed)
    out = {}
    for index, label in enumerate(BLOCK_LABELS):
        row, col = divmod(index, analysed // BLOCK)
        rows = slice(row * BLOCK, (row + 1) * BLOCK)
        cols = slice(col * BLOCK, (col + 1) * BLOCK)
        # Local dispersion is the spread *within* the block, plus the mean of
        # each sub-voxel's own within-voxel spread: both are shim residual.
        out[label] = (float(np.hypot(m[rows, cols].std(), s[rows, cols].mean())),
                      float(m[rows, cols].mean()))
    return out


def run_arm3(
    truth: GroundTruth,
    out_dir: Path,
    *,
    basis_path: Path,
    basis,
    mean_hz: np.ndarray,
    sd_hz: np.ndarray,
    points: int,
    dwell: float,
    hzppm: float,
    map_scales: tuple[float, ...] = DEFAULT_MAP_SCALES,
    sigmas: tuple[float, ...] = (8e-4, 3.2e-3),
    replicates: int = 6,
    matrix: tuple[int, int] = (16, 16),
    fov_mm: tuple[float, float] = (160.0, 160.0),
    box_mm: tuple[float, float] = (45.0, 50.0),
    eddy_scale: float = 1.0,
    seed: int = 11,
    workers: int = 10,
    lcmodel: Path | None = None,
    taper_ppm: float = DEFAULT_TAPER_PPM,
) -> list[BlockResult]:
    """Reconstruct with the scaled field map and fit each 3x3 block."""
    from concurrent.futures import ThreadPoolExecutor

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                                 matrix[0])
    size = 2 * matrix[0]
    blocks = block_indices(size)
    stats = block_field_stats(mean_hz, sd_hz)

    offsets_1x = resample_map(mean_hz, matrix, fov_mm=fov_mm[0])
    offsets_1x = offsets_1x - offsets_1x.mean()      # a common shift is not shim
    widths_1x = resample_map(sd_hz, matrix, fov_mm=fov_mm[0]) * FWHM_PER_SD

    common = dict(matrix=matrix, fov_mm=fov_mm, box_mm=box_mm, points=points,
                  taper_ppm=taper_ppm,
                  dwell=dwell, hzppm=hzppm, metabolite_ppm=LOCALISATION_PPM,
                  basis=basis)
    if eddy_scale:
        common["eddy_phase"] = eddy_transient(matrix, points, dwell, seed=seed)

    phantoms, references = {}, {}
    for scale in map_scales:
        extra = dict(b0_offsets=offsets_1x * scale,
                     extra_gaussian_hz=widths_1x * scale)
        probe = build_phantom(truth, water_amplitude=1e6, **common, **extra)
        phantoms[scale] = build_phantom(
            truth, water_amplitude=ARM1_WATER_RATIO * 1e6 / probe.meta["water_ratio"],
            **common, **extra)
        assert phantoms[scale].meta["water_ratio"] >= MIN_WATER_RATIO_FOR_ECC
        references[scale] = float(np.abs(build_phantom(
            truth, water_amplitude=0.0, **common, **extra).kspace).max())

    jobs = [(s, g, r) for s in map_scales for g in sigmas
            for r in range(replicates)]

    def one(job) -> list[BlockResult]:
        scale, sigma, replicate = job
        phantom = phantoms[scale]
        noisy = replace(phantom, kspace=phantom.kspace + _phase_encode_noise(
            phantom.kspace.shape, references[scale] * sigma, replicate))
        volume = noisy.reconstruct(size, fermi=True, fermi_cutoff=cutoff,
                                   fermi_kt=kt,
                                   ecc_zf=ECCSettings(extrapolation="linear"))
        results = []
        for label, (rows, cols) in blocks.items():
            fid = volume[rows, cols].reshape(-1, points).sum(axis=0)
            tag = f"m{scale:.1f}_s{sigma:.1e}_r{replicate}_{label}"
            ratios, tab = _fit(fid, tag, out_dir, basis=basis_path,
                               hzppm=hzppm, dwell=dwell, points=points,
                               lcmodel=lcmodel)
            local_sd, local_mean = stats[label]
            results.append(BlockResult(label, scale, sigma, replicate,
                                       local_sd * scale, local_mean * scale,
                                       tab.snr, tab.n_knots, tab.fwhm_ppm,
                                       ratios))
        return results

    out: list[BlockResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(one, jobs):
            out.extend(batch)
    return out


def write_blocks(results: list[BlockResult], truth: GroundTruth, path: Path
                 ) -> Path:
    reference = truth_ratios(truth)
    names = scored_metabolites(truth)
    path = Path(path)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["block", "map_scale", "sigma", "replicate",
                         "local_sd_hz", "local_mean_hz", "snr", "n_knots",
                         "fwhm_ppm",
                         "metabolite", "truth", "measured", "bias_pct",
                         "sum_abs_bias_tcr"])
        for r in results:
            total = summed_absolute_bias(r.ratios, reference, names)
            for name, want in reference.items():
                got = r.ratios.get(name)
                bias = "" if got is None or not want else round(
                    100.0 * (got - want) / want, 3)
                writer.writerow([
                    r.label, r.map_scale, r.sigma, r.replicate,
                    round(r.local_sd_hz, 3), round(r.local_mean_hz, 3),
                    r.snr, r.n_knots, r.fwhm_ppm, name, round(want, 5),
                    "" if got is None else round(got, 5), bias, round(total, 5)])
    return path
