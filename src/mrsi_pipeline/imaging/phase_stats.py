"""Per-voxel phase-map (B0) statistics over the analyzed MRSI grid."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dicom import Volume
from .labels import macro_position_label
from .pfile import MRSIGeometry


def _sample_box(phase: Volume, center, row_dir, col_dir, normal, size,
                nsamp=(5, 5, 3), magnitude: Volume | None = None,
                mag_thr: float | None = None) -> np.ndarray:
    """Trilinearly sample the phase volume on a grid filling one voxel box (Hz).

    If ``magnitude``/``mag_thr`` are given, samples where the magnitude is below
    the threshold (out of brain) are dropped.
    """
    from scipy.ndimage import map_coordinates

    hs = np.asarray(size, float) / 2.0
    us = np.linspace(-hs[0], hs[0], nsamp[0])
    vs = np.linspace(-hs[1], hs[1], nsamp[1])
    ws = np.linspace(-hs[2], hs[2], nsamp[2])
    U, V, W = np.meshgrid(us, vs, ws, indexing="ij")
    pts = (
        np.asarray(center, float)[None, :]
        + U.ravel()[:, None] * row_dir
        + V.ravel()[:, None] * col_dir
        + W.ravel()[:, None] * normal
    )
    ijk = phase.world_to_voxel(pts)
    vals = map_coordinates(
        phase.data, [ijk[:, 0], ijk[:, 1], ijk[:, 2]], order=1, mode="constant", cval=np.nan
    )
    keep = np.isfinite(vals)
    if magnitude is not None and mag_thr is not None:
        mijk = magnitude.world_to_voxel(pts)
        mvals = map_coordinates(
            magnitude.data, [mijk[:, 0], mijk[:, 1], mijk[:, 2]], order=1, mode="constant", cval=0.0
        )
        keep = keep & (mvals >= mag_thr)
    return vals[keep]


def _stats_row(label: str, level: str, center, vals: np.ndarray) -> dict:
    if vals.size == 0:
        m = sd = lo = hi = med = np.nan
    else:
        m, sd, lo, hi, med = (
            float(np.mean(vals)), float(np.std(vals)), float(np.min(vals)),
            float(np.max(vals)), float(np.median(vals)),
        )
    return {
        "level": level, "label": label,
        "R": float(center[0]), "A": float(center[1]), "S": float(center[2]),
        "mean_hz": m, "sd_hz": sd, "min_hz": lo, "max_hz": hi, "median_hz": med,
        "n_samples": int(vals.size),
    }


def phase_stats(geom: MRSIGeometry, phase: Volume, macro_n: int = 9, block: int = 3,
                include_subvoxels: bool = True, magnitude: Volume | None = None,
                mask_frac: float = 0.08, n_cols: int | None = None,
                n_rows: int | None = None) -> pd.DataFrame:
    """Field-map Hz stats per analyzed voxel, at macro (3×3) and sub-voxel levels.

    Sub-voxels cover the full analyzed grid (default :meth:`analyzed_shape`, e.g.
    9×9 or 9×11); the macro rows are the central ``macro_n×macro_n`` 3×3 blocks.
    ``magnitude`` (with ``mask_frac``) restricts stats to in-brain samples.
    """
    vx, vy = geom.voxel_size
    thick = geom.slice_thickness
    mag_thr = None
    if magnitude is not None:
        pos = magnitude.data[magnitude.data > 0]
        if pos.size:
            mag_thr = mask_frac * float(np.percentile(pos, 95))

    def sample(c, size):
        return _sample_box(phase, c, geom.row_dir, geom.col_dir, geom.normal, size,
                           magnitude=magnitude, mag_thr=mag_thr)

    rows: list[dict] = []

    # macro-voxels (central macro_n x macro_n grouped into 3x3 averaged blocks)
    macro_idx = geom.analyzed_indices(macro_n, macro_n)
    sx, sy = macro_idx[0]
    per = macro_n // block
    for mj in range(per):
        for mi in range(per):
            centers = [
                geom.cell_center(sx + mi * block + dx, sy + mj * block + dy)
                for dy in range(block) for dx in range(block)
            ]
            c = np.mean(centers, axis=0)
            vals = sample(c, (vx * block, vy * block, thick))
            rows.append(_stats_row(macro_position_label(mi, mj, per), "3x3", c, vals))

    if include_subvoxels:  # full analyzed grid (e.g. 9x9 or 9x11)
        for ix, iy in geom.analyzed_indices(n_cols, n_rows):
            c = geom.cell_center(ix, iy)
            vals = sample(c, (vx, vy, thick))
            rows.append(_stats_row(f"{ix},{iy}", "sub", c, vals))

    return pd.DataFrame(rows)
