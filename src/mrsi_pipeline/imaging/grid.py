"""Project the MRSI voxel grid and PRESS box into a sampled plane.

Produces matplotlib-ready in-plane polygons (mm, relative to the plane center)
from an :class:`~mrsi_pipeline.imaging.pfile.MRSIGeometry` and a
:class:`~mrsi_pipeline.imaging.reslice.Plane`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .labels import macro_position_label
from .pfile import MRSIGeometry
from .reslice import Plane

# Distinct colors for the analyzed macro-voxels (matches the paper's E borders).
MACRO_COLORS = [
    "#e6194b", "#f58231", "#ffe119", "#3cb44b", "#42d4f4",
    "#4363d8", "#911eb4", "#f032e6", "#a9a9a9",
]


@dataclass
class CellPolygon:
    label: str
    uv: np.ndarray  # (4,2) closed loop appended by the caller if needed
    color: str


def _closed(uv: np.ndarray) -> np.ndarray:
    return np.vstack([uv, uv[:1]])


def subvoxel_polygons(geom: MRSIGeometry, plane: Plane, n_cols=None, n_rows=None):
    """Thin outlines for the analyzed sub-voxels (default full grid), into ``plane``."""
    out = []
    for ix, iy in geom.analyzed_indices(n_cols, n_rows):
        uv = plane.world_to_pixel(geom.cell_corners(ix, iy))
        out.append(CellPolygon(label=f"{ix},{iy}", uv=uv, color="cyan"))
    return out


def macro_polygons(geom: MRSIGeometry, plane: Plane, n: int = 9, block: int = 3):
    """Color-coded outlines for the analyzed 3×3-averaged macro-voxels.

    The central ``n×n`` sub-voxel grid groups into ``(n/block)²`` macro-voxels
    (default 3×3 → 9 macro cells), each color-coded to match the paper's panel E.
    """
    if n % block:
        raise ValueError(f"n={n} not divisible by block={block}")
    idx = geom.analyzed_indices(n)
    start_x = idx[0][0]
    start_y = idx[0][1]
    per = n // block  # macro cells per side
    out = []
    for mj in range(per):
        for mi in range(per):
            ix0 = start_x + mi * block
            iy0 = start_y + mj * block
            # outer corners of the block-by-block sub-voxel region
            c00 = geom.cell_corners(ix0, iy0)[0]
            c10 = geom.cell_corners(ix0 + block - 1, iy0)[1]
            c11 = geom.cell_corners(ix0 + block - 1, iy0 + block - 1)[2]
            c01 = geom.cell_corners(ix0, iy0 + block - 1)[3]
            uv = plane.world_to_pixel(np.array([c00, c10, c11, c01]))
            k = mj * per + mi
            out.append(CellPolygon(label=macro_position_label(mi, mj, per), uv=uv,
                                   color=MACRO_COLORS[k % len(MACRO_COLORS)]))
    return out


def press_polygon(geom: MRSIGeometry, plane: Plane) -> np.ndarray:
    """(4,2) in-plane polygon of the PRESS excited box."""
    return plane.world_to_pixel(geom.press_corners())


def project_hull(plane: Plane, pts3d: np.ndarray) -> np.ndarray:
    """Ordered in-plane convex-hull outline of projected 3D points (closed loop)."""
    from scipy.spatial import ConvexHull

    uv = plane.world_to_pixel(np.asarray(pts3d, float))
    hull = ConvexHull(uv)
    loop = uv[hull.vertices]
    return np.vstack([loop, loop[:1]])


def draw_polygons(ax, polys, closed: bool = True, lw: float = 1.0, **kw):
    """Convenience: plot a list of CellPolygon onto a matplotlib axis."""
    for p in polys:
        uv = _closed(p.uv) if closed else p.uv
        ax.plot(uv[:, 0], uv[:, 1], color=p.color, lw=lw, **kw)
