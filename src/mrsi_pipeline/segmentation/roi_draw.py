"""Drawing logic for the manual ROI editor, kept free of Qt so it can be tested.

:class:`SliceMapper` maps a native slice of a volume to a 2D display array in
radiological orientation (subject's right on the screen's left; anterior up on an
axial, superior up on a coronal or sagittal, anterior left on a sagittal), and
back from a display pixel to a voxel. :class:`MaskEditor` holds the mask and does
brush, erase, polygon fill, clear and undo on it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VIEWS = ("axial", "coronal", "sagittal")

#: view -> (world axis normal to the slice, world axis to the screen's right and its
#: sign, world axis up). World axes are RAS+: 0 = x (toward the subject's right),
#: 1 = y (anterior), 2 = z (superior).
_VIEW_AXES = {
    "axial": (2, (0, -1.0), 1),     # screen right = subject's left; up = anterior
    "coronal": (1, (0, -1.0), 2),   # screen right = subject's left; up = superior
    "sagittal": (0, (1, -1.0), 2),  # screen right = posterior; up = superior
}


@dataclass(frozen=True)
class ViewAxes:
    slice_axis: int
    h_axis: int
    v_axis: int
    h_flip: bool
    v_flip: bool


class SliceMapper:
    """Native slicing of a volume with affine ``affine`` and ``shape``."""

    def __init__(self, affine, shape):
        self.affine = np.asarray(affine, float)
        self.shape = tuple(int(n) for n in shape[:3])
        m = self.affine[:3, :3]
        self.spacing = np.linalg.norm(m, axis=0)
        self.cos = m / np.where(self.spacing > 0, self.spacing, 1.0)

    def axes(self, view: str) -> ViewAxes:
        normal, (h_world, h_sign), v_world = _VIEW_AXES[view]
        c = np.abs(self.cos)
        s = int(np.argmax(c[normal]))
        rest = [d for d in range(3) if d != s]
        h = max(rest, key=lambda d: c[h_world, d])
        v = next(d for d in rest if d != h)
        h_flip = np.sign(self.cos[h_world, h]) != np.sign(h_sign)
        v_flip = self.cos[v_world, v] < 0
        return ViewAxes(s, h, v, bool(h_flip), bool(v_flip))

    def n_slices(self, view: str) -> int:
        return self.shape[self.axes(view).slice_axis]

    def display_shape(self, view: str) -> tuple[int, int]:
        ax = self.axes(view)
        return self.shape[ax.v_axis], self.shape[ax.h_axis]

    def pixel_mm(self, view: str) -> tuple[float, float]:
        """``(horizontal, vertical)`` pixel size in mm."""
        ax = self.axes(view)
        return float(self.spacing[ax.h_axis]), float(self.spacing[ax.v_axis])

    def get_slice(self, data: np.ndarray, view: str, index: int) -> np.ndarray:
        """``(rows, cols)`` display array; row 0 is the BOTTOM (imshow origin='lower')."""
        ax = self.axes(view)
        sl = [slice(None)] * 3
        sl[ax.slice_axis] = int(index)
        a = np.asarray(data)[tuple(sl)]
        rest = [d for d in range(3) if d != ax.slice_axis]
        if rest.index(ax.v_axis) != 0:
            a = a.T
        if ax.v_flip:
            a = a[::-1, :]
        if ax.h_flip:
            a = a[:, ::-1]
        return a

    def voxels(self, view: str, index: int, rows, cols) -> tuple[np.ndarray, ...]:
        """Voxel index arrays ``(i, j, k)`` for display pixels ``(rows, cols)``."""
        ax = self.axes(view)
        rows = np.asarray(rows, int)
        cols = np.asarray(cols, int)
        nv, nh = self.shape[ax.v_axis], self.shape[ax.h_axis]
        vi = nv - 1 - rows if ax.v_flip else rows
        hi = nh - 1 - cols if ax.h_flip else cols
        out = [None, None, None]
        out[ax.slice_axis] = np.full(rows.shape, int(index))
        out[ax.h_axis] = hi
        out[ax.v_axis] = vi
        return tuple(out)

    def world_points(self, view: str, index: int) -> np.ndarray:
        """``(rows, cols, 3)`` world coordinates of every display pixel's center."""
        nr, nc = self.display_shape(view)
        rr, cc = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        ijk = np.stack(self.voxels(view, index, rr.ravel(), cc.ravel()), axis=1)
        pts = ijk @ self.affine[:3, :3].T + self.affine[:3, 3]
        return pts.reshape(nr, nc, 3)


def disc_pixels(center_rc, radius_mm: float, pixel_mm, display_shape) -> tuple[np.ndarray, np.ndarray]:
    """Display pixels within ``radius_mm`` of ``center_rc`` (row, col floats)."""
    r0, c0 = center_rc
    dh, dv = pixel_mm
    nr, nc = display_shape
    rr = max(1, int(np.ceil(radius_mm / dv)))
    rc = max(1, int(np.ceil(radius_mm / dh)))
    rows = np.arange(int(round(r0)) - rr, int(round(r0)) + rr + 1)
    cols = np.arange(int(round(c0)) - rc, int(round(c0)) + rc + 1)
    R, C = np.meshgrid(rows, cols, indexing="ij")
    keep = (((R - r0) * dv) ** 2 + ((C - c0) * dh) ** 2 <= max(radius_mm, 0.5 * min(dh, dv)) ** 2)
    keep &= (R >= 0) & (R < nr) & (C >= 0) & (C < nc)
    return R[keep], C[keep]


def polygon_pixels(vertices_xy, display_shape) -> tuple[np.ndarray, np.ndarray]:
    """Display pixels whose centers fall inside the polygon (x = col, y = row)."""
    from matplotlib.path import Path

    nr, nc = display_shape
    verts = np.asarray(vertices_xy, float)
    if len(verts) < 3:
        return np.zeros(0, int), np.zeros(0, int)
    lo = np.floor(verts.min(0)).astype(int)
    hi = np.ceil(verts.max(0)).astype(int)
    cols = np.arange(max(lo[0], 0), min(hi[0], nc - 1) + 1)
    rows = np.arange(max(lo[1], 0), min(hi[1], nr - 1) + 1)
    if cols.size == 0 or rows.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    C, R = np.meshgrid(cols, rows)
    inside = Path(verts).contains_points(np.stack([C.ravel(), R.ravel()], axis=1))
    return R.ravel()[inside], C.ravel()[inside]


class MaskEditor:
    """The mask being drawn (uint8, BraTS 2023 values) with an undo stack."""

    MAX_UNDO = 100

    def __init__(self, mask: np.ndarray):
        self.mask = np.asarray(mask).astype(np.uint8).copy()
        self._undo: list[tuple[tuple[np.ndarray, ...], np.ndarray]] = []
        self._stroke_start: int | None = None
        self.dirty = False

    def _apply(self, idx: tuple[np.ndarray, ...], new_values) -> int:
        if idx[0].size == 0:
            return 0
        old = self.mask[idx].copy()
        new = np.broadcast_to(np.asarray(new_values, np.uint8), old.shape)
        changed = old != new
        if not changed.any():
            return 0
        sel = tuple(a[changed] for a in idx)
        self._undo.append((sel, old[changed]))
        if self._stroke_start is None and len(self._undo) > self.MAX_UNDO:
            self._undo.pop(0)
        self.mask[sel] = new[changed]
        self.dirty = True
        return int(changed.sum())

    def paint(self, idx, value: int) -> int:
        return self._apply(idx, value)

    def erase(self, idx, value: int | None = None) -> int:
        """Set to 0; with ``value``, erase only that class."""
        if value is not None:
            keep = self.mask[idx] == value
            idx = tuple(a[keep] for a in idx)
        return self._apply(idx, 0)

    def clear(self, value: int) -> int:
        return self._apply(np.nonzero(self.mask == value), 0)

    def undo(self) -> bool:
        if not self._undo:
            return False
        sel, old = self._undo.pop()
        self.mask[sel] = old
        self.dirty = True
        return True

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    def begin_stroke(self) -> None:
        """Group the next paint/erase calls into one undo step (see end_stroke)."""
        self._stroke_start = len(self._undo)

    def end_stroke(self) -> None:
        start, self._stroke_start = self._stroke_start, None
        if start is None:
            return
        if len(self._undo) - start > 1:
            self._merge_from(start)
        while len(self._undo) > self.MAX_UNDO:
            self._undo.pop(0)

    def _merge_from(self, start: int) -> None:
        parts = self._undo[start:]
        del self._undo[start:]
        # Merge, keeping each voxel's value from BEFORE the stroke (its first entry).
        sel = tuple(np.concatenate([p[0][d] for p in parts]) for d in range(3))
        old = np.concatenate([p[1] for p in parts])
        flat = np.ravel_multi_index(sel, self.mask.shape)
        _, first = np.unique(flat, return_index=True)
        self._undo.append((tuple(a[first] for a in sel), old[first]))
