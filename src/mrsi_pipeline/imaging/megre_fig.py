"""Figures for the multi-echo GRE maps: boxes and grids on T1, R2*, QSM and SWI.

* :func:`render_svs_megre`: one single voxel, cpb-mrs style. Rows T1 / R2* / QSM /
  SWI minIP, columns the three box-frame planes through the box centre, the box in
  yellow, SWI dark spots (cpb-mrs threshold) marked inside the box.
* :func:`render_mrsi_megre`: an MRSI scan in the same layout, through the PRESS
  box's three planes, with the analysed grid drawn over every map (cells in the
  MRSI plane, cell boundaries across the slab in the other two).
"""

from __future__ import annotations

import numpy as np

from .dicom import Volume
from .grid import draw_polygons, subvoxel_polygons
from .reslice import sample_plane

#: Display range per map: (colormap, vmin, vmax, colorbar label).
STYLE = {
    "r2star": ("magma", 0.0, 60.0, "R2* (s$^{-1}$)"),
    "qsm": ("RdBu_r", -150.0, 150.0, "χ (ppb)"),
    "swi_minip": ("gray", None, None, "SWI minIP"),
    "swi": ("gray", None, None, "SWI"),
    "t1": ("gray", None, None, "T1w"),
}


def _canonical(u, v):
    """Sign the in-plane axes like the pipeline's native views (reslice.py): the
    horizontal axis toward patient left (axial/coronal) or posterior (sagittal), the
    vertical axis superior (coronal/sagittal) or anterior (axial)."""
    R, A, S = np.eye(3)
    u = u if (abs(u @ R) >= abs(u @ A) and u @ R <= 0) or (abs(u @ R) < abs(u @ A) and u @ A <= 0) else -u
    v = v if (abs(v @ S) >= abs(v @ A) and v @ S >= 0) or (abs(v @ S) < abs(v @ A) and v @ A >= 0) else -v
    return u, v


def _box_planes(g):
    """The three box-frame planes: (u, v, size_u, size_v, title), display-oriented."""
    r, c, n = (np.asarray(v, float) for v in (g.row_dir, g.col_dir, g.normal))
    s = [float(v) for v in g.press_size]
    out = []
    for (a, b, sa, sb, t) in ((r, c, s[0], s[1], "row × col"), (r, n, s[0], s[2], "row × normal"),
                              (c, n, s[1], s[2], "col × normal")):
        u, v = _canonical(a, b)
        out.append((u, v, sa, sb, t))
    return out


def _show(ax, vol: Volume, center, u, v, fov, key, px=240, window=None):
    pl = sample_plane(vol, center, u, v, fov, fov, px, px, order=1)
    img = np.asarray(pl.image, float)
    cmap, lo, hi, _ = STYLE[key]
    if window is not None:
        lo, hi = window
    elif lo is None:
        finite = img[np.isfinite(img) & (img != 0)]
        lo, hi = (np.percentile(finite, [1, 99]) if finite.size else (0, 1))
    im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, origin="lower", extent=pl.extent,
                   interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    return pl, im


def _grid_overlay(ax, geom, pl, j) -> None:
    """The analysed MRSI grid in box-frame plane ``j`` (0 row×col, 1 row×normal,
    2 col×normal): the sub-voxel cells in-plane, and in the two through-slice
    planes the cell boundaries spanning the slab."""
    if j == 0:
        draw_polygons(ax, subvoxel_polygons(geom, pl), lw=0.4, alpha=0.7)
        return
    r, c, n = (np.asarray(v, float) for v in (geom.row_dir, geom.col_dir, geom.normal))
    centre = np.asarray(geom.center, float)
    off = np.asarray(geom.press_center, float) - centre   # the plane sits at the box centre
    vx, vy = geom.voxel_size
    idx = geom.analyzed_indices()
    ci = geom.center_index
    if j == 1:        # row × normal: boundaries along row, at the box centre's column
        axis, step, cells, across = r, vx, sorted({ix for ix, _ in idx}), c * float(off @ c)
    else:             # col × normal: boundaries along col, at the box centre's row
        axis, step, cells, across = c, vy, sorted({iy for _, iy in idx}), r * float(off @ r)
    edges = [((k - ci) - 0.5) * step for k in cells] + [((cells[-1] - ci) + 0.5) * step]
    half = float(geom.slice_thickness) / 2.0
    base = centre + across
    for e in edges:
        uv = pl.world_to_pixel(np.array([base + axis * e - n * half, base + axis * e + n * half]))
        ax.plot(uv[:, 0], uv[:, 1], color="cyan", lw=0.4, alpha=0.7)
    for z in (-half, half):
        uv = pl.world_to_pixel(np.array([base + axis * edges[0] + n * z,
                                         base + axis * edges[-1] + n * z]))
        ax.plot(uv[:, 0], uv[:, 1], color="cyan", lw=0.4, alpha=0.7)


def cell_dark_thresholds(swi: Volume, geom, z: float = 2.5) -> dict:
    """Each analysed sub-voxel's SWI dark threshold, as the regional tables use.

    ``swi_dark_fraction`` is measured per sub-voxel (``inbox.subvoxel_metrics``):
    the cell's own box -- voxel size x slab thickness, sampled every
    ``SAMPLE_MM`` -- and dark = below that box's median - z * 1.4826 * MAD. The
    same per cell here, so the red in the figure is what the table counts.
    """
    from ..segmentation.project import box_offsets
    from .inbox import SAMPLE_MM, sample_values_at

    vx, vy = geom.voxel_size
    offs = box_offsets(np.asarray(geom.row_dir), np.asarray(geom.col_dir),
                       np.asarray(geom.normal), (vx, vy, float(geom.slice_thickness)),
                       SAMPLE_MM)
    out = {}
    for ix, iy in geom.analyzed_indices():
        v = sample_values_at(swi, geom.cell_center(ix, iy), offs)
        v = v[np.isfinite(v)]
        if v.size >= 10:                  # dark_spots' own minimum
            med = np.median(v)
            out[(ix, iy)] = med - z * 1.4826 * np.median(np.abs(v - med))
    return out


def _cell_threshold_image(geom, thresholds, center, u, v, fov, n=240) -> np.ndarray:
    """Per pixel of a box-frame plane, the dark threshold of the analysed cell it
    falls in (within the slab); NaN outside the grid."""
    a = (np.arange(n) - n / 2 + 0.5) * (fov / n)
    A, Bm = np.meshgrid(a, a)
    pts = (np.asarray(center, float)[None, None, :] + A[..., None] * np.asarray(u, float)
           + Bm[..., None] * np.asarray(v, float))
    d = pts - np.asarray(geom.center, float)
    vx, vy = geom.voxel_size
    ci = geom.center_index
    ix = np.rint(d @ np.asarray(geom.row_dir, float) / vx).astype(int) + ci
    iy = np.rint(d @ np.asarray(geom.col_dir, float) / vy).astype(int) + ci
    in_slab = np.abs(d @ np.asarray(geom.normal, float)) <= float(geom.slice_thickness) / 2
    out = np.full(A.shape, np.nan)
    for (cx, cy), thr in thresholds.items():
        out[(ix == cx) & (iy == cy) & in_slab] = thr
    return out


def _render_box_megre(maps, t1, geom, title, fov, swi_threshold, grid: bool):
    """T1 / R2* / QSM / SWI minIP across the three box-frame planes, box in yellow,
    SWI dark spots in the box; with ``grid`` the analysed MRSI grid on top."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rows = [k for k in ("t1", "r2star", "qsm", "swi_minip")
            if (k == "t1" and t1 is not None) or k in maps]
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 2.3 * len(rows)),
                             layout="constrained", squeeze=False)
    center = np.asarray(geom.press_center, float)
    # The T1 row uses the same window as every other T1 figure in the study.
    t1_win = None
    if t1 is not None:
        from .figures import auto_window
        w = auto_window(t1.data)
        t1_win = (w.vmin, w.vmax)
    # MRSI: the dark threshold per sub-voxel, as the regional tables use it.
    cell_thr = cell_dark_thresholds(maps["swi"], geom) if grid and "swi" in maps else None
    for i, key in enumerate(rows):
        for j, (u, v, su, sv, ptitle) in enumerate(_box_planes(geom)):
            ax = axes[i, j]
            # The minIP projects along the slice axis, so it is only meaningful in
            # the slice-parallel plane; the two through-slice planes show plain SWI.
            k = "swi" if (key == "swi_minip" and j > 0 and "swi" in maps) else key
            vol = t1 if k == "t1" else maps[k]
            pl, im = _show(ax, vol, center, u, v, fov, k,
                           window=t1_win if k == "t1" else None)
            if grid:
                _grid_overlay(ax, geom, pl, j)
            ax.add_patch(Rectangle((-su / 2, -sv / 2), su, sv, fill=False, color="#ffd000", lw=1.4))
            if key == "swi_minip" and "swi" in maps and (cell_thr or swi_threshold is not None):
                sw = sample_plane(maps["swi"], center, u, v, fov, fov, 240, 240, order=1)
                img = np.asarray(sw.image, float)
                if cell_thr:
                    # exactly the table's rule: finite and below the cell threshold
                    thr = _cell_threshold_image(geom, cell_thr, center, u, v, fov)
                    dark = (np.isfinite(thr) & np.isfinite(img)
                            & (img < np.nan_to_num(thr, nan=-np.inf)))
                else:
                    a = (np.arange(240) - 120 + 0.5) * (fov / 240)
                    A, Bm = np.meshgrid(a, a)
                    inbox = (np.abs(A) <= su / 2) & (np.abs(Bm) <= sv / 2)
                    dark = inbox & (img < swi_threshold) & (img > 0)
                over = np.ma.masked_where(~dark, dark.astype(float))
                ax.imshow(over, cmap="autumn", alpha=0.8, origin="lower", extent=pl.extent,
                          interpolation="nearest")
            if i == 0:
                ax.set_title(ptitle, fontsize=8)
            if j == 2:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).set_label(STYLE[key][3], fontsize=7)
        axes[i, 0].set_ylabel(STYLE[key][3] if key != "swi_minip" else "SWI minIP | SWI", fontsize=8)
    fig.suptitle(title, fontsize=10)
    return fig


def render_svs_megre(maps: dict[str, Volume], t1: Volume | None, geom, title: str,
                     fov: float | None = None, swi_threshold: float | None = None):
    """One single voxel across T1 / R2* / QSM / SWI minIP, three box-frame planes."""
    fov = fov or 3.0 * float(max(geom.press_size))
    return _render_box_megre(maps, t1, geom, title, fov, swi_threshold, grid=False)


def render_mrsi_megre(maps: dict[str, Volume], t1: Volume | None, geom, title: str,
                      fov: float | None = None):
    """An MRSI scan in the single-voxel layout, with the analysed grid: T1 / R2* /
    QSM / SWI minIP across the PRESS box's three planes, box in yellow, grid in
    cyan. SWI dark spots use each sub-voxel's own threshold, as the regional
    ``swi_dark_fraction`` does. The default field of view is twice the box's
    larger in-plane side."""
    fov = fov or 2.0 * float(max(geom.press_size[0], geom.press_size[1]))
    return _render_box_megre(maps, t1, geom, title, fov, None, grid=True)
