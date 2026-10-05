"""Figures for the multi-echo GRE maps: boxes and grids on T1, R2*, QSM and SWI.

* :func:`render_svs_megre`: one single voxel, cpb-mrs style. Rows T1 / R2* / QSM /
  SWI minIP, columns the three box-frame planes through the box centre, the box in
  yellow, SWI dark spots (cpb-mrs threshold) marked inside the box.
* :func:`render_mrsi_megre`: an MRSI scan's analysed grid and PRESS box on R2*,
  QSM and (when present) SWI minIP in the MRSI plane (panel D's geometry with a
  map underneath).
* :func:`render_mrsi_swi`: the same grid on SWI minIP alone, for the browser.
"""

from __future__ import annotations

import numpy as np

from .dicom import Volume
from .grid import draw_polygons, press_polygon, subvoxel_polygons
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


def render_svs_megre(maps: dict[str, Volume], t1: Volume | None, geom, title: str,
                     fov: float | None = None, swi_threshold: float | None = None):
    """One single voxel across T1 / R2* / QSM / SWI minIP, three box-frame planes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rows = [k for k in ("t1", "r2star", "qsm", "swi_minip")
            if (k == "t1" and t1 is not None) or k in maps]
    fov = fov or 3.0 * float(max(geom.press_size))
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 2.3 * len(rows)),
                             layout="constrained", squeeze=False)
    center = np.asarray(geom.press_center, float)
    # The T1 row uses the same window as every other T1 figure in the study.
    t1_win = None
    if t1 is not None:
        from .figures import auto_window
        w = auto_window(t1.data)
        t1_win = (w.vmin, w.vmax)
    for i, key in enumerate(rows):
        for j, (u, v, su, sv, ptitle) in enumerate(_box_planes(geom)):
            ax = axes[i, j]
            # The minIP projects along the slice axis, so it is only meaningful in
            # the slice-parallel plane; the two through-slice planes show plain SWI.
            k = "swi" if (key == "swi_minip" and j > 0 and "swi" in maps) else key
            vol = t1 if k == "t1" else maps[k]
            pl, im = _show(ax, vol, center, u, v, fov, k,
                           window=t1_win if k == "t1" else None)
            ax.add_patch(Rectangle((-su / 2, -sv / 2), su, sv, fill=False, color="#ffd000", lw=1.4))
            if key == "swi_minip" and swi_threshold is not None and "swi" in maps:
                sw = sample_plane(maps["swi"], center, u, v, fov, fov, 240, 240, order=1)
                a = (np.arange(240) - 120 + 0.5) * (fov / 240)
                A, Bm = np.meshgrid(a, a)
                inbox = (np.abs(A) <= su / 2) & (np.abs(Bm) <= sv / 2)
                dark = inbox & (np.asarray(sw.image) < swi_threshold) & (np.asarray(sw.image) > 0)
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


def _mrsi_swi_key(maps) -> str | None:
    """SWI minIP if present, else plain SWI, else ``None``.

    The minIP projects along the GRE's slice axis, so it is exact only in a plane
    parallel to the GRE slices; the MRSI plane is axial or near it (ACPC tilts of
    ~13°), so the minIP is used there and labelled as such.
    """
    return next((k for k in ("swi_minip", "swi") if k in maps), None)


def _mrsi_panel(fig, ax, maps, key, geom, fov, px) -> None:
    """One map in the MRSI plane with the analysed grid and the PRESS box."""
    u, v = np.asarray(geom.row_dir, float), -np.asarray(geom.col_dir, float)
    pl = sample_plane(maps[key], geom.center, u, v, fov, fov, px, px)
    pp = press_polygon(geom, pl)
    need = 2.0 * float(np.abs(pp).max()) + 16.0
    if need > fov:
        pl = sample_plane(maps[key], geom.center, u, v, need, need, px, px)
    img = np.asarray(pl.image, float)
    cmap, lo, hi, label = STYLE[key]
    if lo is None:                       # SWI: window on the brain's own range
        finite = img[np.isfinite(img) & (img != 0)]
        lo, hi = (np.percentile(finite, [1, 99]) if finite.size else (0, 1))
    im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, origin="lower",
                   extent=pl.extent, interpolation="nearest")
    draw_polygons(ax, subvoxel_polygons(geom, pl), lw=0.4, alpha=0.7)
    press = press_polygon(geom, pl)
    press = np.vstack([press, press[:1]])
    ax.plot(press[:, 0], press[:, 1], color="#ffd000", lw=1.8)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(label, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)


def render_mrsi_megre(maps: dict[str, Volume], geom, title: str, fov: float = 100.0,
                      px: int = 400):
    """The analysed grid and PRESS box on R2*, QSM and SWI minIP in the MRSI plane."""
    import matplotlib.pyplot as plt

    keys = [k for k in ("r2star", "qsm") if k in maps]
    swi = _mrsi_swi_key(maps)
    if swi:
        keys.append(swi)
    fig, axes = plt.subplots(1, len(keys), figsize=(5.4 * len(keys), 5.2),
                             layout="constrained", squeeze=False)
    for ax, key in zip(axes[0], keys):
        _mrsi_panel(fig, ax, maps, key, geom, fov, px)
    fig.suptitle(title, fontsize=10)
    return fig


def render_mrsi_swi(maps: dict[str, Volume], geom, title: str, fov: float = 100.0,
                    px: int = 400):
    """The analysed grid and PRESS box on SWI minIP alone; ``None`` without SWI."""
    import matplotlib.pyplot as plt

    key = _mrsi_swi_key(maps)
    if key is None:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 5.2), layout="constrained")
    _mrsi_panel(fig, ax, maps, key, geom, fov, px)
    fig.suptitle(title, fontsize=10)
    return fig
