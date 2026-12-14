"""Render Figure-2 panels A, B, D, E from a T1 volume, a phase map, and MRSI geometry.

Everything is assembled with matplotlib. Grayscale window/level is configurable
(robust auto default); the phase LUT range defaults to ±219 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dicom import Volume
from pathlib import Path

from .grid import draw_polygons, macro_polygons, press_polygon, project_hull, subvoxel_polygons
from .lut import DEFAULT_RANGE_HZ, phase_cmap_norm
from .pfile import MRSIGeometry
from .reslice import Plane, axial_plane, sagittal_plane, sample_plane


# --- window / level -------------------------------------------------------

@dataclass
class Window:
    vmin: float
    vmax: float


#: Top of the default T1 window as a multiple of the estimated white-matter level.
#: The estimate (below) errs LOW by 0-19 % against the FastSurfer WM median (six
#: studies), so the WM median lands at ~65-80 % grey; scalp fat saturates.
WM_HEADROOM = 1.55


def _otsu(vals: np.ndarray, bins: int = 512) -> float:
    h, e = np.histogram(vals, bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    s0 = np.cumsum(h * c)
    m0 = s0 / np.maximum(w0, 1)
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def white_matter_level(data: np.ndarray) -> float | None:
    """Estimated white-matter intensity of a T1: the median above an Otsu
    threshold (head vs background), computed below the 99.5th percentile.

    ⚠️ The window used to be the 1st–99th percentile of every nonzero voxel. A GE
    T1 is ~98 % nonzero (background noise included), so the 99th percentile
    landed on scalp fat: 5315 on testcsi30 against a WM median of 1880, and the
    brain rendered at a third of the grey scale. Against the FastSurfer WM median
    this estimate was 1863 vs 1880 (testcsi30), 1867 vs 2015 (45), 1949 vs 2005
    (25), 684 vs 793 (52), 1545 vs 1882 (41), 1813 vs 2238 (36) — label-free, so
    it serves studies not yet segmented. (A second Otsu split inside the head
    separates scalp fat, not WM: worse.)
    """
    vals = data[np.isfinite(data)]
    vals = vals[vals > 0]
    if vals.size == 0:
        return None
    vals = vals[vals <= np.percentile(vals, 99.5)]
    fg = vals[vals > _otsu(vals)]
    return float(np.median(fg)) if fg.size else None


def auto_window(data: np.ndarray, plo: float | None = None,
                phi: float | None = None) -> Window:
    """The default T1 window: black at 0, white at WM_HEADROOM × the white-matter
    level. With ``plo``/``phi``, the nonzero percentiles instead."""
    if plo is None and phi is None:
        wm = white_matter_level(data)
        if wm:
            return Window(0.0, WM_HEADROOM * wm)
        plo, phi = 1.0, 99.0
    vals = data[np.isfinite(data)]
    vals = vals[vals > 0]
    if vals.size == 0:
        return Window(0.0, 1.0)
    lo, hi = np.percentile(vals, [plo or 0.0, 100.0 if phi is None else phi])
    if hi <= lo:
        hi = lo + 1.0
    return Window(float(lo), float(hi))


def resolve_window(
    data: np.ndarray,
    level: float | None = None,
    window: float | None = None,
    clip: tuple[float, float] | None = None,
) -> Window:
    """Turn user options into a Window. Precedence: level/window > clip percentiles > auto."""
    if level is not None and window is not None:
        return Window(level - window / 2, level + window / 2)
    if clip is not None:
        vals = data[np.isfinite(data)]
        vals = vals[vals > 0]
        lo, hi = np.percentile(vals, list(clip))
        return Window(float(lo), float(hi))
    return auto_window(data)


# --- shared helpers -------------------------------------------------------

def _show_gray(ax, plane: Plane, win: Window):
    im = ax.imshow(plane.image, cmap="gray", extent=plane.extent, origin="lower",
                   vmin=win.vmin, vmax=win.vmax)
    ax.set_aspect("equal")
    ax.axis("off")
    return im


def _anat_label(vec, thr: float = 0.1) -> str:
    """Anatomical label for a RAS direction (e.g. 'A', 'A/S', 'L'), major axes first.

    A minor axis is named once its component reaches ``thr``: 0.1 is a tilt of about
    5.7 degrees. It was 0.2 (11.5 degrees), which labelled testcsi56's 9.8 degree
    AC-PC-oblique plane plain "A" while testcsi53's 13.5 degree plane read "A/S".
    """
    axes = [("R", "L", vec[0]), ("A", "P", vec[1]), ("S", "I", vec[2])]
    parts = [pos if c > 0 else neg
             for pos, neg, c in sorted(axes, key=lambda t: -abs(t[2])) if abs(c) >= thr]
    return "/".join(parts) if parts else "?"


def _orientation_markers(ax, plane: Plane) -> None:
    """Radiological RAS edge labels derived from a plane's own axes.

    Images are drawn with ``origin='lower'``, so screen-up is ``+v_dir`` and
    screen-right is ``+u_dir``. Labels therefore adapt to whichever plane is
    shown: axial → A/P, sagittal → S/I and A/P, ACPC-oblique → A/S over P/I.
    """
    common = dict(transform=ax.transAxes, color="white", fontsize=9, fontweight="bold",
                  bbox=dict(facecolor="black", alpha=0.4, pad=1, edgecolor="none"))
    ax.text(0.5, 0.985, _anat_label(plane.v_dir), ha="center", va="top", **common)
    ax.text(0.5, 0.015, _anat_label(-plane.v_dir), ha="center", va="bottom", **common)
    ax.text(0.015, 0.5, _anat_label(-plane.u_dir), ha="left", va="center", **common)
    ax.text(0.985, 0.5, _anat_label(plane.u_dir), ha="right", va="center", **common)


def _oblique_plane(t1: Volume, geom: MRSIGeometry, fov: float, px: int) -> Plane:
    # Radiological RAS layout: horizontal = row_dir (screen-left = R, right = L);
    # vertical = -col_dir so anterior/superior is at the top of the display.
    return sample_plane(t1, geom.center, geom.row_dir, -geom.col_dir, fov, fov, px, px)


def _box_fitted_plane(t1: Volume, geom: MRSIGeometry, fov: float, px: int,
                      margin: float = 8.0) -> tuple[float, Plane]:
    """Reformatted MRSI plane whose FOV is grown so the whole PRESS box fits.

    Panels D and E draw the box and grid over this plane at a fixed default FOV
    (D 100 mm, E 90 mm). That crops any prescription whose in-plane box is larger
    -- an oblique CSI with a ~104 mm box ran off the top and bottom, so the grid
    sat over unsampled margin and the segmentation looked like it "did not cover
    the grid". The box extent projected onto the plane is FOV-independent, so we
    sample once, and only re-sample at a larger FOV when the box (plus ``margin``
    on every side) would not fit. Small-box studies keep the tighter default.
    """
    plane = _oblique_plane(t1, geom, fov, px)
    pp = press_polygon(geom, plane)  # (4,2) in-plane mm about the centre
    need = 2.0 * float(max(np.abs(pp[:, 0]).max(), np.abs(pp[:, 1]).max())) + 2.0 * margin
    if need > fov:
        fov = need
        plane = _oblique_plane(t1, geom, fov, px)
    return fov, plane


# --- Panel A: prescription on sagittal + (axial | MRSI plane) --------------

def _pair_views(fig, axes) -> None:
    """Keep a two-view panel's images side by side, whatever the figure width.

    Each image is square (equal aspect), so constrained layout centred it in its
    own half and every extra inch of width became a gap between the two views --
    wide in the GUI, and in an export made after viewing (the export saves the
    figure the canvas has resized). Anchor them toward the middle instead.
    """
    axes[0].set_anchor("E")
    axes[1].set_anchor("W")
    fig.get_layout_engine().set(wspace=0.0, w_pad=0.02)


def second_plane(vol: Volume, geom: MRSIGeometry, kind: str, fov: float, px: int) -> Plane:
    """The second view of panels A and B: the native axial, or the MRSI (prescribed) plane."""
    if kind == "oblique":
        return _oblique_plane(vol, geom, fov, px)
    return axial_plane(vol, geom.center, fov, px)


def _second_title(kind: str) -> str:
    # "MRSI plane" rather than "oblique" — the prescribed plane is not tilted for
    # orthogonal (e.g. legacy axial) acquisitions.
    return "MRSI plane" if kind == "oblique" else "axial"


def render_panel_A(t1: Volume, geom: MRSIGeometry, *, window=None, level=None,
                   clip=None, fov: float = 200.0, px: int = 400,
                   ab_plane: str = "axial"):
    import matplotlib.pyplot as plt

    win = resolve_window(t1.data, level, window, clip)
    sag = sagittal_plane(t1, geom.center, fov, px)
    second = second_plane(t1, geom, ab_plane, fov, px)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained")
    grays = []
    for ax, pl in zip(axes, (sag, second)):
        grays.append(_show_gray(ax, pl, win))
        hull = project_hull(pl, geom.press_corners_3d())
        ax.plot(hull[:, 0], hull[:, 1], color="yellow", lw=1.8)
        _orientation_markers(ax, pl)
    axes[0].set_title("sagittal", fontsize=10)
    axes[1].set_title(_second_title(ab_plane), fontsize=10)
    _pair_views(fig, axes)
    return fig, {"sagittal": sag, "second": second, "second_kind": ab_plane,
                 "window": win, "gray": grays}


# --- Panel B: HOS phase maps in 16-color LUT on orthogonal sag + axial -----

def render_panel_B(t1: Volume, phase: Volume, geom: MRSIGeometry, *,
                   magnitude: Volume | None = None, mask_frac: float = 0.08,
                   phase_range: float = DEFAULT_RANGE_HZ, t1_window=None, t1_level=None,
                   t1_clip=None, fov: float = 200.0, px: int = 400, zero_eps: float = 1e-3,
                   ab_plane: str = "axial"):
    import matplotlib.pyplot as plt

    win = resolve_window(t1.data, t1_level, t1_window, t1_clip)
    cmap, norm = phase_cmap_norm(-phase_range, phase_range)
    mag_thr = None
    if magnitude is not None:
        pos = magnitude.data[magnitude.data > 0]
        if pos.size:
            mag_thr = mask_frac * float(np.percentile(pos, 95))

    def plane_for(vol):
        return {"sagittal": sagittal_plane(vol, geom.center, fov, px),
                "second": second_plane(vol, geom, ab_plane, fov, px)}

    t1pl, phpl = plane_for(t1), plane_for(phase)
    magpl = plane_for(magnitude) if magnitude is not None else None

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.6), layout="constrained")
    im = None
    grays = []
    for ax, key in zip(axes, ("sagittal", "second")):
        grays.append(_show_gray(ax, t1pl[key], win))
        php = phpl[key]
        bad = np.abs(php.image) < zero_eps
        if mag_thr is not None:
            bad = bad | (magpl[key].image < mag_thr)  # outside brain -> transparent
        im = ax.imshow(np.ma.masked_where(bad, php.image), cmap=cmap, norm=norm,
                       extent=php.extent, origin="lower", alpha=0.85)
        box = project_hull(t1pl[key], geom.press_corners_3d())
        ax.plot(box[:, 0], box[:, 1], color="white", lw=1.2)
        _orientation_markers(ax, t1pl[key])
    axes[0].set_title("B  HOS phase map (Hz) — sagittal", fontsize=9)
    axes[1].set_title(_second_title(ab_plane), fontsize=9)
    # The colour bar rides on the right-hand image (an inset just outside it), so
    # it stays beside the pair instead of drifting to the figure edge.
    cax = axes[1].inset_axes([1.03, 0.0, 0.045, 1.0])
    fig.colorbar(im, cax=cax, label="Hz")
    _pair_views(fig, axes)
    return fig, {"sagittal": phpl["sagittal"], "second": phpl["second"],
                 "second_kind": ab_plane, "t1_window": win,
                 "phase_range": phase_range, "gray": grays}


# --- Panel D: color-coded grid over oblique T1 ----------------------------

#: FreeSurfer's own colour table, so a structure looks as it does in ``freeview``
#: and can be checked against the standard atlas by eye. Shipped with FastSurfer;
#: any copy of ``FreeSurferColorLUT.txt`` will do.
LUT_RELPATH = Path("FastSurferCNN") / "config" / "FreeSurferColorLUT.txt"


def lut_path(home=None) -> Path:
    """Locate ``FreeSurferColorLUT.txt`` inside a FastSurfer checkout.

    ⚠️ Resolved through :func:`~mrsi_pipeline.segmentation.fastsurfer.default_home`
    rather than hardcoded. It *was* hardcoded to ``~/Desktop/FastSurfer``, which
    is a macOS-shaped path: on a headless server the segmentation ran fine and
    then panel E alone failed with a FileNotFoundError naming a Desktop that host
    does not have.
    """
    from ..segmentation.fastsurfer import default_home

    return (Path(home).expanduser() if home else default_home()) / LUT_RELPATH


def read_freesurfer_lut(path=None, home=None) -> dict[int, tuple[float, float, float]]:
    """``label id -> (r, g, b)`` in 0-1 from a FreeSurferColorLUT.txt."""
    path = Path(path) if path else lut_path(home)
    if not path.is_file():
        raise FileNotFoundError(
            f"FreeSurfer colour table not found at {path}. Panel E uses "
            f"FreeSurfer's own colours so a structure can be checked by eye "
            f"against the standard atlas, so there is no sensible substitute. "
            f"Set $FASTSURFER_HOME (or pass --fastsurfer) to the checkout."
        )
    out: dict[int, tuple[float, float, float]] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].isdigit():
            out[int(parts[0])] = tuple(int(parts[i]) / 255.0 for i in (2, 3, 4))
    # The hand-drawn tumor classes (segmentation.tumor) are not FreeSurfer labels.
    from ..segmentation.tumor import TUMOR_COLORS
    out.update(TUMOR_COLORS)
    return out


def render_panel_E(t1: Volume, labels: Volume, geom: MRSIGeometry, *,
                   fov: float = 90.0, px: int = 500, alpha: float = 0.45,
                   lut=None, show_subvoxels: bool = True, home=None,
                   title: str | None = None, clip=None):
    """**Panel E — the segmentation, zoomed, on the MRSI plane.**

    ``clip``: grayscale percentiles for a non-T1 reference (``imaging.reference``);
    None keeps the T1 auto window.

    Titled for any scan: on a cortical grid the labels are cortical parcels, so the
    old "subcortical segmentation" title was wrong there.

    The check this exists for is not "is the segmentation good" but **does it
    match the anatomy where the spectra are sampled**. So it is drawn on the
    *prescribed MRSI plane* rather than an axial — on an oblique prescription
    those are different pictures — with the PRESS box and the analysed sub-voxel
    grid over it. A tissue fraction is only meaningful if the structure it counts
    is where this figure says it is.

    Labels are sampled **nearest-neighbour**: interpolating a label map invents
    ids that are in no atlas.
    """
    import matplotlib.pyplot as plt

    lut = lut or read_freesurfer_lut(home=home)
    # ⚠️ Same axes as panel D, via the shared helper: the vertical is **-col_dir**,
    # which is what puts anterior/superior at the top. Sampling +col_dir here
    # rendered panel E flipped relative to every other panel in Figure 2 — P/I
    # above A/S — and the two must be comparable at a glance.
    fov, plane = _box_fitted_plane(t1, geom, fov, px)
    seg = sample_plane(labels, geom.center, plane.u_dir, plane.v_dir,
                       fov, fov, px, px, order=0)

    ids = seg.image.astype(int)
    rgb = np.zeros(ids.shape + (3,))
    for lab in np.unique(ids):
        if lab > 0:
            rgb[ids == lab] = lut.get(lab, (1.0, 0.0, 1.0))
    a = np.where(ids > 0, alpha, 0.0)[..., None]

    win = resolve_window(t1.data, clip=clip)
    grey = np.clip((plane.image - win.vmin) / (win.vmax - win.vmin), 0, 1)[..., None]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
    ax.imshow(grey * (1 - a) + rgb * a, origin="lower", extent=plane.extent)
    if show_subvoxels:
        draw_polygons(ax, subvoxel_polygons(geom, plane), lw=0.4, alpha=0.55)
    press = press_polygon(geom, plane)
    press = np.vstack([press, press[:1]])
    ax.plot(press[:, 0], press[:, 1], color="yellow", lw=2.0)
    _orientation_markers(ax, plane)
    # Titled by the caller when it is not Figure 2's panel E: the same render
    # serves a single-voxel PRESS box, and labelling that "E" would be wrong.
    ax.set_title(title or "E  segmentation, MRSI plane", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    return fig, {"plane": plane, "seg": seg}


def render_spectra_on_seg(t1: Volume, labels: Volume, geom: MRSIGeometry,
                          positions, ppm, spectra, *, color: str = "yellow",
                          fov: float = 90.0, px: int = 500, alpha: float = 0.45,
                          lut=None, home=None, title: str | None = None, clip=None):
    """**Panel C over panel E** — each sub-voxel's spectrum drawn in its grid cell
    over the segmentation, on the MRSI plane.

    ``positions[i]`` is the ``(col, row)`` of ``spectra[i]`` (the fids' raster
    order, which equals :meth:`MRSIGeometry.analyzed_indices`), ``ppm`` the shared
    axis. Traces share one arbitrary scale and are drawn in ``color`` (default
    yellow) with **no backing** — legible over both the light T1 and the coloured
    labels. Same plane/box/grid as panel E so the two are comparable at a glance.
    """
    import matplotlib.pyplot as plt

    lut = lut or read_freesurfer_lut(home=home)
    fov, plane = _box_fitted_plane(t1, geom, fov, px)
    seg = sample_plane(labels, geom.center, plane.u_dir, plane.v_dir,
                       fov, fov, px, px, order=0)
    ids = seg.image.astype(int)
    rgb = np.zeros(ids.shape + (3,))
    for lab in np.unique(ids):
        if lab > 0:
            rgb[ids == lab] = lut.get(lab, (1.0, 0.0, 1.0))
    a = np.where(ids > 0, alpha, 0.0)[..., None]
    win = resolve_window(t1.data, clip=clip)
    grey = np.clip((plane.image - win.vmin) / (win.vmax - win.vmin), 0, 1)[..., None]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
    ax.imshow(grey * (1 - a) + rgb * a, origin="lower", extent=plane.extent)
    press = press_polygon(geom, plane)
    press = np.vstack([press, press[:1]])
    ax.plot(press[:, 0], press[:, 1], color="yellow", lw=1.4)
    draw_polygons(ax, subvoxel_polygons(geom, plane), lw=0.3, alpha=0.4)

    spectra = np.asarray(spectra)
    finite = spectra[np.isfinite(spectra).all(axis=1)]
    gmin, gmax = (float(finite.min()), float(finite.max())) if len(finite) else (-1.0, 1.0)
    span = (gmax - gmin) or 1.0
    hi_ppm, lo_ppm = float(np.max(ppm)), float(np.min(ppm))
    ppm_span = (hi_ppm - lo_ppm) or 1.0
    for i, (col, row) in enumerate(positions):
        spec = spectra[i]
        if not np.isfinite(spec).all():
            continue  # a noise-less voxel — left blank, as panel C does
        uv = plane.world_to_pixel(geom.cell_corners(int(col), int(row)))
        u0, u1 = float(uv[:, 0].min()), float(uv[:, 0].max())
        v0, v1 = float(uv[:, 1].min()), float(uv[:, 1].max())
        mx, my = 0.06 * (u1 - u0), 0.12 * (v1 - v0)
        # ppm high at the cell's left, low at its right (spectra read 4→0 ppm).
        x = u0 + mx + (hi_ppm - ppm) / ppm_span * ((u1 - u0) - 2 * mx)
        y = v0 + my + (spec - gmin) / span * ((v1 - v0) - 2 * my)
        ax.plot(x, y, color=color, linewidth=0.35)

    _orientation_markers(ax, plane)
    ax.set_title(title or "C+E  spectra over the segmentation, MRSI plane",
                 fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    return fig, {"plane": plane}


def render_panel_D(t1: Volume, geom: MRSIGeometry, *, window=None, level=None,
                   clip=None, fov: float = 100.0, px: int = 400,
                   show_subvoxels: bool = True, show_macro: bool = False,
                   title: str | None = None):
    import matplotlib.pyplot as plt

    win = resolve_window(t1.data, level, window, clip)
    fov, pl = _box_fitted_plane(t1, geom, fov, px)
    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout="constrained")
    gray = _show_gray(ax, pl, win)
    if show_subvoxels:  # native full analyzed grid (e.g. 9x9 or 9x11)
        draw_polygons(ax, subvoxel_polygons(geom, pl), lw=0.4, alpha=0.6)
    if show_macro:  # central 3x3 color-coded macro (9 elements)
        macros = macro_polygons(geom, pl, 9, 3)
        draw_polygons(ax, macros, lw=1.8)
        for m in macros:  # relative-position label (UL, UC, ...)
            cu, cv = m.uv[:, 0].mean(), m.uv[:, 1].mean()
            ax.text(cu, cv, m.label, color=m.color, fontsize=8, fontweight="bold",
                    ha="center", va="center")
    _orientation_markers(ax, pl)
    press = press_polygon(geom, pl)
    press = np.vstack([press, press[:1]])
    ax.plot(press[:, 0], press[:, 1], color="yellow", lw=2.0)
    ax.set_title(title or "D  analyzed voxel grid", fontsize=9)
    return fig, {"oblique": pl, "window": win, "gray": [gray]}
