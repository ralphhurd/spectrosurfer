"""Render Figure-2 panels A, B, D from a T1 volume, a phase map, and MRSI geometry.

Everything is assembled with matplotlib. Grayscale window/level is configurable
(robust auto default); the phase LUT range defaults to ±219 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dicom import Volume
from .grid import draw_polygons, macro_polygons, press_polygon, project_hull, subvoxel_polygons
from .lut import DEFAULT_RANGE_HZ, phase_cmap_norm
from .pfile import MRSIGeometry
from .reslice import Plane, axial_plane, sagittal_plane, sample_plane


# --- window / level -------------------------------------------------------

@dataclass
class Window:
    vmin: float
    vmax: float


def auto_window(data: np.ndarray, plo: float = 1.0, phi: float = 99.0) -> Window:
    """Robust display window from in-brain (nonzero) percentiles."""
    vals = data[np.isfinite(data)]
    vals = vals[vals > 0]
    if vals.size == 0:
        return Window(0.0, 1.0)
    lo, hi = np.percentile(vals, [plo, phi])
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


def _anat_label(vec, thr: float = 0.2) -> str:
    """Anatomical label for a RAS direction (e.g. 'A', 'A/S', 'L'), major axes first."""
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


# --- Panel A: prescription on sagittal + (axial | MRSI plane) --------------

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
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.02, label="Hz")
    return fig, {"sagittal": phpl["sagittal"], "second": phpl["second"],
                 "second_kind": ab_plane, "t1_window": win,
                 "phase_range": phase_range, "gray": grays}


# --- Panel D: color-coded grid over oblique T1 ----------------------------

def render_panel_D(t1: Volume, geom: MRSIGeometry, *, window=None, level=None,
                   clip=None, fov: float = 100.0, px: int = 400,
                   show_subvoxels: bool = True, show_macro: bool = True):
    import matplotlib.pyplot as plt

    win = resolve_window(t1.data, level, window, clip)
    pl = _oblique_plane(t1, geom, fov, px)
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
    ax.set_title("D  analyzed voxel grid", fontsize=9)
    return fig, {"oblique": pl, "window": win, "gray": [gray]}
