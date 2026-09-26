"""The operator's picture for ``mrsi-prescribe``: where to put the ACC slab.

Two panels, drawn on the subject's own T1:

* **Midline sagittal** (the view the slab is placed on): the ACC outlined, its
  long axis dotted, and the prescribed 10 mm slab over the PRESS box's A-P
  extent. Axes are in scanner millimetres with A/P and S/I letters, so the
  operator can hover the console cursor on a printed point and check it reads
  the same. Anterior is on the LEFT by default, as the console shows a
  sagittal; ``anterior="right"`` flips it.
* **In the slab plane**: the 15 x 11 analysed grid with each cell shaded by its
  acc fraction, to place the box in R-L and A-P.

The caption carries the numbers (tilt, centre, the two ends of the centre line,
expected acc/wm75 N_eff against a flat slab at the same centre) and any warning.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .reslice import sample_plane

SLAB = "#eb6834"   # categorical slot 2 (orange): the prescription
ACC = "#1baf7a"    # categorical slot 3 (aqua): the target
FOV_SAG = (170.0, 130.0)
PX_MM = 0.5


def _t1_window(img: np.ndarray) -> tuple[float, float]:
    v = img[img > 0]
    return (0.0, float(np.percentile(v, 99.5))) if v.size else (0.0, 1.0)


def _fmt(axis_letters):
    lo, hi = axis_letters
    return lambda v, _pos: f"{hi if v >= 0 else lo}{abs(v):.0f}"


def render_prescription(t1, labels, rx, out_png: str | Path, *, anterior: str = "left",
                        title: str | None = None) -> Path:
    """Draw the prescription figure to ``out_png`` and return its path.

    ``t1`` and ``labels`` are :class:`~.dicom.Volume` objects in the same scanner
    frame (FastSurfer's ``orig.mgz`` and its label volume); ``rx`` is a
    :class:`~..segmentation.prescribe.Prescription`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from matplotlib.ticker import FuncFormatter

    from ..segmentation.project import default_label_sets

    acc_ids = list(default_label_sets()["acc"])
    g = rx.geometry
    c_acc = rx.acc_centroid
    fig = plt.figure(figsize=(11, 6.8), dpi=150)
    ax1 = fig.add_axes([0.06, 0.27, 0.55, 0.62])
    ax2 = fig.add_axes([0.66, 0.27, 0.31, 0.62])

    # --- midline sagittal -------------------------------------------------
    u_sign = -1.0 if anterior == "left" else 1.0
    centre = np.array([c_acc[0], c_acc[1] - 10.0, c_acc[2]])
    pu, pv = int(FOV_SAG[0] / PX_MM), int(FOV_SAG[1] / PX_MM)
    kw = dict(center=centre, u_dir=[0, u_sign, 0], v_dir=[0, 0, 1],
              fov_u=FOV_SAG[0], fov_v=FOV_SAG[1], px_u=pu, px_v=pv)
    sag = sample_plane(t1, order=1, **kw).image
    lab = sample_plane(labels, order=0, **kw).image
    a0, a1 = centre[1] - u_sign * FOV_SAG[0] / 2, centre[1] + u_sign * FOV_SAG[0] / 2
    s0, s1 = centre[2] - FOV_SAG[1] / 2, centre[2] + FOV_SAG[1] / 2
    extent = [a0, a1, s0, s1]
    vmin, vmax = _t1_window(sag)
    ax1.imshow(sag, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", extent=extent,
               interpolation="bilinear")
    acc_mask = np.isin(np.rint(lab).astype(int), acc_ids).astype(float)
    A = np.linspace(a0, a1, pu); S = np.linspace(s0, s1, pv)
    ax1.contourf(A, S, acc_mask, levels=[0.5, 1.5], colors=[ACC], alpha=0.35)
    ax1.contour(A, S, acc_mask, levels=[0.5], colors=[ACC], linewidths=1.2)
    axis = np.radians(rx.acc_axis_deg)
    aa = np.array([c_acc[1] - 40, c_acc[1] + 40])
    ax1.plot(aa, c_acc[2] + np.tan(axis) * (aa - c_acc[1]), color=ACC, lw=1, ls=":",
             label=f"ACC long axis ({rx.acc_axis_deg:+.0f}°)")

    half_ap = g.analyzed_shape()[1] * g.voxel_size[1] / 2
    u = (rx.line_ends[1] - rx.line_ends[0]) / np.linalg.norm(rx.line_ends[1] - rx.line_ends[0])
    n, t = g.normal, g.slice_thickness / 2
    corners = [g.center + a * half_ap * u + b * t * n for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ax1.add_patch(Polygon([[p[1], p[2]] for p in corners], closed=True, fill=False,
                          edgecolor=SLAB, lw=2.2, label="prescribed 10 mm slab"))
    ends = rx.line_ends
    ax1.plot(ends[:, 1], ends[:, 2], color=SLAB, lw=0.8, ls="--")
    for k, (p, tag) in enumerate(zip(ends, ("1", "2"))):
        ax1.plot(p[1], p[2], "o", ms=5, mfc="white", mec=SLAB, mew=1.5)
        ax1.annotate(tag, (p[1], p[2]), textcoords="offset points", xytext=(6, 6 if k else -12),
                     color="white", fontsize=9, fontweight="bold")
    ax1.plot(c_acc[1], c_acc[2], "+", color="white", ms=9, mew=1.5, label="ACC centroid")
    ax1.set_xlim(a0, a1); ax1.set_ylim(s0, s1)
    ax1.xaxis.set_major_formatter(FuncFormatter(_fmt(("P", "A"))))
    ax1.yaxis.set_major_formatter(FuncFormatter(_fmt(("I", "S"))))
    ax1.set_xlabel("scanner A/P (mm)"); ax1.set_ylabel("scanner S/I (mm)")
    side = "L" if c_acc[0] < 0 else "R"
    ax1.set_title(f"Midline sagittal ({side}{abs(c_acc[0]):.0f} mm): place the slab on the orange box",
                  fontsize=10)
    ax1.legend(loc="lower right" if anterior == "left" else "lower left", fontsize=7.5,
               framealpha=0.85)

    # --- in the slab plane ------------------------------------------------
    fov = (g.press_size[0] + 30, g.press_size[1] + 30)
    kw2 = dict(center=g.center, u_dir=[-1, 0, 0], v_dir=u, fov_u=fov[0], fov_v=fov[1],
               px_u=int(fov[0] / PX_MM), px_v=int(fov[1] / PX_MM))
    inplane = sample_plane(t1, order=1, **kw2)
    vmin, vmax = _t1_window(inplane.image)
    ax2.imshow(inplane.image, cmap="gray", vmin=vmin, vmax=vmax, origin="lower",
               extent=inplane.extent, interpolation="bilinear")
    from ..segmentation.project import fractions, sample_labels
    acc_f = fractions(sample_labels(labels, g), acc_ids)
    for f, (ix, iy) in zip(acc_f, g.analyzed_indices()):
        poly = inplane.world_to_pixel(g.cell_corners(ix, iy))
        ax2.add_patch(Polygon(poly, closed=True, edgecolor=(1, 1, 1, 0.25), lw=0.4,
                              facecolor=ACC if f > 0.1 else "none", alpha=min(1.0, 0.25 + f)
                              if f > 0.1 else 1.0))
    press = inplane.world_to_pixel(g.press_corners())
    ax2.add_patch(Polygon(press, closed=True, fill=False, edgecolor=SLAB, lw=2))
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.text(0.02, 0.5, "R", transform=ax2.transAxes, color="white", fontsize=10, va="center")
    ax2.text(0.96, 0.5, "L", transform=ax2.transAxes, color="white", fontsize=10, va="center")
    ax2.text(0.5, 0.96, "A", transform=ax2.transAxes, color="white", fontsize=10, ha="center", va="top")
    ax2.set_title(f"In the slab plane: {g.analyzed_shape()[0]}×{g.analyzed_shape()[1]} grid, "
                  f"cells shaded by acc", fontsize=10)

    # --- caption ----------------------------------------------------------
    from ..segmentation.prescribe import console_coords
    q, qf = rx.qc, rx.qc_flat
    lines = [
        f"Tilt {rx.tilt_deg:+.1f}° from axial, about R-L (anterior end "
        f"{'down' if rx.tilt_deg < 0 else 'up'}).   Slab centre {console_coords(rx.center)}",
        f"Centre line: 1 = {console_coords(ends[0])}   2 = {console_coords(ends[1])}   "
        f"ACC centroid (+) = {console_coords(c_acc)}",
        f"PRESS {g.press_size[0]:.0f}×{g.press_size[1]:.0f}×{g.press_size[2]:.0f} mm, FOV {g.fov[0]:.0f} mm.   "
        f"Expected acc N_eff {q.acc_eff:.1f} (flat slab, same centre: {qf.acc_eff:.1f}); "
        f"wm75 {q.wm75_eff:.0f} ({qf.wm75_eff:.0f}); outside brain {100 * q.nonbrain:.0f}%",
        "Height matters most: keep the slab within ±2 mm of the orange box; tilt ±5° is fine.",
    ]
    lines += [f"WARNING: {w}" for w in rx.warnings]
    fig.text(0.05, 0.02, "\n".join(lines), fontsize=8.5, va="bottom", family="monospace",
             color="black")
    if title:
        fig.text(0.06, 0.975, title, fontsize=12, fontweight="bold", va="top")
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
