"""Single-voxel PRESS boxes drawn on an MRSI scan's panel E (RH, 2026-10-24).

Panel E is the segmentation on the prescribed MRSI plane, with the MRSI PRESS box
(yellow) and the analysed sub-voxel grid. Over it, each SVS box:

* **solid** -- where the box cuts the MRSI plane (the plane through the MRSI
  centre; its cross-section, from the 12 box edges);
* **dashed** -- the box's whole footprint projected onto the plane;

with its centre's distance from the plane in the legend, against the MRSI slab's
half-thickness, so a box that sits partly outside the slab is visible as such.

    uv run --extra imaging python scripts/regional_tables/svs_on_panel_e.py \\
        --study testcsi52 --series 4 --scan-id testcsi52_4 --svs 6 7

Writes ``<out>/<exam>_figures/<scan>_panelE_svs<a>_<b>.png`` (default out: GUI_output).

``--sagittal`` also writes ``<scan>_sagittal_svs<a>_<b>.png``: T1 + segmentation on a
sagittal plane through each SVS box centre (anterior right, superior up), with the
MRSI slab and every box cut by that plane -- the through-plane view panel E cannot
give. ``--also-mrsi N`` adds another MRSI series' slab (dashed yellow) and
``--compare-svs`` more boxes (dashed), e.g. the original-plane voxels beside the
re-prescribed ones.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from mrsi_pipeline.imaging.dicom import load_dicom_series  # noqa: E402
from mrsi_pipeline.imaging.discover import detect_exam, discover_exam_inputs  # noqa: E402
from mrsi_pipeline.imaging.figures import render_panel_E  # noqa: E402
from mrsi_pipeline.imaging.grid import project_hull  # noqa: E402
from mrsi_pipeline.imaging.pfile import read_mrsi_geometry  # noqa: E402
from mrsi_pipeline.imaging.render import figures_dir  # noqa: E402
from mrsi_pipeline.io.sources import resolve_data_dir  # noqa: E402
from mrsi_pipeline.segmentation.fastsurfer import SEG_RELPATH  # noqa: E402
from mrsi_pipeline.segmentation.project import load_label_volume  # noqa: E402

SPECTRO = Path("~/Desktop/MRS_data/cni/spectrowips").expanduser()
GUI = Path("~/Desktop/GUI_output").expanduser()
#: Distinct from the yellow MRSI box and the cyan sub-voxel grid.
COLORS = ("#39FF14", "#FF2BD6", "#FF8C00", "#E8000B")


def box_corners(g) -> np.ndarray:
    """The 8 corners of a PRESS box (row / column / normal axes, as svs.box_fractions)."""
    axes = (g.row_dir, g.col_dir, g.normal)
    half = [0.5 * float(s) for s in g.press_size]
    return np.array([g.press_center + sum(s * h * a for s, h, a in zip(sign, half, axes))
                     for sign in itertools.product((-1, 1), repeat=3)])


def plane_section(corners: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> np.ndarray | None:
    """3-D points where the box's edges cross the plane (None if it misses the plane)."""
    d = (corners - origin) @ normal
    pts = []
    for i, j in itertools.combinations(range(8), 2):
        if bin(i ^ j).count("1") != 1:                  # not an edge of the box
            continue
        if d[i] == 0:
            pts.append(corners[i])
        if d[i] * d[j] < 0:
            t = d[i] / (d[i] - d[j])
            pts.append(corners[i] + t * (corners[j] - corners[i]))
    return np.array(pts) if len(pts) >= 3 else None


def seg_overlay(t1, labels, center, u, v, fov: float, px: int = 500, alpha: float = 0.45):
    """T1 with the segmentation over it on the plane (u, v) through ``center``."""
    from mrsi_pipeline.imaging.figures import auto_window, read_freesurfer_lut
    from mrsi_pipeline.imaging.reslice import sample_plane
    lut = read_freesurfer_lut()
    plane = sample_plane(t1, center, u, v, fov, fov, px, px)
    ids = sample_plane(labels, center, u, v, fov, fov, px, px, order=0).image.astype(int)
    rgb = np.zeros(ids.shape + (3,))
    for lab in np.unique(ids):
        if lab > 0:
            rgb[ids == lab] = lut.get(lab, (1.0, 0.0, 1.0))
    a = np.where(ids > 0, alpha, 0.0)[..., None]
    win = auto_window(t1.data)
    grey = np.clip((plane.image - win.vmin) / (win.vmax - win.vmin), 0, 1)[..., None]
    return plane, grey * (1 - a) + rgb * a


def draw_box(ax, plane, g, color, lw, ls="-"):
    """A box's section with the plane (solid/``ls``); its projected footprint when it
    misses the plane. Returns True when it cuts the plane."""
    normal = np.cross(plane.u_dir, plane.v_dir)
    corners = box_corners(g)
    sec = plane_section(corners, plane.center, normal / np.linalg.norm(normal))
    if sec is not None:
        loop = project_hull(plane, sec)
        ax.plot(loop[:, 0], loop[:, 1], color=color, lw=lw, ls=ls)
        return True
    foot = project_hull(plane, corners)
    ax.plot(foot[:, 0], foot[:, 1], color=color, lw=0.9, ls=":")
    return False


def sagittal(a, t1, labels, mrsi, pfile, exam) -> Path:
    """One sagittal panel through each SVS box centre's R-L position."""
    boxes = [(s, read_mrsi_geometry(pfile(s)), COLORS[k % len(COLORS)], "-")
             for k, s in enumerate(a.svs)]
    boxes += [(s, read_mrsi_geometry(pfile(s)), COLORS[(len(a.svs) + k) % len(COLORS)], "--")
              for k, s in enumerate(a.compare_svs or [])]
    slabs = [(a.series, mrsi, "-")] + [(n, read_mrsi_geometry(pfile(n)), "--")
                                       for n in (a.also_mrsi or [])]
    u, v = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])     # anterior, superior
    fov = 3.0 * max(float(max(g.press_size)) for _s, g, _c, _l in boxes) + 20.0
    xs = [(s, float(g.press_center[0])) for s, g, _c, ls in boxes if ls == "-"]
    fig, axs = plt.subplots(1, len(xs), figsize=(5.2 * len(xs), 5.9), squeeze=False)
    for ax, (s, x) in zip(axs[0], xs):
        g0 = dict((b[0], b[1]) for b in boxes)[s]
        center = np.array([x, g0.press_center[1], g0.press_center[2]])
        plane, img = seg_overlay(t1, labels, center, u, v, fov)
        ax.imshow(img, origin="lower", extent=plane.extent)
        for n, g, ls in slabs:
            draw_box(ax, plane, g, "yellow", 2.0 if ls == "-" else 1.4, ls)
        for _s, g, c, ls in boxes:
            draw_box(ax, plane, g, c, 2.2 if ls == "-" else 1.5, ls)
        side = "R" if x > 0 else "L"
        ax.set_title(f"sagittal through SVS {s} centre ({side} {abs(x):.1f} mm)", fontsize=9)
        for txt, xy in (("A", (0.97, 0.5)), ("P", (0.03, 0.5)), ("S", (0.5, 0.97)), ("I", (0.5, 0.03))):
            ax.text(*xy, txt, transform=ax.transAxes, ha="center", va="center", color="white",
                    fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="square,pad=0.15", fc="0.3", ec="none", alpha=0.7))
        ax.set_xticks([]); ax.set_yticks([])
    handles = [Line2D([], [], color="yellow", lw=2.0 if ls == "-" else 1.4, ls=ls,
                      label=f"MRSI series {n} slab ({g.series_desc}, {g.slice_thickness:g} mm)")
               for n, g, ls in slabs]
    handles += [Line2D([], [], color=c, lw=2.2 if ls == "-" else 1.5, ls=ls,
                       label=f"SVS {s}: {g.series_desc}") for s, g, c, ls in boxes]
    handles.append(Line2D([], [], color="0.6", lw=0.9, ls=":", label="box not cut by this plane (projected)"))
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.5, frameon=False)
    fig.suptitle(f"{a.scan_id}: MRSI slab and SVS boxes, sagittal", fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 0.97))
    out = figures_dir(a.out, exam, a.scan_id) / (f"{a.scan_id}_sagittal_svs"
                                                  + "_".join(str(s) for s in a.svs) + ".png")
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.05)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--study", required=True, help="e.g. testcsi52")
    ap.add_argument("--series", type=int, required=True, help="the MRSI series")
    ap.add_argument("--scan-id", required=True, help="the MRSI scan id, e.g. testcsi52_4")
    ap.add_argument("--svs", type=int, nargs="+", required=True, help="SVS series to draw")
    ap.add_argument("--out", type=Path, default=GUI)
    ap.add_argument("--sagittal", action="store_true", help="also the sagittal view")
    ap.add_argument("--also-mrsi", type=int, nargs="*", help="another MRSI series' slab (sagittal)")
    ap.add_argument("--compare-svs", type=int, nargs="*", help="more boxes, dashed (sagittal)")
    a = ap.parse_args()

    _, staged, _ = resolve_data_dir(SPECTRO / a.study)
    pfile = lambda n: next((staged / next(d.name for d in staged.iterdir()  # noqa: E731
                                          if d.name.endswith(f"_{n}_1_pfile.7"))).glob("P*.7"))
    mrsi = read_mrsi_geometry(pfile(a.series))
    exam = detect_exam(staged)
    t1 = load_dicom_series(discover_exam_inputs(staged, exam).t1)
    labels = load_label_volume(a.out / f"{a.study}_seg" / a.study / SEG_RELPATH)

    fig, info = render_panel_E(t1, labels, mrsi,
                               title=f"E  segmentation, MRSI plane ({a.scan_id}) — SVS "
                                     + ", ".join(str(s) for s in a.svs) + " boxes")
    ax, plane = fig.axes[0], info["plane"]
    normal = np.cross(plane.u_dir, plane.v_dir)
    normal /= np.linalg.norm(normal)
    half_slab = 0.5 * float(mrsi.slice_thickness)
    handles = [Line2D([], [], color="yellow", lw=2, label=f"MRSI PRESS box (slab {2 * half_slab:g} mm)")]
    for k, s in enumerate(a.svs):
        g = read_mrsi_geometry(pfile(s))
        c = COLORS[k % len(COLORS)]
        corners = box_corners(g)
        foot = project_hull(plane, corners)
        ax.plot(foot[:, 0], foot[:, 1], color=c, lw=1.2, ls="--")
        sec = plane_section(corners, mrsi.center, normal)
        if sec is not None:
            loop = project_hull(plane, sec)
            ax.plot(loop[:, 0], loop[:, 1], color=c, lw=2.2)
        dist = float((g.press_center - mrsi.center) @ normal) + 0.0
        dist = 0.0 if abs(dist) < 0.05 else dist
        size = "x".join(f"{v:g}" for v in g.press_size)
        handles.append(Line2D([], [], color=c, lw=2.2,
                              label=f"SVS {s}: {g.series_desc} ({size} mm), centre "
                                    f"{dist:+.1f} mm from plane"
                                    + ("" if sec is not None else ", misses plane")))
    handles.append(Line2D([], [], color="0.6", lw=1.2, ls="--", label="box footprint (projected)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.01), fontsize=7,
              frameon=False)
    out = figures_dir(a.out, exam, a.scan_id) / (f"{a.scan_id}_panelE_svs"
                                                  + "_".join(str(s) for s in a.svs) + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.05)
    print(f"wrote {out}")
    if a.sagittal:
        print(f"wrote {sagittal(a, t1, labels, mrsi, pfile, exam)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
