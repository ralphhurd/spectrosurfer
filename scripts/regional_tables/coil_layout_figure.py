"""PRESS box, MRSI field of view and APPROXIMATE positions of chosen receive coils,
on panel A (T1) and panel B (HOS phase map) -- testcsi52 (RH, 2026-10-25).

Why: testcsi52's 4.3-3.6 ppm fit artefact is carried mostly by receive channels
1, 2, 5, 14, 17 and 18 (0-based), and RH suspects fold-back of pickup from beyond
the 140 mm FOV.

**Coil positions are an assumption, not a measurement.** The Nova 3T 32-channel
head coil manual (Model 3832016, Appendix I) gives the element layout -- eight
columns of four, P1 = top (anterior) half, P2 = bottom (posterior), each column
running from near the vertex (superior) out to the base (inferior) -- but not how
elements map to data channels. Assumed here:
- channel c (0-based) is element P1-(c+1) for c < 16 and P2-(c-15) otherwise;
- the drawing is mirrored left-right (viewed from the feet), so that channel 1 =
  P1-2 sits anterior-right, where RH places coil 1.

Under that assumption each element is put on a sphere about the head centre. Its
azimuth comes from its column, its elevation from its position in the column
(near the vertex = superior). The data could not localise the coils: the in-box
sensitivity gradients are too shallow and the FOV edges carry folded-in signal.

Also drawn: the in-plane FOV (140 x 140 mm, centred on the MRSI centre); head
tissue outside it folds back across the FOV along each phase-encode axis.

    uv run --extra imaging python scripts/regional_tables/coil_layout_figure.py --coils 1 2 5 14 17 18

Writes ``~/Desktop/GUI_output/32440_figures/testcsi52_coils_panelAB.png`` (and .pdf).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mrsi_pipeline.imaging.dicom import load_b0map, load_dicom_series  # noqa: E402
from mrsi_pipeline.imaging.discover import detect_exam, discover_exam_inputs  # noqa: E402
from mrsi_pipeline.imaging.figures import render_panel_A, render_panel_B  # noqa: E402
from mrsi_pipeline.imaging.pfile import read_mrsi_geometry  # noqa: E402
from mrsi_pipeline.io.sources import resolve_data_dir  # noqa: E402

SPECTRO = Path("~/Desktop/MRS_data/cni/spectrowips").expanduser()
GUI = Path("~/Desktop/GUI_output").expanduser()

#: Column azimuths (deg; 0 = patient right, 90 = anterior), after the left-right
#: mirror described above, and the elements of each column from vertex outward.
COLUMNS = {
    "P1-1..4": (20.0, (4, 3, 2, 1)), "P1-5..8": (78.0, (8, 7, 6, 5)),
    "P1-9..12": (102.0, (9, 10, 11, 12)), "P1-13..16": (160.0, (13, 14, 15, 16)),
    "P2-1..4": (200.0, (1, 2, 3, 4)), "P2-5..8": (258.0, (5, 6, 7, 8)),
    "P2-9..12": (282.0, (9, 10, 11, 12)), "P2-13..16": (340.0, (13, 14, 15, 16)),
}
#: Elevation (deg above the axial plane through the head centre) by ring, vertex outward.
RING_ELEVATION = (62.0, 42.0, 22.0, 2.0)
COLOURS = ("#E8000B", "#FF8C00", "#39FF14", "#00E5FF", "#FF2BD6", "#FFFFFF")


def element(channel: int) -> tuple[str, float, float]:
    """(element name, azimuth, elevation) of a 0-based data channel (assumed mapping)."""
    plug, num = ("P1", channel + 1) if channel < 16 else ("P2", channel - 15)
    for col, (az, members) in COLUMNS.items():
        if col.startswith(plug) and num in members:
            return f"{plug}-{num}", az, RING_ELEVATION[members.index(num)]
    raise ValueError(channel)


def head_centre_radius(t1, z: float) -> tuple[np.ndarray, float]:
    """Centroid and mean radius of the head on the axial slice at ``z`` (RAS mm)."""
    xs, ys = np.meshgrid(np.arange(-110, 111, 2.0), np.arange(-140, 121, 2.0))
    pts = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], 1)
    ijk = np.rint(t1.world_to_voxel(pts[None])[0]).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(t1.data.shape[:3])), 1)
    val = np.zeros(len(pts))
    val[ok] = t1.data[tuple(ijk[ok].T)]
    head = val > 0.15 * np.percentile(val[val > 0], 95)
    c = pts[head].mean(0)
    r = float(np.sqrt(head.sum() * 4.0 / np.pi))         # equal-area radius
    return c, r


def overlay(ax, plane, geom, coils, centre, radius, kind: str):
    """FOV square (axial) or band (sagittal), and the coil markers."""
    u, v, n = geom.row_dir, geom.col_dir, geom.normal
    h0, h1 = geom.fov[0] / 2, geom.fov[1] / 2
    if kind == "axial":
        corners = [geom.center + a * h0 * u + b * h1 * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
        uv = plane.world_to_pixel(np.array(corners))
        ax.plot(uv[:, 0], uv[:, 1], color="cyan", lw=1.6, ls="--")
    else:   # sagittal: the FOV's A-P extent within the slab
        t = geom.slice_thickness / 2
        corners = [geom.center + a * h1 * v + b * t * n for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
        uv = plane.world_to_pixel(np.array(corners))
        ax.plot(uv[:, 0], uv[:, 1], color="cyan", lw=1.6, ls="--")
    for k, ch in enumerate(coils):
        name, az, el = element(ch)
        a, e = np.radians(az), np.radians(el)
        rr = radius + 12.0
        pos = centre + rr * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        p = plane.world_to_pixel(pos[None])[0]
        col = COLOURS[k % len(COLOURS)]
        normal = np.cross(plane.u_dir, plane.v_dir)
        far = abs(float((pos - plane.center) @ (normal / np.linalg.norm(normal)))) > 40.0
        # a coil far from the displayed plane is drawn faded and dashed: it is only projected here
        ax.plot(*p, marker="o", ms=9 if far else 11, mfc="none", mec=col, mew=1.4 if far else 2.2,
                alpha=0.55 if far else 1.0, ls="none")
        if far:
            ax.add_patch(plt.Circle(p, 4.5, fill=False, ls=":", ec=col, lw=1.0, alpha=0.7))
        ax.annotate(f"{ch}" + ("*" if far else ""), p, xytext=(6, 6), textcoords="offset points",
                    color=col, fontsize=9, fontweight="bold", alpha=0.6 if far else 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--study", default="testcsi52")
    ap.add_argument("--series", type=int, default=4)
    ap.add_argument("--coils", type=int, nargs="+", required=True)
    a = ap.parse_args()
    _, root, _ = resolve_data_dir(SPECTRO / a.study)
    ex = discover_exam_inputs(root, detect_exam(root))
    pf = next((root / next(d.name for d in root.iterdir()
                           if d.name.endswith(f"_{a.series}_1_pfile.7"))).glob("P*.7"))
    geom = read_mrsi_geometry(pf)
    t1 = load_dicom_series(ex.t1)
    phase, mag = load_b0map(ex.phase)
    centre, radius = head_centre_radius(t1, float(geom.center[2]))
    figA, infoA = render_panel_A(t1, geom, fov=260.0, ab_plane="axial")
    figB, infoB = render_panel_B(t1, phase, geom, magnitude=mag, fov=260.0, ab_plane="axial")
    for fig, info in ((figA, infoA), (figB, infoB)):
        ax_s, ax_a = fig.axes[0], fig.axes[1]
        overlay(ax_s, info["sagittal"], geom, a.coils, centre, radius, "sagittal")
        overlay(ax_a, info["second"], geom, a.coils, centre, radius, "axial")
    # one page: A over B, plus a key
    out = GUI / f"{exam_figs(ex)}_figures" / f"{a.study}_coils_panelAB"
    out.parent.mkdir(parents=True, exist_ok=True)
    pages = []
    for fig, tag in ((figA, "A"), (figB, "B")):
        p = out.with_name(out.name + f"_{tag}.png")
        fig.savefig(p, dpi=160, bbox_inches="tight")
        plt.close(fig)
        pages.append(p)
    from PIL import Image
    ims = [Image.open(p).convert("RGB") for p in pages]
    w = max(i.width for i in ims)
    key_lines = ["Yellow: PRESS box.  Cyan dashed: MRSI FOV (140 x 140 mm in-plane; sagittal: its A-P extent "
                 "within the 10 mm slab).",
                 "Circles: excluded receive channels (0-based) at ASSUMED positions -- Nova 32ch manual Appendix I "
                 "layout, channel c = P1-(c+1) / P2-(c-15), drawing mirrored L-R so channel 1 sits "
                 "anterior-right (RH).",
                 "Elements are on a sphere about the head; superior ones project inside the head outline; * = more than 40 mm "
                 "from the displayed plane (projected). "
                 "Not localised from the data.  " + "  ".join(
                     f"{c}: {element(c)[0]} ({_dir(element(c)[1], element(c)[2])})" for c in a.coils)]
    fig = plt.figure(figsize=(w / 160, (sum(i.height for i in ims) + 260) / 160), dpi=160)
    y = 0
    for im in ims:
        axx = fig.add_axes([0, 1 - (y + im.height) / (sum(i.height for i in ims) + 260), im.width / w,
                            im.height / (sum(i.height for i in ims) + 260)])
        axx.imshow(im)
        axx.set_axis_off()
        y += im.height
    fig.text(0.01, 0.012, "\n".join(key_lines), fontsize=7.5, va="bottom", wrap=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=160)
    plt.close(fig)
    print("wrote", out.with_suffix(".png"), out.with_suffix(".pdf"))
    return 0


def _dir(az: float, el: float) -> str:
    ap_ = "anterior" if np.sin(np.radians(az)) > 0.3 else "posterior" if np.sin(np.radians(az)) < -0.3 else ""
    lr = "right" if np.cos(np.radians(az)) > 0.3 else "left" if np.cos(np.radians(az)) < -0.3 else ""
    si = "superior" if el > 30 else "mid" if el > 12 else "inferior"
    return "-".join(x for x in (ap_, si, lr) if x)


def exam_figs(ex) -> str:
    return str(ex.exam)


if __name__ == "__main__":
    raise SystemExit(main())
