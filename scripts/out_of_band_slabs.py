"""Why an SVS voxel is not the volume its pulses excite.

A PRESS/sLASER prescription is the INTERSECTION of three orthogonal
slice-selective slabs. The voxel is where all three meet, but each slab on its
own runs the width of the head, and water inside a slab that has been shifted
out of the suppression stop-band by B0 can be re-excited by the coherence
pathways the intersecting slices generate -- worst at the slab EDGES, where the
inversion is poorest (RH, *Artifacts in MR Spectroscopy*, Fig 3.3: SE-2,3 /
SE-1,3 / F3).

This draws the slabs on the measured HOS phase map, in the prescription's own
frame, so the xy / xz / yz views are the three pairs of crossing slabs. The
point the pictures make is comparative rather than absolute: the MRSI PRESS box
is far LARGER than the SVS one, so its slabs enclose *more* off-resonance
tissue, yet MRSI is the arm that works -- because phase encoding rejects
out-of-volume signal spatially, where SVS can only cancel it by phase cycling.

    uv run --extra imaging python scripts/out_of_band_slabs.py <out_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mrsi_pipeline.imaging.dicom import load_b0map, load_dicom_series  # noqa: E402
from mrsi_pipeline.imaging.discover import detect_exam, discover_exam_inputs  # noqa: E402
from mrsi_pipeline.imaging.figures import phase_cmap_norm, resolve_window  # noqa: E402
from mrsi_pipeline.imaging.grid import project_hull  # noqa: E402
from mrsi_pipeline.imaging.pfile import read_mrsi_geometry  # noqa: E402
from mrsi_pipeline.imaging.reslice import sample_plane  # noqa: E402

FOV = 220.0          # mm, enough to hold the whole head so the slabs run off it
PX = 420
PHASE_RANGE = 220.0  # Hz, the map's own range

#: Reference offsets drawn on the histogram. NOT the measured stop-band edge --
#: the suppression bandwidth is a sequence parameter this figure does not know.
#: 1 ppm at 127.8 MHz is ~128 Hz, and water-to-NAA is 2.7 ppm ~ 345 Hz, so these
#: bracket "far enough off-resonance to matter".
REFERENCE_HZ = (100.0, 200.0)


def brain_mask(mag, frac=0.08):
    """Magnitude-thresholded mask, the same rule panel B masks its overlay with."""
    pos = mag.data[mag.data > 0]
    return mag.data > frac * float(np.percentile(pos, 95)) if pos.size else None


def slab_distance(plane, axis, centre):
    """Signed distance from the slab's mid-plane, on the plane's pixel grid."""
    a = float(np.dot(plane.u_dir, axis))
    b = float(np.dot(plane.v_dir, axis))
    d0 = float(np.dot(plane.center - centre, axis))
    u = (np.arange(plane.image.shape[1]) - plane.image.shape[1] / 2 + 0.5) * (
        plane.fov_u / plane.image.shape[1])
    v = (np.arange(plane.image.shape[0]) - plane.image.shape[0] / 2 + 0.5) * (
        plane.fov_v / plane.image.shape[0])
    U, V = np.meshgrid(u, v)
    return U, V, d0 + a * U + b * V


def draw(ax, t1p, php, magp, geom, axes_pair, win, cmap, norm):
    ax.imshow(t1p.image, cmap="gray", vmin=win.vmin, vmax=win.vmax,
              extent=t1p.extent, origin="lower")
    bad = np.abs(php.image) < 1e-3
    if magp is not None:
        pos = magp.image[magp.image > 0]
        if pos.size:
            bad = bad | (magp.image < 0.08 * float(np.percentile(pos, 95)))
    im = ax.imshow(np.ma.masked_where(bad, php.image), cmap=cmap, norm=norm,
                   extent=php.extent, origin="lower", alpha=0.85)

    for axis, half, colour in axes_pair:
        U, V, D = slab_distance(php, axis, geom.press_center)
        # The slab itself, and its two edges -- the edges are the part that
        # matters, so they are drawn solid while the body is barely tinted.
        ax.contourf(U, V, np.abs(D), levels=[0, half], colors=[colour], alpha=0.13)
        ax.contour(U, V, D, levels=[-half, half], colors=[colour],
                   linewidths=1.4, linestyles="-")
    box = project_hull(t1p, geom.press_corners_3d())
    ax.plot(box[:, 0], box[:, 1], color="white", lw=1.6)
    ax.set_xticks([]), ax.set_yticks([])
    return im


def slab_stats(phase, mask, geom):
    """|Δf| inside each slab and inside the box, over the whole volume."""
    idx = np.indices(phase.data.shape).reshape(3, -1).T
    world = np.concatenate([idx, np.ones((len(idx), 1))], axis=1) @ phase.affine.T
    world = world[:, :3]
    d = world - geom.press_center
    inside = []
    for axis, half in zip((geom.row_dir, geom.col_dir, geom.normal),
                          np.asarray(geom.press_size, float) / 2.0):
        inside.append(np.abs(d @ np.asarray(axis, float)) <= half)
    flat_phase = phase.data.reshape(-1)
    flat_mask = mask.reshape(-1) if mask is not None else np.ones_like(flat_phase, bool)
    out = {}
    for name, sel in (("slab 1", inside[0]), ("slab 2", inside[1]),
                      ("slab 3", inside[2]),
                      ("voxel", inside[0] & inside[1] & inside[2])):
        keep = sel & flat_mask & np.isfinite(flat_phase)
        out[name] = np.abs(flat_phase[keep])
    return out


def figure_for(label, study, pfile, out_dir):
    inputs = discover_exam_inputs(study, detect_exam(study))
    t1 = load_dicom_series(inputs.t1)
    phase, mag = load_b0map(inputs.phase)
    geom = read_mrsi_geometry(pfile)
    win = resolve_window(t1.data, None, None, None)
    cmap, norm = phase_cmap_norm(-PHASE_RANGE, PHASE_RANGE)

    r, c, n = (np.asarray(v, float) for v in (geom.row_dir, geom.col_dir, geom.normal))
    hr, hc, hn = np.asarray(geom.press_size, float) / 2.0
    RED, BLUE, GREEN = "#e8442a", "#2a6fe8", "#12a150"
    views = [
        ("xy  (the slice plane)", r, c, [(r, hr, RED), (c, hc, BLUE)]),
        ("xz", r, n, [(r, hr, RED), (n, hn, GREEN)]),
        ("yz", c, n, [(c, hc, BLUE), (n, hn, GREEN)]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4),
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.85]},
                             layout="constrained")
    im = None
    for ax, (title, u, v, pair) in zip(axes[:3], views):
        t1p = sample_plane(t1, geom.press_center, u, v, FOV, FOV, PX, PX)
        php = sample_plane(phase, geom.press_center, u, v, FOV, FOV, PX, PX)
        magp = sample_plane(mag, geom.press_center, u, v, FOV, FOV, PX, PX) if mag else None
        im = draw(ax, t1p, php, magp, geom, pair, win, cmap, norm)
        ax.set_title(title, fontsize=10)

    stats = slab_stats(phase, brain_mask(mag) if mag else None, geom)
    hx = axes[3]
    for (name, vals), colour in zip(list(stats.items())[:3], (RED, BLUE, GREEN)):
        if vals.size:
            hx.hist(vals, bins=60, range=(0, PHASE_RANGE), histtype="step",
                    density=True, color=colour, lw=1.5, label=name)
    vox = stats["voxel"]
    if vox.size:
        hx.hist(vox, bins=60, range=(0, PHASE_RANGE), histtype="stepfilled",
                density=True, color="0.35", alpha=0.55, label="voxel")
    for ref in REFERENCE_HZ:
        hx.axvline(ref, color="0.5", ls=":", lw=1)
    hx.set_xlabel("|Δf| (Hz)"), hx.set_ylabel("density")
    hx.set_title("off-resonance in each slab", fontsize=10)
    hx.legend(fontsize=7, frameon=False)

    frac = {k: (float((v > REFERENCE_HZ[0]).mean() * 100) if v.size else float("nan"))
            for k, v in stats.items()}
    box = "x".join(f"{v:g}" for v in np.asarray(geom.press_size, float))
    fig.suptitle(
        f"{label}   PRESS box {box} mm   —   brain voxels over "
        f"{REFERENCE_HZ[0]:g} Hz:  "
        f"slabs {frac['slab 1']:.0f}/{frac['slab 2']:.0f}/{frac['slab 3']:.0f} %"
        f"   vs voxel {frac['voxel']:.0f} %", fontsize=11)
    fig.colorbar(im, ax=axes[:3], fraction=0.02, pad=0.01, label="Hz")

    out = Path(out_dir) / f"out_of_band_{label.split()[0].lower()}_{Path(pfile).parent.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out}  ({', '.join(f'{k} {v:.0f}%' for k, v in frac.items())})")
    return out


def combined(rows, out_dir):
    """One slide: a row per prescription, the three slab pairs across it.

    ⚠️ The percentages compare slabs WITHIN a study, never between studies:
    testcsi_test's map is 128x128 at 3.29 mm and testcsi_legacy's is 64x64 at
    6.6 mm, so the coarser one simply cannot resolve the sinus dropout that
    drives the tail. Same reason the pipeline picks a phase map by resolution.
    """
    fig, axes = plt.subplots(len(rows), 3, figsize=(13.5, 4.3 * len(rows)),
                             layout="constrained")
    axes = np.atleast_2d(axes)
    im = None
    for row, (label, study, pfile) in enumerate(rows):
        inputs = discover_exam_inputs(study, detect_exam(study))
        t1 = load_dicom_series(inputs.t1)
        phase, mag = load_b0map(inputs.phase)
        geom = read_mrsi_geometry(pfile)
        win = resolve_window(t1.data, None, None, None)
        cmap, norm = phase_cmap_norm(-PHASE_RANGE, PHASE_RANGE)
        r, c, n = (np.asarray(v, float) for v in
                   (geom.row_dir, geom.col_dir, geom.normal))
        hr, hc, hn = np.asarray(geom.press_size, float) / 2.0
        RED, BLUE, GREEN = "#e8442a", "#2a6fe8", "#12a150"
        views = [("xy", r, c, [(r, hr, RED), (c, hc, BLUE)]),
                 ("xz", r, n, [(r, hr, RED), (n, hn, GREEN)]),
                 ("yz", c, n, [(c, hc, BLUE), (n, hn, GREEN)])]
        stats = slab_stats(phase, brain_mask(mag) if mag else None, geom)
        frac = {k: (float((v > REFERENCE_HZ[0]).mean() * 100) if v.size else 0.0)
                for k, v in stats.items()}
        for col, (title, u, v, pair) in enumerate(views):
            ax = axes[row, col]
            t1p = sample_plane(t1, geom.press_center, u, v, FOV, FOV, PX, PX)
            php = sample_plane(phase, geom.press_center, u, v, FOV, FOV, PX, PX)
            magp = (sample_plane(mag, geom.press_center, u, v, FOV, FOV, PX, PX)
                    if mag else None)
            im = draw(ax, t1p, php, magp, geom, pair, win, cmap, norm)
            if row == 0:
                ax.set_title(title, fontsize=11)
        box = "x".join(f"{v:g}" for v in np.asarray(geom.press_size, float))
        axes[row, 0].set_ylabel(
            f"{label}\n{box} mm\nslabs "
            f"{frac['slab 1']:.0f}/{frac['slab 2']:.0f}/{frac['slab 3']:.0f} %"
            f"  vs voxel {frac['voxel']:.0f} %", fontsize=9)
        axes[row, 0].axis("on")
        axes[row, 0].set_xticks([]), axes[row, 0].set_yticks([])
    fig.suptitle("The voxel is the intersection; the excited volume is three slabs. "
                 f"(% of in-brain voxels over {REFERENCE_HZ[0]:g} Hz)", fontsize=12)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="Hz")
    out = Path(out_dir) / "out_of_band_slide.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def main(argv):
    out_dir = Path(argv[1]).expanduser() if len(argv) > 1 else Path.home() / "Desktop/slides"
    test = Path.home() / "Desktop/MRS_data/testcsi_test"
    legacy = Path.home() / "Desktop/mrsi_data/testcsi_legacy"
    figure_for("testcsi_test MRSI (series 5, 16x16)", test,
               test / "32599_5_1_pfile.7/P88064.7", out_dir)
    figure_for("testcsi_test SVS (series 9, caudate)", test,
               test / "32599_9_1_pfile.7/P92160.7", out_dir)
    figure_for("testcsi_legacy MRSI (series 4, 14x14)", legacy,
               legacy / "25364_4_1_pfile.7/P60928.7", out_dir)
    # ⚠️ Series 11 and 12 are REPEAT prescriptions of 9 and 8 -- same boxes,
    # re-shimmed -- so they add nothing to a geometry figure. What changed
    # between the two runs is unestablished, so they are deliberately not drawn
    # here as a before/after.
    combined([("testcsi_test SVS s9 (caudate)", test,
               test / "32599_9_1_pfile.7/P92160.7"),
              ("testcsi_test MRSI s5 16x16", test,
               test / "32599_5_1_pfile.7/P88064.7"),
              ("testcsi_legacy MRSI s4 14x14", legacy,
               legacy / "25364_4_1_pfile.7/P60928.7")], out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
