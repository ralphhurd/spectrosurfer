"""Why an SVS voxel is not the volume its pulses excite.

A PRESS/sLASER prescription is the INTERSECTION of three orthogonal
slice-selective slabs. The voxel is where all three meet, but each slab on its
own runs the width of the head, and water inside one that B0 has pushed out of
the suppression stop-band is no longer suppressed -- it is simply available.

**The stop band is 75 Hz** (RH). Beyond that the water is not suppressed.

**The slabs are not hard-edged.** Each has a transition band where the profile
rolls off, and where a refocusing pulse refocuses POORLY. That is what makes
the edges the dangerous part rather than merely the blurry part: unsuppressed
water sitting in a transition band is acted on by an imperfect refocusing
pulse, and the unwanted coherence pathways the three intersecting slices
generate are exactly the ones that survive there (RH, *Artifacts in MR
Spectroscopy*, Fig 3.3: SE-2,3 / SE-1,3 / F3).

Drawn in the prescription's own frame, so xy / xz / yz are the three pairs of
crossing slabs, on the measured HOS phase map.

    uv run --extra imaging python scripts/out_of_band_slabs.py <out_dir> \
        [--transition-frac 0.15]

⚠️ The transition WIDTH is an assumption, not a measurement. The header gives
the pulse bandwidths (``rhi_user20``/``rhi_user21``, printed in every caption)
but not the profiles, and the rolloff is a property of the profile: a fraction
of the passband, hence a fraction of the slab. Set ``--transition-frac`` to the
real number for these pulses. Everything else in the figure is measured.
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
from mrsi_pipeline.imaging.pfile import _f, _read_header, read_mrsi_geometry  # noqa: E402
from mrsi_pipeline.imaging.reslice import sample_plane  # noqa: E402

FOV = 220.0          # mm, enough to hold the whole head so the slabs run off it
PX = 420
PHASE_RANGE = 220.0  # Hz, the map's own range

#: Water suppression stop band (RH). Past this the water is NOT suppressed.
STOP_BAND_HZ = 75.0

#: Transition width as a fraction of slab thickness, straddling each nominal
#: edge. ⚠️ ASSUMED -- see the module note. 0.15 means the profile rolls off
#: over 15 % of the slab, half inside the nominal edge and half outside.
TRANSITION_FRAC = 0.15

RED, BLUE, GREEN = "#e8442a", "#2a6fe8", "#12a150"


def pulse_bandwidths(pfile):
    """(excitation, refocusing) Hz from the header, or None."""
    try:
        h = _read_header(Path(pfile))
        return float(_f(h, "rhi_user20")), float(_f(h, "rhi_user21"))
    except Exception:
        return None


def brain_mask(mag, frac=0.08):
    pos = mag.data[mag.data > 0]
    return mag.data > frac * float(np.percentile(pos, 95)) if pos.size else None


def plane_grid(plane):
    u = (np.arange(plane.image.shape[1]) - plane.image.shape[1] / 2 + 0.5) * (
        plane.fov_u / plane.image.shape[1])
    v = (np.arange(plane.image.shape[0]) - plane.image.shape[0] / 2 + 0.5) * (
        plane.fov_v / plane.image.shape[0])
    return np.meshgrid(u, v)


def slab_distance(plane, axis, centre):
    """Signed distance from the slab's mid-plane, on the plane's pixel grid."""
    a = float(np.dot(plane.u_dir, axis))
    b = float(np.dot(plane.v_dir, axis))
    d0 = float(np.dot(plane.center - centre, axis))
    U, V = plane_grid(plane)
    return U, V, d0 + a * U + b * V


def draw(ax, t1p, php, magp, geom, pair, win, cmap, norm, trans_frac):
    ax.imshow(t1p.image, cmap="gray", vmin=win.vmin, vmax=win.vmax,
              extent=t1p.extent, origin="lower")
    bad = np.abs(php.image) < 1e-3
    if magp is not None:
        pos = magp.image[magp.image > 0]
        if pos.size:
            bad = bad | (magp.image < 0.08 * float(np.percentile(pos, 95)))
    im = ax.imshow(np.ma.masked_where(bad, php.image), cmap=cmap, norm=norm,
                   extent=php.extent, origin="lower", alpha=0.85)

    for axis, half, colour in pair:
        U, V, D = slab_distance(php, axis, geom.press_center)
        w = trans_frac * half                    # half-width of the transition
        # The passband barely tinted, the TRANSITION bands in solid colour.
        # That weighting is the message: the edges are where refocusing fails,
        # so they carry the ink. (White was tried and washes out against a
        # saturated phase map; matplotlib draws no hatch through "none".)
        ax.contourf(U, V, np.abs(D), levels=[0, half - w], colors=[colour],
                    alpha=0.08)
        ax.contourf(U, V, np.abs(D), levels=[half - w, half + w],
                    colors=[colour], alpha=0.55)
        ax.contour(U, V, D, levels=[-half, half], colors=[colour],
                   linewidths=0.8, alpha=0.9)
    box = project_hull(t1p, geom.press_corners_3d())
    ax.plot(box[:, 0], box[:, 1], color="white", lw=1.6)
    ax.set_xticks([]), ax.set_yticks([])
    return im


def slab_stats(phase, mask, geom, trans_frac):
    """Unsuppressed-water burden per slab, and in its transition band."""
    idx = np.indices(phase.data.shape).reshape(3, -1).T
    world = (np.concatenate([idx, np.ones((len(idx), 1))], axis=1)
             @ phase.affine.T)[:, :3]
    d = world - np.asarray(geom.press_center, float)
    flat = phase.data.reshape(-1)
    keep0 = (mask.reshape(-1) if mask is not None
             else np.ones_like(flat, bool)) & np.isfinite(flat)
    hot = np.abs(flat) > STOP_BAND_HZ

    bodies, transitions = [], []
    for axis, half in zip((geom.row_dir, geom.col_dir, geom.normal),
                          np.asarray(geom.press_size, float) / 2.0):
        dist = np.abs(d @ np.asarray(axis, float))
        w = trans_frac * half
        bodies.append(dist <= half)
        transitions.append((dist > half - w) & (dist <= half + w))

    def pct(sel):
        sel = sel & keep0
        return 100.0 * float((sel & hot).sum()) / max(int(sel.sum()), 1)

    voxel = bodies[0] & bodies[1] & bodies[2]
    return {
        "voxel": pct(voxel),
        "slabs": [pct(b) for b in bodies],
        "transitions": [pct(t) for t in transitions],
        # Volume actually sitting in a transition band AND unsuppressed, as a
        # multiple of the voxel's own volume -- the "how much extra" number.
        "trans_vs_voxel": [
            float(((t & keep0 & hot).sum()) / max(int((voxel & keep0).sum()), 1))
            for t in transitions],
    }


def views_for(geom):
    r, c, n = (np.asarray(v, float) for v in
               (geom.row_dir, geom.col_dir, geom.normal))
    hr, hc, hn = np.asarray(geom.press_size, float) / 2.0
    return [("xy  (the slice plane)", r, c, [(r, hr, RED), (c, hc, BLUE)]),
            ("xz", r, n, [(r, hr, RED), (n, hn, GREEN)]),
            ("yz", c, n, [(c, hc, BLUE), (n, hn, GREEN)])]


def load(study, pfile):
    inputs = discover_exam_inputs(study, detect_exam(study))
    t1 = load_dicom_series(inputs.t1)
    phase, mag = load_b0map(inputs.phase)
    return t1, phase, mag, read_mrsi_geometry(pfile)


def caption(geom, pfile, st):
    box = "x".join(f"{v:g}" for v in np.asarray(geom.press_size, float))
    bw = pulse_bandwidths(pfile)
    bwtxt = (f"exc {bw[0]:.0f} / ref {bw[1]:.0f} Hz" if bw else "bandwidths n/a")
    return (f"PRESS {box} mm   {bwtxt}\n"
            f"unsuppressed (>{STOP_BAND_HZ:g} Hz): voxel {st['voxel']:.0f} %  |  "
            f"slabs {'/'.join(f'{v:.0f}' for v in st['slabs'])} %  |  "
            f"transition bands {'/'.join(f'{v:.0f}' for v in st['transitions'])} %")


def figure_for(label, study, pfile, out_dir, trans_frac):
    t1, phase, mag, geom = load(study, pfile)
    win = resolve_window(t1.data, None, None, None)
    cmap, norm = phase_cmap_norm(-PHASE_RANGE, PHASE_RANGE)
    st = slab_stats(phase, brain_mask(mag) if mag else None, geom, trans_frac)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8), layout="constrained")
    im = None
    for ax, (title, u, v, pair) in zip(axes, views_for(geom)):
        t1p = sample_plane(t1, geom.press_center, u, v, FOV, FOV, PX, PX)
        php = sample_plane(phase, geom.press_center, u, v, FOV, FOV, PX, PX)
        magp = (sample_plane(mag, geom.press_center, u, v, FOV, FOV, PX, PX)
                if mag else None)
        im = draw(ax, t1p, php, magp, geom, pair, win, cmap, norm, trans_frac)
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"{label}\n{caption(geom, pfile, st)}", fontsize=10)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="Hz")
    out = Path(out_dir) / f"out_of_band_{Path(pfile).parent.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out.name}  voxel {st['voxel']:.0f}%  slabs "
          f"{'/'.join(f'{v:.0f}' for v in st['slabs'])}%  transition "
          f"{'/'.join(f'{v:.0f}' for v in st['transitions'])}%")
    return out


def combined(rows, out_dir, trans_frac):
    """One slide: a row per prescription, the three slab pairs across it.

    ⚠️ Percentages compare slabs WITHIN a study, never between: testcsi_test
    has a 128x128 3.29 mm map and testcsi_legacy a 64x64 6.6 mm one, and the
    coarse map cannot resolve the sinus dropout that drives the tail.
    """
    fig, axes = plt.subplots(len(rows), 3, figsize=(13.5, 4.5 * len(rows)),
                             layout="constrained")
    axes = np.atleast_2d(axes)
    im = None
    for row, (label, study, pfile) in enumerate(rows):
        t1, phase, mag, geom = load(study, pfile)
        win = resolve_window(t1.data, None, None, None)
        cmap, norm = phase_cmap_norm(-PHASE_RANGE, PHASE_RANGE)
        st = slab_stats(phase, brain_mask(mag) if mag else None, geom, trans_frac)
        for col, (title, u, v, pair) in enumerate(views_for(geom)):
            ax = axes[row, col]
            t1p = sample_plane(t1, geom.press_center, u, v, FOV, FOV, PX, PX)
            php = sample_plane(phase, geom.press_center, u, v, FOV, FOV, PX, PX)
            magp = (sample_plane(mag, geom.press_center, u, v, FOV, FOV, PX, PX)
                    if mag else None)
            im = draw(ax, t1p, php, magp, geom, pair, win, cmap, norm, trans_frac)
            if row == 0:
                ax.set_title(title.split()[0], fontsize=11)
        # Short name on the spine; the numbers as text INSIDE the panel. As a
        # rotated multi-line ylabel they ran into the row above.
        axes[row, 0].set_ylabel(label, fontsize=9)
        axes[row, 0].axis("on")
        axes[row, 0].set_xticks([]), axes[row, 0].set_yticks([])
        axes[row, 0].text(
            0.02, 0.02, caption(geom, pfile, st).replace("   ", "  "),
            transform=axes[row, 0].transAxes, fontsize=7.5, color="white",
            va="bottom", ha="left",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=2))
    fig.suptitle(
        "The voxel is the intersection; the excited volume is three slabs.\n"
        f"Solid edge bands = the transition band ({trans_frac:.0%} of slab, "
        f"ASSUMED), where refocusing is poor and water past the "
        f"{STOP_BAND_HZ:g} Hz stop band is unsuppressed.", fontsize=11)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="Hz")
    out = Path(out_dir) / "out_of_band_slide.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out.name}")
    return out


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    trans = TRANSITION_FRAC
    if "--transition-frac" in argv:
        trans = float(argv[argv.index("--transition-frac") + 1])
        args = [a for a in args if a != str(trans)]
    out_dir = Path(args[0]).expanduser() if args else Path.home() / "Desktop/slides"
    test = Path.home() / "Desktop/MRS_data/testcsi_test"
    legacy = Path.home() / "Desktop/mrsi_data/testcsi_legacy"
    # ⚠️ Series 11 and 12 are REPEAT prescriptions of 9 and 8, re-shimmed, so
    # they add nothing to a geometry figure and are deliberately not drawn as a
    # before/after -- what changed between the runs is unestablished.
    rows = [("testcsi_test SVS s9 (caudate)", test,
             test / "32599_9_1_pfile.7/P92160.7"),
            ("testcsi_test MRSI s5 16x16", test,
             test / "32599_5_1_pfile.7/P88064.7"),
            ("testcsi_legacy MRSI s4 14x14", legacy,
             legacy / "25364_4_1_pfile.7/P60928.7")]
    for label, study, pfile in rows:
        figure_for(label, study, pfile, out_dir, trans)
    combined(rows, out_dir, trans)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
