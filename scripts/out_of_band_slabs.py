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
from mrsi_pipeline.imaging.figures import (_orientation_markers,  # noqa: E402
                                          phase_cmap_norm, resolve_window)
from mrsi_pipeline.imaging.grid import project_hull  # noqa: E402
from mrsi_pipeline.imaging.pfile import _f, _read_header, read_mrsi_geometry  # noqa: E402
from mrsi_pipeline.imaging.reslice import sample_plane  # noqa: E402

FOV = 220.0          # mm, enough to hold the whole head so the slabs run off it
PX = 420
PHASE_RANGE = 220.0  # Hz, the map's own range

#: Water suppression stop band (RH). Past this the water is NOT suppressed.
STOP_BAND_HZ = 75.0

#: Fallback transition width, as a fraction of slab thickness straddling each
#: nominal edge, used ONLY when no pulse duration is supplied. ⚠️ ASSUMED.
TRANSITION_FRAC = 0.15

#: Profile constant in ``Δf_transition ≈ k / T``. A pulse of duration ``T``
#: cannot have a transition sharper than about ``1/T``; k is where the specific
#: profile enters (a plain sinc is worse than an SLR pulse of the same length).
#: k = 1 is the optimistic end, so the bands drawn are a LOWER bound on width.
PROFILE_K = 1.0


def transition_fraction(bandwidth_hz, pulse_ms, k=PROFILE_K):
    """Transition width as a fraction of slab thickness, from the pulse.

    A slice-selective pulse of bandwidth ``BW`` on gradient ``G`` maps
    frequency to position as ``Δz = Δf / (γG)``, and the slab is
    ``L = BW / (γG)``. So a transition of width ``Δf`` in frequency is
    ``Δf / BW`` of the slab -- the gradient cancels, and the answer depends
    only on the TIME-BANDWIDTH PRODUCT:

        fraction = (k / T) / BW = k / (T · BW) = k / TBW

    A 4 ms excitation at 8 kHz is TBW 32, so ~3 % of the slab: far sharper
    than the 15 % fallback. Sharper edges do not make the transition
    unimportant -- refocusing is still poor across it, which is the point --
    but they do change how much unsuppressed water sits there, so the real
    pulse durations matter.
    """
    if not pulse_ms or not bandwidth_hz:
        return None
    tbw = (pulse_ms / 1000.0) * bandwidth_hz
    return float(k / tbw) if tbw > 0 else None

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


def draw(ax, t1p, php, magp, geom, pair, win, cmap, norm):
    ax.imshow(t1p.image, cmap="gray", vmin=win.vmin, vmax=win.vmax,
              extent=t1p.extent, origin="lower")
    bad = np.abs(php.image) < 1e-3
    if magp is not None:
        pos = magp.image[magp.image > 0]
        if pos.size:
            bad = bad | (magp.image < 0.08 * float(np.percentile(pos, 95)))
    im = ax.imshow(np.ma.masked_where(bad, php.image), cmap=cmap, norm=norm,
                   extent=php.extent, origin="lower", alpha=0.85)

    for sl in pair:
        U, V, D = slab_distance(php, sl.axis, geom.press_center)
        half, colour, w = sl.half, sl.colour, sl.w
        # The passband barely tinted, the TRANSITION bands in solid colour.
        # That weighting is the message: the edges are where refocusing fails,
        # so they carry the ink. (White was tried and washes out against a
        # saturated phase map; matplotlib draws no hatch through "none".)
        ax.contourf(U, V, np.abs(D), levels=[0, half - w], colors=[colour],
                    alpha=0.08)
        if w > 0:
            # Refocusing slabs only. The excitation slab has w = 0 by
            # construction, and [half, half] is not an increasing level pair.
            ax.contourf(U, V, np.abs(D), levels=[half - w, half + w],
                        colors=[colour], alpha=0.55)
        ax.contour(U, V, D, levels=[-half, half], colors=[colour],
                   linewidths=1.1 if w == 0 else 0.8, alpha=0.9,
                   linestyles="--" if w == 0 else "-")
    box = project_hull(t1p, geom.press_corners_3d())
    ax.plot(box[:, 0], box[:, 1], color="white", lw=1.6)
    ax.set_xticks([]), ax.set_yticks([])
    return im


def lattice(phase, mag, geom, step=1.0, extent=220.0):
    """Phase and brain mask on a fine isotropic lattice about the voxel.

    ⚠️ Not optional. A refocusing transition band can be a few TENTHS of a
    millimetre, while the phase map's voxels are ~2 mm: counting map voxels
    inside such a band gives 0 % or 46 % depending on whether a voxel centre
    happens to fall in it. Interpolating onto a 1 mm lattice makes the number
    depend on the field rather than on the map's sampling grid.
    """
    from scipy.ndimage import map_coordinates

    n = int(extent / step)
    a = (np.arange(n) - n / 2 + 0.5) * step
    G = np.stack(np.meshgrid(a, a, a, indexing="ij"), axis=-1).reshape(-1, 3)
    world = np.asarray(geom.press_center, float) + G
    ijk = phase.world_to_voxel(world)
    vals = map_coordinates(phase.data, [ijk[:, 0], ijk[:, 1], ijk[:, 2]],
                           order=1, mode="constant", cval=np.nan)
    keep = np.isfinite(vals)
    if mag is not None:
        mijk = mag.world_to_voxel(world)
        m = map_coordinates(mag.data.astype(float),
                            [mijk[:, 0], mijk[:, 1], mijk[:, 2]],
                            order=1, mode="constant", cval=0.0)
        pos = mag.data[mag.data > 0]
        if pos.size:
            keep = keep & (m > 0.08 * float(np.percentile(pos, 95)))
    return world, vals, keep


def band_points(geom, slabs, key, in_plane=1.0, across=9, extent=220.0):
    """Sample points filling one slab's transition shell, in ITS OWN frame.

    ⚠️ A global lattice cannot do this. The shell is a few tenths of a
    millimetre thick, so ANY isotropic lattice either misses it entirely (nan)
    or catches a chance slice of it. Sampling across the shell explicitly makes
    the count independent of how thin it is.
    """
    sl = slabs[key]
    others = [slabs[k].axis for k in ("row", "col", "normal") if k != key]
    n = int(extent / in_plane)
    a = (np.arange(n) - n / 2 + 0.5) * in_plane
    A, B = np.meshgrid(a, a)
    plane = (A[..., None] * others[0] + B[..., None] * others[1]).reshape(-1, 3)
    offs = np.linspace(sl.half - sl.w, sl.half + sl.w, across)
    pts = [np.asarray(geom.press_center, float) + plane + sign * t * sl.axis
           for sign in (1.0, -1.0) for t in offs]
    return np.concatenate(pts, axis=0)


def sample_at(phase, mag, pts):
    """Phase (Hz) and in-brain mask interpolated at arbitrary world points."""
    from scipy.ndimage import map_coordinates

    ijk = phase.world_to_voxel(pts)
    vals = map_coordinates(phase.data, [ijk[:, 0], ijk[:, 1], ijk[:, 2]],
                           order=1, mode="constant", cval=np.nan)
    keep = np.isfinite(vals)
    if mag is not None:
        mijk = mag.world_to_voxel(pts)
        m = map_coordinates(mag.data.astype(float),
                            [mijk[:, 0], mijk[:, 1], mijk[:, 2]],
                            order=1, mode="constant", cval=0.0)
        pos = mag.data[mag.data > 0]
        if pos.size:
            keep = keep & (m > 0.08 * float(np.percentile(pos, 95)))
    return vals, keep


def slab_stats(phase, mag, geom, slabs):
    """Unsuppressed-water burden per slab, and in the refocusing transitions."""
    world, vals, keep = lattice(phase, mag, geom)
    d = world - np.asarray(geom.press_center, float)
    hot = np.abs(vals) > STOP_BAND_HZ

    def pct(sel):
        sel = sel & keep
        n = int(sel.sum())
        return (100.0 * float((sel & hot).sum()) / n) if n else float("nan")

    bodies, transitions = [], {}
    for key in ("row", "col", "normal"):
        sl = slabs[key]
        dist = np.abs(d @ sl.axis)
        bodies.append(dist <= sl.half)
        if sl.w > 0:      # refocusing only -- see slabs_for
            v, k = sample_at(phase, mag, band_points(geom, slabs, key))
            nk = int(k.sum())
            transitions[key] = (100.0 * float((np.abs(v[k]) > STOP_BAND_HZ).sum()) / nk
                                if nk else float("nan"))
    voxel = bodies[0] & bodies[1] & bodies[2]
    return {"voxel": pct(voxel),
            "slabs": [pct(b) for b in bodies],
            "transitions": transitions}


class Slab:
    """One slice-selective slab: its axis, half-thickness, and pulse."""

    def __init__(self, axis, half, colour, name, pulse, bandwidth, frac):
        self.axis = np.asarray(axis, float)
        self.half = float(half)
        self.colour = colour
        self.name = name
        self.pulse = pulse            # "exc" or "ref"
        self.bandwidth = bandwidth
        self.frac = frac              # transition width / slab thickness
        self.w = frac * float(half)   # transition half-width, mm


def slabs_for(geom, pfile, opts):
    """The three slabs, each with the transition width its own pulse implies.

    ⚠️ WHICH axis the 90° excitation selects is not in the header, so it is a
    setting (``--exc-axis``, default ``normal``). It matters because the two
    pulses have different bandwidths -- 8000 vs 12000 Hz here -- so they do not
    produce the same transition width even at the same duration.
    """
    bw = pulse_bandwidths(pfile) or (None, None)
    r, c, n = (np.asarray(v, float) for v in
               (geom.row_dir, geom.col_dir, geom.normal))
    halves = np.asarray(geom.press_size, float) / 2.0
    axes = {"row": (r, halves[0], RED), "col": (c, halves[1], BLUE),
            "normal": (n, halves[2], GREEN)}
    out = {}
    for key, (axis, half, colour) in axes.items():
        is_exc = key == opts["exc_axis"]
        band = bw[0] if is_exc else bw[1]
        ms = opts["pulse_exc_ms"] if is_exc else opts["pulse_ref_ms"]
        frac = transition_fraction(band, ms, opts["profile_k"])
        # ⚠️ The EXCITATION transition band does not matter (RH): magnetization
        # tipped there is still in-band transverse magnetization -- signal at a
        # reduced flip angle, not a spurious pathway. It is the REFOCUSING
        # transitions that misbehave, because imperfect refocusing is what
        # generates the unwanted coherences. So the excitation slab gets no
        # transition band at all.
        out[key] = Slab(axis, half, colour, key, "exc" if is_exc else "ref",
                        band, 0.0 if is_exc
                        else (frac if frac is not None else opts["fallback"]))
    return out


#: A slab is drawn in a plane only if the plane cuts it at more than this
#: angle. ⚠️ Below it the intersection is GRAZING and the two boundaries land
#: far apart -- a 10 mm slab tilted 13.5 deg from axial puts 10/sin(13.5) =
#: 42.8 mm of the axial plane between its faces. That is geometrically right
#: and visually a lie: it reads as a 43 mm slab. cos of 60 deg = 0.5.
MIN_IN_PLANE_GRADIENT = 0.5


def steep_enough(slab, u_dir, v_dir):
    """Does this plane cut the slab steeply enough to draw its boundaries?"""
    return float(np.hypot(np.dot(u_dir, slab.axis),
                          np.dot(v_dir, slab.axis))) >= MIN_IN_PLANE_GRADIENT


#: Scanner axes, RAS+.
_R, _A, _S = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
              np.array([0, 0, 1.0]))


def views_for(geom, slabs, frame="prescription"):
    """The three view planes.

    ``prescription`` spans the slabs' own axes, so xy IS the prescribed plane.
    ⚠️ That frame CANNOT show obliquity -- it rotates it out by construction,
    and an ACPC-oblique prescription looks exactly like an axial one. It misled
    a reader into thinking the caudate voxel had been prescribed axially when
    its normal is 13.53 deg off axial and identical to the MRSI's.

    ``scanner`` spans true sagittal/coronal/axial, so a tilted slab is drawn
    tilted. Use it whenever the question is how the prescription sits in the
    head rather than what the slabs do to each other.
    """
    S = slabs
    if frame == "scanner":
        out = []
        for name, u, v in (("sagittal", -_A, _S), ("coronal", -_R, _S),
                           ("axial", -_R, _A)):
            keep = [sl for sl in (S["row"], S["col"], S["normal"])
                    if steep_enough(sl, u, v)]
            out.append((f"{name}  (not the ACPC plane)", u, v, keep))
        return out
    # ⚠️ xy uses MINUS col_dir so anterior/superior is at the top, the same
    # layout as figures._oblique_plane and as acpc_axes. xz and yz already put
    # +normal (superior) up and +col (posterior) right, so they are correct.
    return [("xy  =  the prescribed ACPC plane", S["row"].axis, -S["col"].axis,
             [S["row"], S["col"]]),
            ("xz", S["row"].axis, S["normal"].axis, [S["row"], S["normal"]]),
            ("yz", S["col"].axis, S["normal"].axis, [S["col"], S["normal"]])]


def load(study, pfile):
    inputs = discover_exam_inputs(study, detect_exam(study))
    t1 = load_dicom_series(inputs.t1)
    phase, mag = load_b0map(inputs.phase)
    return t1, phase, mag, read_mrsi_geometry(pfile)


def caption(geom, pfile, st, slabs, opts):
    box = "x".join(f"{v:g}" for v in np.asarray(geom.press_size, float))
    bw = pulse_bandwidths(pfile)
    bwtxt = (f"exc {bw[0]:.0f} / ref {bw[1]:.0f} Hz" if bw else "bandwidths n/a")
    derived = opts["pulse_exc_ms"] or opts["pulse_ref_ms"]
    widths = "/".join(f"{slabs[k].w * 2:.2f}" for k in ("row", "col", "normal")
                      if slabs[k].w > 0)
    how = ("from pulse duration" if derived
           else f"ASSUMED {opts['fallback']:.0%} of slab")
    return (f"PRESS {box} mm   {bwtxt}\n"
            f"unsuppressed (>{STOP_BAND_HZ:g} Hz): voxel {st['voxel']:.0f} %  |  "
            f"slabs {'/'.join(f'{v:.0f}' for v in st['slabs'])} %  |  "
            f"refocus transitions "
            f"{'/'.join(f'{k} {v:.0f}' for k, v in st['transitions'].items())} %\n"
            f"transition widths {widths} mm ({how})")


def histogram(ax, phase, mask, geom, slabs):
    """|Δf| in each slab and in the voxel, against the 75 Hz stop band."""
    idx = np.indices(phase.data.shape).reshape(3, -1).T
    world = (np.concatenate([idx, np.ones((len(idx), 1))], axis=1)
             @ phase.affine.T)[:, :3]
    d = world - np.asarray(geom.press_center, float)
    flat = phase.data.reshape(-1)
    keep = ((mask.reshape(-1) if mask is not None else np.ones_like(flat, bool))
            & np.isfinite(flat))
    bodies = []
    for key in ("row", "col", "normal"):
        sl = slabs[key]
        bodies.append(np.abs(d @ sl.axis) <= sl.half)
        vals = np.abs(flat[bodies[-1] & keep])
        if vals.size:
            ax.hist(vals, bins=60, range=(0, PHASE_RANGE), histtype="step",
                    density=True, color=sl.colour, lw=1.5, label=f"{key} slab")
    vox = np.abs(flat[bodies[0] & bodies[1] & bodies[2] & keep])
    if vox.size:
        ax.hist(vox, bins=60, range=(0, PHASE_RANGE), histtype="stepfilled",
                density=True, color="0.35", alpha=0.55, label="voxel")
    ax.axvspan(STOP_BAND_HZ, PHASE_RANGE, color="0.85", alpha=0.45, zorder=0)
    ax.axvline(STOP_BAND_HZ, color="0.25", lw=1.2)
    ax.annotate(f"{STOP_BAND_HZ:g} Hz\nstop band", (STOP_BAND_HZ, 0.97),
                xycoords=("data", "axes fraction"), fontsize=7.5,
                ha="left", va="top", xytext=(4, 0), textcoords="offset points")
    ax.set_xlabel("|Δf| (Hz)"), ax.set_ylabel("density")
    ax.set_title("off-resonance; shaded = unsuppressed", fontsize=10)
    ax.legend(fontsize=7, frameon=False)


def acpc_axes(geom):
    """Display axes for the prescribed plane, in the pipeline's own layout.

    ``row_dir`` across, ``-col_dir`` up -- the convention in
    ``figures._oblique_plane``: screen-left is R, and anterior/superior is at
    the TOP. ⚠️ I had +col_dir, which puts anterior at the bottom and quietly
    flips every panel upside down relative to the rest of the figures.
    """
    return np.asarray(geom.row_dir, float), -np.asarray(geom.col_dir, float)


def acpc_projection(phase, mag, geom, u_dir, v_dir, step=1.5, extent=220.0):
    """Project the field ALONG the column, into the prescribed (ACPC) plane.

    The row and col slabs intersect in a column that runs through the head
    along the slice normal. An in-plane slice shows the field only where the
    column crosses that one plane; what the column actually meets is whatever
    lies anywhere along its length. So for each (u, v) in the ACPC plane this
    takes the worst value encountered along the through-plane direction:

    * ``worst``  -- max |Δf|, i.e. how far out of the stop band it ever gets
    * ``steep``  -- max |∇Δf| in Hz/mm, i.e. how sharply the field sweeps
      through the band. RH's concern is the large REMOTE gradients that high-
      order focal shims leave behind, and a steep gradient is what drags water
      across the stop-band edge over a short distance.

    Returned in the plane's own (u, v) axes, so the slab bands overlay directly.
    """
    from scipy.ndimage import map_coordinates

    n = int(extent / step)
    a = (np.arange(n) - n / 2 + 0.5) * step
    U, V, W = np.meshgrid(a, a, a, indexing="ij")
    nrm = np.asarray(geom.normal, float)
    world = (np.asarray(geom.press_center, float)
             + U[..., None] * u_dir + V[..., None] * v_dir + W[..., None] * nrm)
    flat = world.reshape(-1, 3)
    ijk = phase.world_to_voxel(flat)
    vals = map_coordinates(phase.data, [ijk[:, 0], ijk[:, 1], ijk[:, 2]],
                           order=1, mode="constant", cval=np.nan).reshape(U.shape)
    keep = np.isfinite(vals)
    if mag is not None:
        mijk = mag.world_to_voxel(flat)
        m = map_coordinates(mag.data.astype(float),
                            [mijk[:, 0], mijk[:, 1], mijk[:, 2]],
                            order=1, mode="constant", cval=0.0).reshape(U.shape)
        pos = mag.data[mag.data > 0]
        if pos.size:
            keep &= m > 0.08 * float(np.percentile(pos, 95))

    field = np.where(keep, vals, np.nan)
    gu, gv, gw = np.gradient(np.nan_to_num(field), step, edge_order=1)
    grad = np.where(keep, np.sqrt(gu**2 + gv**2 + gw**2), np.nan)

    # ⚠️ NOT the max. Taking max |Δf| along a column that runs the height of
    # the head hits a sinus or the skull base for nearly every column, so the
    # panel saturates and discriminates nothing. The useful quantity is HOW
    # MUCH of the column is unsuppressed.
    with np.errstate(invalid="ignore"):
        inbrain = keep.sum(axis=2)
        unsupp = (keep & (np.abs(field) > STOP_BAND_HZ)).sum(axis=2)
        frac = np.where(inbrain > 0, 100.0 * unsupp / np.maximum(inbrain, 1),
                        np.nan)
        steep = np.nanmax(grad, axis=2)
    # meshgrid(indexing="ij") gives [u, v]; imshow wants [row=v, col=u]
    return frac.T, steep.T, [a[0], a[-1], a[0], a[-1]]


def figure_for(label, study, pfile, out_dir, opts, frame="prescription"):
    t1, phase, mag, geom = load(study, pfile)
    slabs = slabs_for(geom, pfile, opts)
    win = resolve_window(t1.data, None, None, None)
    cmap, norm = phase_cmap_norm(-PHASE_RANGE, PHASE_RANGE)
    mask = brain_mask(mag) if mag else None
    st = slab_stats(phase, mag, geom, slabs)

    fig, axes = plt.subplots(1, 4, figsize=(16.4, 4.6),
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.85]},
                             layout="constrained")
    im = None
    for ax, (title, u, v, pair) in zip(axes[:3], views_for(geom, slabs, frame)):
        t1p = sample_plane(t1, geom.press_center, u, v, FOV, FOV, PX, PX)
        php = sample_plane(phase, geom.press_center, u, v, FOV, FOV, PX, PX)
        magp = (sample_plane(mag, geom.press_center, u, v, FOV, FOV, PX, PX)
                if mag else None)
        im = draw(ax, t1p, php, magp, geom, pair, win, cmap, norm)
        _orientation_markers(ax, t1p)
        ax.set_title(title, fontsize=10)
    histogram(axes[3], phase, mask, geom, slabs)
    tilt = np.degrees(np.arccos(np.clip(abs(np.asarray(geom.normal, float) @ _S), -1, 1)))
    fig.suptitle(f"{label}   [{frame} frame, prescription {tilt:.1f}\u00b0 off axial]"
                 f"\n{caption(geom, pfile, st, slabs, opts)}", fontsize=9.5)
    fig.colorbar(im, ax=axes[:3], fraction=0.02, pad=0.01, label="Hz")
    tag = "" if frame == "prescription" else f"_{frame}"
    out = Path(out_dir) / f"out_of_band_{Path(pfile).parent.name}{tag}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out.name}  voxel {st['voxel']:.0f}%  slabs "
          f"{'/'.join(f'{v:.0f}' for v in st['slabs'])}%  refocus-transitions "
          f"{'/'.join(f'{k}={v:.0f}' for k, v in st['transitions'].items())}%")
    return out


def column_histogram(ax, phase, mag, geom, slabs):
    """|Δf| in the voxel, in the column, and in the head, against 75 Hz.

    The column -- the two refocusing slabs' intersection -- is the population
    that matters: it is where the two-pulse pathways come from. Showing it
    beside the voxel is the whole comparison in one panel.
    """
    world, vals, keep = lattice(phase, mag, geom)
    d = world - np.asarray(geom.press_center, float)
    inrow = np.abs(d @ slabs["row"].axis) <= slabs["row"].half
    incol = np.abs(d @ slabs["col"].axis) <= slabs["col"].half
    innrm = np.abs(d @ slabs["normal"].axis) <= slabs["normal"].half
    # ⚠️ ALL THREE pairwise columns, not just one. Two slabs crossing make a
    # column, and there are three such pairs. Only xy is the two REFOCUSING
    # slabs (the SE-2,3 pathway); xz and yz pair the excitation with one
    # refocusing pulse, which is the SE-1,3 family -- also two-pulse echoes,
    # also unsuppressed water, and they were missing from this panel.
    groups = [("whole head", keep, "0.6", 1.0, "step"),
              ("xy column (ref\u2229ref)", keep & inrow & incol,
               "#b8860b", 1.8, "step"),
              ("xz column (exc\u2229ref)", keep & inrow & innrm,
               "#0f8b8d", 1.4, "step"),
              ("yz column (exc\u2229ref)", keep & incol & innrm,
               "#8b1e8b", 1.4, "step"),
              ("voxel", keep & inrow & incol & innrm, "0.25", 1.0, "fill")]
    for name, sel, colour, lw, kind in groups:
        v = np.abs(vals[sel])
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        ax.hist(v, bins=60, range=(0, PHASE_RANGE), density=True,
                histtype="stepfilled" if kind == "fill" else "step",
                color=colour, lw=lw, alpha=0.55 if kind == "fill" else 1.0,
                label=f"{name}  ({100*float((v > STOP_BAND_HZ).mean()):.0f}% out)")
    ax.axvspan(STOP_BAND_HZ, PHASE_RANGE, color="0.85", alpha=0.45, zorder=0)
    ax.axvline(STOP_BAND_HZ, color="0.25", lw=1.2)
    ax.annotate(f"{STOP_BAND_HZ:g} Hz", (STOP_BAND_HZ, 0.97),
                xycoords=("data", "axes fraction"), fontsize=8, ha="left",
                va="top", xytext=(4, 0), textcoords="offset points")
    ax.set_xlabel("|\u0394f| (Hz)"), ax.set_ylabel("density")
    ax.set_title("shaded = unsuppressed", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)


def acpc_figure(label, study, pfile, out_dir, opts):
    """Where the columns meet bad field, seen in the plane as prescribed."""
    t1, phase, mag, geom = load(study, pfile)
    slabs = slabs_for(geom, pfile, opts)
    win = resolve_window(t1.data, None, None, None)
    cmap, norm = phase_cmap_norm(-PHASE_RANGE, PHASE_RANGE)
    ud, vd = acpc_axes(geom)
    frac, steep, ext = acpc_projection(phase, mag, geom, ud, vd)

    t1p = sample_plane(t1, geom.press_center, ud, vd, FOV, FOV, PX, PX)
    php = sample_plane(phase, geom.press_center, ud, vd, FOV, FOV, PX, PX)
    magp = (sample_plane(mag, geom.press_center, ud, vd, FOV, FOV, PX, PX)
            if mag else None)

    fig, axes = plt.subplots(1, 4, figsize=(18.6, 5.0),
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.9]},
                             layout="constrained")
    im0 = draw(axes[0], t1p, php, magp, geom, [slabs["row"], slabs["col"]],
               win, cmap, norm)
    _orientation_markers(axes[0], t1p)
    axes[0].set_title("ACPC plane as prescribed\n(field IN the plane)", fontsize=10)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.02, label="Hz")

    for ax, data, title, cm, unit, hi in (
            (axes[1], frac, f"% of column past the {STOP_BAND_HZ:g} Hz stop band",
             "inferno", "% of column", 100.0),
            (axes[2], steep, "steepest |\u2207\u0394f| along the column",
             "magma", "Hz/mm", None)):
        top = hi or float(np.nanpercentile(data, 99))
        m = ax.imshow(np.ma.masked_invalid(data), extent=ext, origin="lower",
                      cmap=cm, vmin=0, vmax=top)
        for sl in (slabs["row"], slabs["col"]):
            U, V, D = slab_distance(php, sl.axis, geom.press_center)
            ax.contour(U, V, D, levels=[-sl.half, sl.half], colors=[sl.colour],
                       linewidths=1.3)
        box = project_hull(t1p, geom.press_corners_3d())
        ax.plot(box[:, 0], box[:, 1], color="white", lw=1.4)
        ax.set_xticks([]), ax.set_yticks([])
        _orientation_markers(ax, t1p)
        ax.set_title(title, fontsize=10)
        fig.colorbar(m, ax=ax, fraction=0.046, pad=0.02, label=unit)

    column_histogram(axes[3], phase, mag, geom, slabs)

    tilt = np.degrees(np.arccos(np.clip(abs(np.asarray(geom.normal, float) @ _S), -1, 1)))
    fig.suptitle(
        f"{label}   [ACPC plane, {tilt:.1f}\u00b0 off axial]\n"
        "The column is where the two REFOCUSING slabs cross. Panels 2-3 "
        "project ALONG it, "
        "so they show what the column meets anywhere through the head \u2014 "
        "not only where it crosses this one plane.", fontsize=10)
    out = Path(out_dir) / f"out_of_band_{Path(pfile).parent.name}_acpc.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    # ⚠️ Over the voxel's FOOTPRINT, not the centre pixel. A single-pixel
    # readout moved 31 % -> 24 % when the display axis was flipped, because
    # shape//2 lands on a different sample -- the number was an artefact of
    # the grid, not a measurement.
    uu = np.linspace(ext[0], ext[1], frac.shape[1])
    vv = np.linspace(ext[2], ext[3], frac.shape[0])
    UU, VV = np.meshgrid(uu, vv)
    foot = ((np.abs(UU) <= slabs["row"].half) & (np.abs(VV) <= slabs["col"].half)
            & np.isfinite(frac))
    at_vox = float(np.nanmean(frac[foot])) if foot.any() else float("nan")
    print(f"wrote {out.name}  column through the voxel is {at_vox:.0f}% "
          f"unsuppressed; steepest {np.nanmax(steep):.0f} Hz/mm")
    return out


def acpc_sagittal_slide(rows, out_dir, opts):
    """Two panels per series: the prescribed plane, and sagittal. No coronal.

    Sagittal is the view that shows the prescription's tilt and how far the
    columns run above and below the plane. Coronal adds nothing here: the col
    slab grazes it (13 mm drawn as 56 mm), so it is omitted rather than shown
    misleadingly.
    """
    fig, axes = plt.subplots(len(rows), 2, figsize=(9.6, 4.9 * len(rows)),
                             layout="constrained")
    axes = np.atleast_2d(axes)
    im = None
    for row, (label, study, pfile) in enumerate(rows):
        t1, phase, mag, geom = load(study, pfile)
        slabs = slabs_for(geom, pfile, opts)
        win = resolve_window(t1.data, None, None, None)
        cmap, norm = phase_cmap_norm(-PHASE_RANGE, PHASE_RANGE)
        st = slab_stats(phase, mag, geom, slabs)
        ud, vd = acpc_axes(geom)
        views = [("ACPC plane as prescribed", ud, vd,
                  [slabs["row"], slabs["col"]]),
                 ("sagittal", -_A, _S, None)]
        for col, (title, u, v, pair) in enumerate(views):
            ax = axes[row, col]
            t1p = sample_plane(t1, geom.press_center, u, v, FOV, FOV, PX, PX)
            php = sample_plane(phase, geom.press_center, u, v, FOV, FOV, PX, PX)
            magp = (sample_plane(mag, geom.press_center, u, v, FOV, FOV, PX, PX)
                    if mag else None)
            keep = (pair if pair is not None else
                    [sl for sl in (slabs["row"], slabs["col"], slabs["normal"])
                     if steep_enough(sl, u, v)])
            im = draw(ax, t1p, php, magp, geom, keep, win, cmap, norm)
            _orientation_markers(ax, t1p)
            if row == 0:
                ax.set_title(title, fontsize=11)
        axes[row, 0].set_ylabel(label, fontsize=9)
        axes[row, 0].axis("on")
        axes[row, 0].set_xticks([]), axes[row, 0].set_yticks([])
        axes[row, 0].text(
            0.02, 0.02, caption(geom, pfile, st, slabs, opts).replace("   ", "  "),
            transform=axes[row, 0].transAxes, fontsize=6.2, color="white",
            va="bottom", ha="left", linespacing=1.35,
            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=2))
    fig.suptitle(
        "Same prescribed plane, same slabs: MRSI and SVS differ only in box "
        f"size.\nSolid edges = refocusing slabs; dashed = excitation, whose "
        f"transition does not matter. Stop band {STOP_BAND_HZ:g} Hz.",
        fontsize=10)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01, label="Hz")
    out = Path(out_dir) / "out_of_band_acpc_sagittal.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out.name}")
    return out


def combined(rows, out_dir, opts):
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
        slabs = slabs_for(geom, pfile, opts)
        st = slab_stats(phase, mag, geom, slabs)
        for col, (title, u, v, pair) in enumerate(views_for(geom, slabs)):
            ax = axes[row, col]
            t1p = sample_plane(t1, geom.press_center, u, v, FOV, FOV, PX, PX)
            php = sample_plane(phase, geom.press_center, u, v, FOV, FOV, PX, PX)
            magp = (sample_plane(mag, geom.press_center, u, v, FOV, FOV, PX, PX)
                    if mag else None)
            im = draw(ax, t1p, php, magp, geom, pair, win, cmap, norm)
            _orientation_markers(ax, t1p)
            if row == 0:
                ax.set_title(title.split()[0], fontsize=11)
        # Short name on the spine; the numbers as text INSIDE the panel. As a
        # rotated multi-line ylabel they ran into the row above.
        axes[row, 0].set_ylabel(label, fontsize=9)
        axes[row, 0].axis("on")
        axes[row, 0].set_xticks([]), axes[row, 0].set_yticks([])
        axes[row, 0].text(
            0.02, 0.02, caption(geom, pfile, st, slabs, opts).replace("   ", "  "),
            transform=axes[row, 0].transAxes, fontsize=6.4, color="white",
            va="bottom", ha="left", linespacing=1.35,
            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=2))
    fig.suptitle(
        "The voxel is the intersection; the excited volume is three slabs.\n"
        "Solid = refocusing slabs (transition band at its computed width, "
        "often sub-mm).  Dashed = excitation, whose transition does not "
        f"matter.\nFigures are the fraction past the {STOP_BAND_HZ:g} Hz stop "
        "band, hence unsuppressed.", fontsize=11)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label="Hz")
    out = Path(out_dir) / "out_of_band_slide.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out.name}")
    return out


def main(argv):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", nargs="?", default=str(Path.home() / "Desktop/slides"))
    ap.add_argument("--pulse-exc-ms", type=float, default=None,
                    help="Excitation pulse duration (ms). Given, the transition "
                         "width is COMPUTED as k/(T*BW) rather than assumed. "
                         "Not in the P-file header -- 243 fields, none is a "
                         "pulse duration -- so it has to come from the sequence.")
    ap.add_argument("--pulse-ref-ms", type=float, default=None,
                    help="Refocusing pulse duration (ms). Its bandwidth differs "
                         "from the excitation's (12000 vs 8000 Hz here), so the "
                         "two give different transition widths.")
    ap.add_argument("--exc-axis", default="normal",
                    choices=["row", "col", "normal"],
                    help="Which axis the 90 deg excitation selects; the other "
                         "two are refocused. NOT in the header, so it is a "
                         "setting (default: normal).")
    ap.add_argument("--profile-k", type=float, default=PROFILE_K,
                    help="Constant in transition ~ k/T. k=1 is optimistic, so "
                         "the drawn bands are a lower bound on width.")
    ap.add_argument("--transition-frac", type=float, default=TRANSITION_FRAC,
                    help="Fallback fraction, used only when no pulse duration "
                         "is given.")
    ap.add_argument("--all", action="store_true",
                    help="Also write the prescription/scanner frames, the "
                         "legacy study and the combined slide.")
    a = ap.parse_args(argv[1:])
    opts = {"pulse_exc_ms": a.pulse_exc_ms, "pulse_ref_ms": a.pulse_ref_ms,
            "exc_axis": a.exc_axis, "profile_k": a.profile_k,
            "fallback": a.transition_frac}
    out_dir = Path(a.out_dir).expanduser()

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
    # The comparison that matters is MRSI against SVS on the SAME plane, so the
    # default is testcsi_test s5 and s9 in the ACPC frame. testcsi_legacy is
    # axial and has no SVS, and the other frames exist to answer other
    # questions; --all brings them back.
    pair = [r for r in rows if "testcsi_test" in r[0]]
    for label, study, pfile in pair:
        acpc_figure(label, study, pfile, out_dir, opts)
    acpc_sagittal_slide(pair, out_dir, opts)
    if a.all:
        for label, study, pfile in rows:
            figure_for(label, study, pfile, out_dir, opts)
            figure_for(label, study, pfile, out_dir, opts, frame="scanner")
            if (label, study, pfile) not in pair:
                acpc_figure(label, study, pfile, out_dir, opts)
        combined(rows, out_dir, opts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
