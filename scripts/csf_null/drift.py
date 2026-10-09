"""Was the CSF-null narrowing frequency or shim drift between the runs?

Both sessions acquired the default run first and the CSF-null run second, so
anything that drifts with time shows up in both. Measured from the raw data:

1. **Header**: acquisition time, TR and the prescan centre frequency
   (``ps_mps_freq``) of each run. A changed centre frequency means a new
   prescan between the runs.
2. **Between runs, global**: the water offset from the carrier at the k-space
   centre encode. With the same prescan, its change is the drift between the
   two moments the centre was sampled.
3. **Within a run**: the water frequency of the central encodes against
   acquisition order (frames are stored, and assumed acquired, in raster order:
   ky outer). ⚠️ An encode's apparent frequency also depends on the spatial
   field pattern it weights, so only the time-linear part is read as drift.
4. **Between runs, spatial**: per-sub-voxel water-frequency maps (pre-ECC, no
   ECC anywhere): the mean shift, a fitted plane (a shim change), and how the
   change relates to CSF fraction and to the paired linewidth change.

    uv run --extra imaging python drift.py troy_9_18
"""
import numpy as np
from scipy import stats

from _common import fractions_of, session_from_argv, subvoxel_fits, usable

from mrsi_pipeline.imaging.discover import pfile_acquired
from mrsi_pipeline.imaging.pfile import _read_header, read_mrsi_geometry
from mrsi_pipeline.recon.pfile_data import read_layout

EARLY = (2, 200)          # FID points used for the water frequency (0.4-40 ms)


def header(pfile):
    h = _read_header(pfile)
    return dict(acquired=pfile_acquired(pfile), tr_ms=float(h.rhi_tr) / 1e3,
                freq_hz=float(h.rhr_rh_ps_mps_freq) / 10.0)


def frames(pfile, layout):
    """Coil-combined raw frames (frames, points), file order, padding dropped."""
    nfr, npt = layout.acquired_frames, layout.points
    out = np.zeros((nfr, npt), complex)
    raw_all = []
    for c in range(layout.n_coils):
        start = layout.offset + c * layout.bytes_per_coil + npt * 8
        raw = np.fromfile(pfile, dtype="<i4", count=nfr * npt * 2, offset=start)
        raw_all.append((raw[0::2] + 1j * raw[1::2]).reshape(nfr, npt))
    raw_all = np.array(raw_all)
    centre = np.abs(raw_all[:, :, 0]).sum(0).argmax()        # the k-space centre frame
    w = np.conj(raw_all[:, centre, EARLY[0]])                 # phase-align + |s| weight
    out = np.einsum("c,cft->ft", w, raw_all)
    return out, centre


def water_freq(fid, sw):
    a, b = EARLY
    z = np.sum(fid[..., a + 1:b] * np.conj(fid[..., a:b - 1]), axis=-1)
    return np.angle(z) * sw / (2 * np.pi)


def freq_map(pfile):
    from mrsi_pipeline.recon.recon import reconstruct
    r = reconstruct(pfile)                     # Fermi default, no ECC at all
    return water_freq(r.fids(), r.layout.spectral_width)


name, s = session_from_argv()
csf = fractions_of(name, "csf")
print(f"{name}: {s.note}")
info, fmaps = {}, {}
for run, stem in (("default", s.default), ("null", s.null)):
    p = s.data / f"{stem}.7"
    lay = read_layout(p)
    hd = header(p)
    f, centre = frames(p, lay)
    fr = water_freq(f, lay.spectral_width)
    amp = np.abs(f[:, EARLY[0]])
    nx, ny = lay.matrix
    t_s = np.arange(len(fr)) * hd["tr_ms"] / 1e3
    # Central encodes only: |kx|,|ky| <= 2 around the centre frame's position.
    cx, cy = centre % nx, centre // nx
    idx = np.array([i for i in range(len(fr))
                    if abs(i % nx - cx) <= 2 and abs(i // nx - cy) <= 2])
    fit = stats.linregress(t_s[idx], fr[idx])
    # ky rows: the frequency of each row's strongest encode, against time.
    rows = [(t_s[r * nx + np.argmax(amp[r * nx:(r + 1) * nx])],
             fr[r * nx + np.argmax(amp[r * nx:(r + 1) * nx])]) for r in range(ny)]
    info[run] = dict(hd, centre_offset=fr[centre], centre_t=t_s[centre], drift=fit,
                     dur_min=t_s[-1] / 60, rows=rows)
    fmaps[run] = freq_map(p)
    print(f"  {run:7s} {stem}: acquired {hd['acquired']:%H:%M}, TR {hd['tr_ms']:.0f} ms, "
          f"{t_s[-1] / 60:.1f} min; prescan {hd['freq_hz'] / 1e6:.6f} MHz; "
          f"water at k-centre {fr[centre]:+.2f} Hz from carrier (t {t_s[centre] / 60:.1f} min)")
    print(f"           central-encode water vs time: {fit.slope * 60:+.3f} Hz/min "
          f"(± {fit.stderr * 60:.3f}; {fit.slope * t_s[-1]:+.2f} Hz over the run)")

d, n = info["default"], info["null"]
gap = (n["acquired"] - d["acquired"]).total_seconds() / 60
print(f"  between runs: {gap:.0f} min apart (header minutes); prescan frequency "
      f"{n['freq_hz'] - d['freq_hz']:+.1f} Hz; k-centre water "
      f"{n['centre_offset'] - d['centre_offset']:+.2f} Hz")
print(f"  absolute water drift (prescan + offset): "
      f"{(n['freq_hz'] + n['centre_offset']) - (d['freq_hz'] + d['centre_offset']):+.2f} Hz")

# Spatial: per-sub-voxel water frequency, CSF-null minus default.
dm = fmaps["null"] - fmaps["default"]
g = read_mrsi_geometry(s.data / f"{s.default}.7")
nc, nr = g.analyzed_shape()
yy, xx = np.mgrid[:nr, :nc]
A = np.c_[np.ones(dm.size), xx.ravel(), yy.ravel()]
coef, *_ = np.linalg.lstsq(A, dm, rcond=None)
resid = dm - A @ coef
mm = 160.0 / 32                                  # zero-filled sub-voxel, mm
print(f"  water-frequency map change (all {dm.size} sub-voxels): mean {dm.mean():+.2f} Hz, "
      f"SD {dm.std():.2f}; plane: x {coef[1] / mm * 10:+.3f}, y {coef[2] / mm * 10:+.3f} Hz/cm, "
      f"residual SD {resid.std():.2f} Hz")
print(f"  default map SD {fmaps['default'].std():.2f} Hz, null {fmaps['null'].std():.2f} Hz")
if csf is None:
    raise SystemExit("no CSF fractions under CSF_NULL_WORK: run refit.py for this "
                     "session first (or point CSF_NULL_WORK at its work directory)")
r_csf = stats.pearsonr(csf, dm)
print(f"  change vs CSF fraction: r {r_csf.statistic:+.2f} "
      f"(slope {stats.linregress(csf, dm).slope:+.2f} Hz per unit CSF)")
# Local field gradient (dephasing within a sub-voxel), and its change.
def grad_mag(f):
    m = f.reshape(nr, nc)
    gy, gx = np.gradient(m)
    return np.hypot(gx, gy).ravel()
dg = grad_mag(fmaps["null"]) - grad_mag(fmaps["default"])
for ecc in ("off", "on"):
    try:
        a, b = subvoxel_fits(name, "default", ecc), subvoxel_fits(name, "null", ecc)
    except FileNotFoundError:
        continue
    ks = np.array([k for k in a if k in b and usable(a[k]) and usable(b[k])])
    dfw = np.array([b[k]["fwhm_hz"] - a[k]["fwhm_hz"] for k in ks])
    i = ks - 1
    r1 = stats.pearsonr(dg[i], dfw).statistic
    # partial: linewidth change vs gradient change, controlling for CSF
    X = np.c_[np.ones(len(i)), csf[i]]
    rx = dg[i] - X @ np.linalg.lstsq(X, dg[i], rcond=None)[0]
    ry = dfw - X @ np.linalg.lstsq(X, dfw, rcond=None)[0]
    print(f"  ECC {ecc}: FWHM change vs local field-gradient change r {r1:+.2f}, "
          f"partial on CSF {np.corrcoef(rx, ry)[0, 1]:+.2f}; vs |freq change| r "
          f"{stats.pearsonr(np.abs(resid[i]), dfw).statistic:+.2f}")
