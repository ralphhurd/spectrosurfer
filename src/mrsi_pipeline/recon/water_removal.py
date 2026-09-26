"""Model-based residual-water removal (HSVD), for spectra with no water reference.

The single-voxel path can subtract water with its *acquired* unsuppressed
reference (:func:`mrsi_pipeline.svs.recon.pure_water_subtraction`). MRSI usually
has none -- there is no water-reference CSI -- so the residual water must be
modelled from the metabolite FID itself.

A one-sided FID makes the spectrum a Hilbert pair, so the residual water at the
carrier carries a **dispersive wing that falls off only as 1/delta-f**, reaching
into the metabolite band (myo-inositol, Glx, glucose at 3.4-4.0 ppm). LCModel
excludes the water *peak* (its fit window stops at 4.3 ppm) and its spline soaks
up the smooth part, but the sharp wing is left, and it scales with residual
amplitude -- worse the more water a suppression leaves.

HSVD (Hankel Singular Value Decomposition; Barkhuijsen 1987, Pijnappel 1992)
decomposes the early FID into a small set of damped complex exponentials, keeps
the ones **at the carrier** (``|frequency| < cutoff``), and subtracts their
*full complex* contribution -- absorptive base and dispersive wing together --
over the whole FID. Metabolites, which sit >100 Hz from the carrier, are left
untouched.

Pure numpy: SVD, an eigenvalue problem for the poles, and a least-squares fit for
the amplitudes. No new dependency, and per-voxel it is a fraction of a second.
"""

from __future__ import annotations

import numpy as np

#: HSVD model order -- how many damped exponentials the early FID is fit with.
#: A handful describe the water; the rest capture strong metabolites and are
#: discarded by the frequency filter. 32 is ample for a single water resonance
#: plus the metabolite lines that share the early FID.
DEFAULT_ORDER = 32

#: Keep components within this of the carrier (Hz) as "water". Water sits at the
#: carrier (measured +1.2 Hz here); the nearest metabolite that matters, the
#: 3.9 ppm creatine CH2, is ~100 Hz away, and myo-inositol (3.5 ppm) ~150 Hz, so
#: 50 Hz isolates water with a wide margin. Frequency, not linewidth: a broad
#: water component is a pole near 0 Hz with large damping, and is kept.
DEFAULT_CUTOFF_HZ = 50.0

#: Early-FID points used to estimate the poles. Water and metabolites are both
#: well inside this; more only adds noise-dominated tail to the Hankel matrix.
DEFAULT_NFIT = 1024

#: How the water components' amplitudes are estimated.
#:
#: * ``"joint"`` -- **the default.** Least squares over ALL the poles HSVD found,
#:   metabolites included, then keep the ones near water. Standard HSVD practice.
#: * ``"kept"`` -- least squares over the kept (near-water) poles only. The
#:   pre-2026-09-23 behaviour, kept to reproduce old runs. ⚠️ It over-subtracts:
#:   with no metabolite terms in the fit, real signal near the water (NAA's
#:   4.38 ppm CH, the ECC-induced +-40 Hz sidebands of the brick-wall reference)
#:   is projected onto the water basis and removed with it. Measured on
#:   troy_3t2 and testcsi35: the 4.2-4.4 ppm minimum after removal was
#:   -0.12 to -0.48 x NAA with ``kept``, noise level with ``joint``.
#:
#: Centring: the kept band is taken about the WATER's own frequency (the
#: amplitude-weighted centre of the poles within 25 Hz of the carrier), not
#: about 0 Hz, so a voxel whose water sits a few Hz off the carrier keeps a
#: symmetric band. ``kept`` retains the old carrier-centred band exactly.
DEFAULT_FIT = "joint"
_CENTRE_SEARCH_HZ = 25.0


def _hankel(x: np.ndarray, rows: int) -> np.ndarray:
    """``H[i, j] = x[i + j]``, shape ``(rows, len(x) - rows + 1)``."""
    cols = x.shape[-1] - rows + 1
    idx = np.arange(rows)[:, None] + np.arange(cols)[None, :]
    return x[idx]


def hsvd_water(
    fid: np.ndarray,
    sw: float,
    *,
    order: int = DEFAULT_ORDER,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    nfit: int = DEFAULT_NFIT,
    fit: str = DEFAULT_FIT,
) -> np.ndarray:
    """The residual-water estimate for one FID (complex, same length as ``fid``).

    Returns zeros if the model finds nothing at the carrier, so
    ``fid - hsvd_water(fid)`` is always well-defined. ``fit`` chooses how the
    water amplitudes are estimated -- see :data:`DEFAULT_FIT`.
    """
    if fit not in ("joint", "kept"):
        raise ValueError(f"unknown HSVD fit {fit!r} (expected 'joint' or 'kept')")
    fid = np.asarray(fid)
    n = fid.shape[-1]
    nfit = int(min(nfit, n))
    rows = nfit // 2
    if rows < 2 or nfit - rows < 2:
        return np.zeros_like(fid)

    x = fid[:nfit]
    H = _hankel(x, rows)
    # Signal subspace: the top `order` left singular vectors.
    u, _, _ = np.linalg.svd(H, full_matrices=False)
    k = int(min(order, u.shape[1] - 1))
    if k < 1:
        return np.zeros_like(fid)
    uk = u[:, :k]
    # Shift-invariance of the subspace gives the poles.
    top, bot = uk[:-1], uk[1:]
    z, *_ = np.linalg.lstsq(top, bot, rcond=None)
    poles = np.linalg.eigvals(z)

    dt = 1.0 / sw
    freq = np.angle(poles) / (2.0 * np.pi * dt)
    t = np.arange(n)[:, None]

    if fit == "kept":
        keep = (np.abs(freq) < cutoff_hz) & (np.abs(poles) <= 1.0)
        if not keep.any():
            return np.zeros_like(fid)
        # Amplitudes of the kept poles, by least squares over the FULL FID.
        vand = poles[keep][None, :] ** t
        amp, *_ = np.linalg.lstsq(vand, fid, rcond=None)
        return vand @ amp

    # "joint": every decaying pole in the model, metabolites included, so real
    # signal near the water has its own term and is not absorbed into it.
    stable = np.abs(poles) <= 1.0
    poles, freq = poles[stable], freq[stable]
    if poles.size == 0:
        return np.zeros_like(fid)
    vand = poles[None, :] ** t
    amp, *_ = np.linalg.lstsq(vand, fid, rcond=None)
    near = np.abs(freq) < min(_CENTRE_SEARCH_HZ, cutoff_hz)
    centre = 0.0
    if near.any():
        w = np.abs(amp[near])
        if w.sum() > 0:
            centre = float((freq[near] * w).sum() / w.sum())
    keep = np.abs(freq - centre) < cutoff_hz
    if not keep.any():
        return np.zeros_like(fid)
    return vand[:, keep] @ amp[keep]


def remove_water(
    fids: np.ndarray,
    sw: float,
    *,
    order: int = DEFAULT_ORDER,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    nfit: int = DEFAULT_NFIT,
    fit: str = DEFAULT_FIT,
) -> np.ndarray:
    """Subtract the HSVD water estimate from each FID in ``fids``.

    ``fids`` is ``(..., n_points)``; any leading shape is preserved. A voxel the
    model cannot fit (degenerate SVD, all-zero FID) is returned unchanged rather
    than failing the run -- water removal is a cleanup, not a gate.
    """
    fids = np.asarray(fids)
    if fids.ndim == 1:
        return fids - hsvd_water(fids, sw, order=order, cutoff_hz=cutoff_hz,
                                 nfit=nfit, fit=fit)

    flat = fids.reshape(-1, fids.shape[-1])
    out = np.empty_like(flat)
    for i, fid in enumerate(flat):
        try:
            out[i] = fid - hsvd_water(fid, sw, order=order,
                                      cutoff_hz=cutoff_hz, nfit=nfit, fit=fit)
        except np.linalg.LinAlgError:
            out[i] = fid
    return out.reshape(fids.shape)
