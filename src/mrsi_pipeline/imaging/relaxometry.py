"""R2* / T2* from a multi-echo GRE magnitude.

A voxelwise weighted log-linear fit, ``ln S(TE) = ln S0 - R2* TE``, with weights
S(TE)^2 (the variance of ln S scales as 1/S^2), over the echoes whose signal is
above a noise floor. Vectorised over the volume; about a second for 256x256x116x12.
"""

from __future__ import annotations

import numpy as np

#: R2* is clipped to this range (s^-1): above it the decay is gone by the second
#: echo and the fit is noise; below 0 is noise too.
R2S_MAX = 200.0


def noise_floor(mag: np.ndarray) -> float:
    """Background noise level from the corners of the first echo (outside the head)."""
    e0 = mag[..., 0]
    n = max(4, min(e0.shape[0], e0.shape[1]) // 10)
    corners = np.concatenate([e0[:n, :n].ravel(), e0[:n, -n:].ravel(),
                              e0[-n:, :n].ravel(), e0[-n:, -n:].ravel()])
    return float(np.median(corners) + 3 * corners.std())


def r2star(mag: np.ndarray, te_ms: np.ndarray, mask: np.ndarray | None = None,
           floor: float | None = None) -> np.ndarray:
    """R2* (s^-1) per voxel; NaN outside ``mask`` or with fewer than 3 usable echoes."""
    te = np.asarray(te_ms, float) / 1000.0
    floor = noise_floor(mag) if floor is None else floor
    s = np.clip(mag.astype(np.float64), 1e-6, None)
    use = mag > floor
    w = np.where(use, s ** 2, 0.0)
    y = np.log(s)
    sw = w.sum(-1)
    swt = (w * te).sum(-1)
    swy = (w * y).sum(-1)
    swtt = (w * te * te).sum(-1)
    swty = (w * te * y).sum(-1)
    den = sw * swtt - swt ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (sw * swty - swt * swy) / den
    r2s = -slope
    bad = (use.sum(-1) < 3) | ~np.isfinite(r2s)
    if mask is not None:
        bad |= ~mask
    r2s = np.clip(r2s, 0.0, R2S_MAX)
    r2s[bad] = np.nan
    return r2s.astype(np.float32)


def t2star_ms(r2s: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        t = 1000.0 / r2s
    t[~np.isfinite(t)] = np.nan
    return t.astype(np.float32)
