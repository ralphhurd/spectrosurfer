"""Susceptibility-weighted imaging from one echo of a multi-echo GRE, and the
in-box dark-spot measure cpb-mrs uses.

SWI (Haacke 2004): the phase at the echo nearest 20 ms is high-pass filtered by
homodyne division by a low-passed copy (2-D Hanning window, 32x32, per slice), the
paramagnetic side of that phase builds a mask ``(1 - |phi|/pi)`` (1 elsewhere),
and SWI = magnitude * mask^4. Veins and microbleeds go dark. The minimum-intensity
projection over 8 mm slabs is for figures.
"""

from __future__ import annotations

import numpy as np

from .qsm import PHASE_SIGN


def _hanning_lowpass(c: np.ndarray, size: int = 32) -> np.ndarray:
    nx, ny = c.shape[:2]
    wx = np.zeros(nx)
    wy = np.zeros(ny)
    hx, hy = np.hanning(size), np.hanning(size)
    wx[:size // 2], wx[-(size // 2):] = hx[size // 2:], hx[:size // 2]
    wy[:size // 2], wy[-(size // 2):] = hy[size // 2:], hy[:size // 2]
    win = np.outer(wx, wy)[..., None]
    return np.fft.ifft2(np.fft.fft2(c, axes=(0, 1)) * win, axes=(0, 1))


def swi(cplx_echo: np.ndarray, mag_echo: np.ndarray, power: int = 4) -> np.ndarray:
    """SWI magnitude for one echo (same grid)."""
    hp = np.angle(cplx_echo * np.conj(_hanning_lowpass(cplx_echo)))
    para = PHASE_SIGN * hp            # paramagnetic (veins) on the positive side
    mask = np.where(para > 0, 1.0 - np.clip(para, 0, np.pi) / np.pi, 1.0)
    return (mag_echo * mask ** power).astype(np.float32)


def echo_for_swi(te_ms, target_ms: float = 20.0) -> int:
    return int(np.argmin(np.abs(np.asarray(te_ms, float) - target_ms)))


def minip(vol: np.ndarray, slab_slices: int) -> np.ndarray:
    """Sliding minimum-intensity projection along the slice axis."""
    from scipy.ndimage import minimum_filter1d
    return minimum_filter1d(vol, size=max(1, int(slab_slices)), axis=2).astype(np.float32)


def dark_spots(values: np.ndarray, shape: tuple[int, int, int], sample_mm: float,
               z: float = 2.5) -> dict:
    """cpb-mrs's in-box SWI dark-spot measure on a box lattice of ``values``.

    Dark = below median - z * 1.4826 * MAD of that box; clusters are 6-connected
    components of dark samples on the (nx, ny, nz) lattice (scipy default), all
    sizes counted.
    """
    from scipy import ndimage

    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if ok.sum() < 10:
        return dict(swi_dark_fraction=np.nan, swi_dark_volume_mm3=np.nan,
                    swi_largest_cluster_mm3=np.nan, swi_n_clusters=np.nan)
    med = np.median(v[ok])
    mad = 1.4826 * np.median(np.abs(v[ok] - med))
    dark = ok & (v < med - z * mad)
    lab, n = ndimage.label(dark.reshape(shape))
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
    vox = sample_mm ** 3
    return dict(swi_dark_fraction=float(dark.sum() / ok.sum()),
                swi_dark_volume_mm3=float(dark.sum() * vox),
                swi_largest_cluster_mm3=float(sizes.max() * vox) if n else 0.0,
                swi_n_clusters=int(n))
