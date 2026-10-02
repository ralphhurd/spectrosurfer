"""Quantitative susceptibility mapping from a multi-echo GRE (numpy/scipy only).

Pipeline (RH chose in-house over an external toolbox, 2026-10-02):

1. **Field** from the phase change between consecutive echoes, magnitude-weighted
   and summed over echo pairs, ``f = angle(sum c_{e+1} conj(c_e)) / (2 pi dTE)``.
   With dTE = 3.09 ms only fields beyond +-162 Hz alias; inside the brain they don't
   (99 % within +-110 Hz), and wrap-prone voxels leave the mask.
2. **Background removal**: V-SHARP (Li et al. 2011), spherical-mean-value kernels
   from 12 mm down to the voxel size, each voxel taking the largest kernel that fits
   inside the brain mask, deconvolved with the largest kernel (threshold 0.05).
3. **Dipole inversion**: LSQR on the magnitude-weighted dipole convolution, early
   stopped (the regularisation), as the first stage of iLSQR (Li et al. 2015).
   It shrinks sources by about 30 % (see :func:`dipole_inversion`): good for
   comparing regions and subjects here, not for absolute ppb against other tools.
4. **Reference**: the mean over the lateral ventricles is set to 0 (RH).

Units: the local field in Hz over gamma*B0 gives ppm; reported in ppb.

The sign convention is the scanner's phase sign. :data:`PHASE_SIGN` was fixed on
testcsi30 so that the globus pallidus (iron, paramagnetic) comes out positive and
white matter (myelin, diamagnetic) negative relative to CSF.
"""

from __future__ import annotations

import numpy as np

GAMMA_MHZ_PER_T = 42.577478
#: Scanner phase sign. -1 for these GE data: with +1 the pallidus came out
#: -107 ppb, putamen -76, caudate -39 and WM +10 on testcsi30 -- the right order and
#: size but inverted (iron is paramagnetic, WM myelin diamagnetic). With -1:
#: pallidus +107, putamen +76, caudate +39, thalamus +19, WM -10, cortex +5 ppb.
PHASE_SIGN = -1.0


def _kspace(shape, voxel_mm):
    """Spatial-frequency grids (cycles/mm) for an FFT of ``shape``."""
    return np.meshgrid(*[np.fft.fftfreq(n, d) for n, d in zip(shape, voxel_mm)], indexing="ij")


#: Consecutive-echo phase beyond this (rad) is treated as wrap-prone and dropped
#: from the QSM mask (0.7 % of brain voxels on testcsi30, at the sinus edges).
WRAP_GUARD_RAD = 2.5


def total_field_hz(cplx: np.ndarray, te_ms, voxel_mm, mask: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Total field (Hz) from consecutive-echo phase differences, and the voxels kept.

    No spatial unwrapping: with dTE = 3.09 ms the field aliases only beyond
    +-162 Hz, while 99 % of brain voxels on testcsi30 lie within +-110 Hz.
    Wrap-prone voxels (|phase| > :data:`WRAP_GUARD_RAD`) leave the mask instead.
    (A Laplacian unwrap combined with the wrapped phase was tried first and threw
    whole-2pi offsets of +-11 kHz; don't reintroduce it without checking.)
    """
    te = np.asarray(te_ms, float) / 1000.0
    dte = float(np.median(np.diff(te)))
    acc = np.zeros(cplx.shape[:3], np.complex128)
    for e in range(cplx.shape[-1] - 1):
        acc += cplx[..., e + 1] * np.conj(cplx[..., e])
    phase = np.angle(acc)
    keep = mask & (np.abs(phase) < WRAP_GUARD_RAD)
    field = PHASE_SIGN * phase / (2 * np.pi * dte)
    return np.where(keep, field, 0.0), keep


def _sphere_kernel_ft(shape, voxel_mm, radius_mm):
    """FT of a normalised sphere (spherical mean value) centred at the origin."""
    grids = np.meshgrid(*[np.fft.fftfreq(n, 1.0 / n) * d for n, d in zip(shape, voxel_mm)],
                        indexing="ij")
    r2 = sum(g ** 2 for g in grids)
    sph = (r2 <= radius_mm ** 2).astype(np.float64)
    sph /= sph.sum()
    return np.real(np.fft.fftn(sph))


def _erode(mask: np.ndarray, voxel_mm, radius_mm: float) -> np.ndarray:
    from scipy import ndimage
    r = [max(1, int(round(radius_mm / v))) for v in voxel_mm]
    zz, yy, xx = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    ball = (zz * voxel_mm[0]) ** 2 + (yy * voxel_mm[1]) ** 2 + (xx * voxel_mm[2]) ** 2 <= radius_mm ** 2
    return ndimage.binary_erosion(mask, structure=ball)


def vsharp(field: np.ndarray, mask: np.ndarray, voxel_mm, radii_mm=None,
           threshold: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """V-SHARP background removal. Returns (local field, mask it is valid in)."""
    if radii_mm is None:
        vmin = float(min(voxel_mm))
        radii_mm = [r for r in (12, 10, 8, 6, 4, 3, 2) if r >= vmin] + [max(vmin, 1.0)]
    radii_mm = sorted(set(radii_mm), reverse=True)
    F = np.fft.fftn(field)
    hp = np.zeros_like(field)
    done = np.zeros(field.shape, bool)
    s_big = None
    final_mask = None
    for i, r in enumerate(radii_mm):
        s = _sphere_kernel_ft(field.shape, voxel_mm, r)
        if i == 0:
            s_big = s
        m = _erode(mask, voxel_mm, r)
        filt = np.real(np.fft.ifftn((1 - s) * F))
        new = m & ~done
        hp[new] = filt[new]
        done |= m
        final_mask = m if final_mask is None else (final_mask | m)
    den = 1 - s_big
    inv = np.where(np.abs(den) > threshold, 1.0 / np.where(den == 0, 1, den), 0.0)
    local = np.real(np.fft.ifftn(inv * np.fft.fftn(hp)))
    return np.where(final_mask, local, 0.0), final_mask


def dipole_kernel(shape, voxel_mm, b0_dir) -> np.ndarray:
    """D(k) = 1/3 - (k . b)^2 / |k|^2, with b the B0 direction in voxel axes."""
    k = _kspace(shape, voxel_mm)
    b = np.asarray(b0_dir, float) / np.linalg.norm(b0_dir)
    kb = sum(kk * bb for kk, bb in zip(k, b))
    k2 = sum(kk ** 2 for kk in k)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = 1.0 / 3.0 - kb ** 2 / k2
    d[0, 0, 0] = 0.0
    return d


def b0_direction_voxel(affine: np.ndarray) -> np.ndarray:
    """Scanner B0 (RAS +z, head-foot) expressed in the image's voxel axes."""
    rot = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    return rot.T @ np.array([0.0, 0.0, 1.0])


def dipole_inversion(local_hz: np.ndarray, mask: np.ndarray, weight: np.ndarray,
                     voxel_mm, b0_dir, b0_t: float, iters: int = 30) -> np.ndarray:
    """Susceptibility (ppb): LSQR on W D chi = W f, early stopped."""
    from scipy.sparse.linalg import LinearOperator, lsqr

    shape = local_hz.shape
    n = int(np.prod(shape))
    d = dipole_kernel(shape, voxel_mm, b0_dir)
    f_ppb = local_hz / (GAMMA_MHZ_PER_T * b0_t) * 1e3     # Hz -> ppb of the field
    w = np.where(mask, weight, 0.0)

    # ⚠️ The unknowns are NOT restricted to the mask, deliberately. Tested 2026-10-02:
    # * restricted (chi = M x): a 100 ppb test sphere recovers 96 ppb, but on
    #   testcsi30 residual background near the brain edge became ~30 ppb of
    #   front-back shading and the caudate read -6 ppb (expected about +50);
    # * free (this): smooth, physiologically ordered on testcsi30 (pallidus 107 >
    #   putamen 76 > caudate 39 > thalamus 19 > WM -10 ppb), but early-stopped LSQR
    #   shrinks sources ~30 % (the sphere recovers ~70 ppb); any exterior shell
    #   gives the same 70 %.
    # So these values compare regions and subjects within this pipeline; they are
    # ~30 % below toolbox QSM in absolute ppb.
    def mv(x):
        return (w * np.real(np.fft.ifftn(d * np.fft.fftn(x.reshape(shape))))).ravel()

    def rmv(y):
        return np.real(np.fft.ifftn(d * np.fft.fftn(w * y.reshape(shape)))).ravel()

    op = LinearOperator((n, n), matvec=mv, rmatvec=rmv, dtype=np.float64)
    chi = lsqr(op, (w * f_ppb).ravel(), iter_lim=iters, atol=1e-6, btol=1e-6)[0]
    return np.where(mask, chi.reshape(shape), np.nan).astype(np.float32)


def reference(chi: np.ndarray, ref_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Subtract the mean over ``ref_mask`` (lateral-ventricle CSF)."""
    vals = chi[ref_mask & np.isfinite(chi)]
    offset = float(np.mean(vals)) if vals.size else 0.0
    return (chi - offset).astype(np.float32), offset


def qsm(cplx: np.ndarray, mag: np.ndarray, te_ms, affine: np.ndarray, mask: np.ndarray,
        b0_t: float, ref_mask: np.ndarray | None = None, iters: int = 30):
    """Full pipeline. Returns (chi_ppb, local_field_hz, total_field_hz, qsm_mask, ref_offset)."""
    voxel = np.linalg.norm(affine[:3, :3], axis=0)
    total, keep = total_field_hz(cplx, te_ms, voxel, mask)
    local, m = vsharp(total, keep, voxel)
    wmag = np.sqrt(np.mean(mag.astype(np.float64) ** 2, axis=-1))
    wmag = wmag / (np.percentile(wmag[m], 99) if m.any() else 1.0)
    chi = dipole_inversion(local, m, np.clip(wmag, 0, 1), voxel, b0_direction_voxel(affine),
                           b0_t, iters=iters)
    offset = 0.0
    if ref_mask is not None:
        chi, offset = reference(chi, ref_mask & m)
    return chi, local.astype(np.float32), total.astype(np.float32), m, offset
