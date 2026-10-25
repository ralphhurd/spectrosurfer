"""Coil-space nulling of an early, out-of-band artefact (RH, 2026-10-24).

testcsi52's two MRSI scans (legacy 14 x 14 axial slab) carry a large signal in
the first ~20 ms inside the PRESS box: off-resonance water 0.5-1.1 ppm upfield of
water (4.1 and 3.5 ppm), outside the CHESS band. It reaches the receive channels
with a different coil profile from the box's own tissue (per-coil correlation
r ~ 0.09; overlap of the two coil vectors ~0.5), and in every channel -- so
dropping channels (``--exclude-coils``) cut it only ~3x.

Per acquired-grid voxel, the channels' first ``window_ms`` of data form a
``(coils, samples)`` matrix. Where its leading singular value exceeds
``threshold`` x that of the same-length END of the FID (noise only), AND its coil
vector ``u`` differs from the tissue's -- the leading coil vector of a later window
(``tissue_ms``, default 30-150 ms), overlap ``|u^H u_tissue| < max_overlap`` --
that component is taken as the artefact's, and every channel's
WHOLE FID is projected onto its complement, ``Y <- (I - u u^H) Y``, before the
usual combination. (Without the overlap test a strong, clean voxel would lose its
own tissue: its early component IS the tissue.) The tissue keeps the part of its own coil profile orthogonal
to ``u``; measured on testcsi52 the combined box signal kept MORE tissue (1.3x:
the first-point combination weights stop following the artefact) with the
artefact's 4.1 / 3.5 ppm peaks ~20x lower.

Only voxels inside the PRESS box are considered (RH): outside it the early
component is scalp lipid, which this was not designed or validated for. In a
clean acquisition (testcsi53) no in-box voxel clears the threshold (leading
singular value 1.2-1.9 x noise), so the step leaves it untouched.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class NullSettings:
    #: Leading early singular value / noise singular value needed to null a voxel.
    threshold: float = 5.0
    #: Early window (ms) that defines the artefact's coil vector.
    window_ms: float = 10.0
    #: Components removed where the threshold is met (each must clear it).
    rank: int = 1
    #: Window (ms) whose leading coil vector stands for the tissue's.
    tissue_ms: tuple[float, float] = (30.0, 150.0)
    #: Null only where the early vector's overlap with the tissue vector is below this
    #: (testcsi52's artefact voxels: median 0.5).
    max_overlap: float = 0.8


def null_early_component(images: np.ndarray, mask: np.ndarray, spectral_width: float,
                         settings: NullSettings = NullSettings()) -> tuple[np.ndarray, dict]:
    """``images`` ``(coils, nx, ny, t)`` with the early component projected out of
    every in-``mask`` voxel that clears the threshold; and a record of what was done."""
    images = np.asarray(images)
    n_coils, nx, ny, n_t = images.shape
    w = max(int(round(settings.window_ms * 1e-3 * spectral_width)), 2)
    if 2 * w > n_t:
        raise ValueError(f"window {settings.window_ms} ms is longer than half the FID")
    t0, t1 = (int(round(v * 1e-3 * spectral_width)) for v in settings.tissue_ms)
    if not 0 <= t0 < t1 <= n_t:
        raise ValueError(f"tissue window {settings.tissue_ms} ms is outside the FID")
    out = images.copy()
    nulled, skipped, ratios = [], [], []
    for x, y in np.argwhere(mask):
        Y = images[:, x, y, :].astype(np.complex128)
        U, s, _ = np.linalg.svd(Y[:, :w], full_matrices=False)
        noise = float(np.linalg.svd(Y[:, -w:], compute_uv=False)[0])
        r = s[:settings.rank] / noise if noise > 0 else np.zeros(settings.rank)
        ratios.append(float(r[0]))
        k = int(np.sum(r > settings.threshold))
        if k == 0:
            continue
        u_tissue = np.linalg.svd(Y[:, t0:t1], full_matrices=False)[0][:, 0]
        overlap = float(np.abs(U[:, 0].conj() @ u_tissue))
        if overlap >= settings.max_overlap:
            skipped.append([int(x), int(y), round(float(r[0]), 2), round(overlap, 2)])
            continue
        Uk = U[:, :k]
        out[:, x, y, :] = (Y - Uk @ (Uk.conj().T @ Y)).astype(images.dtype)
        nulled.append([int(x), int(y), round(float(r[0]), 2), k, round(overlap, 2)])
    info = dict(settings=asdict(settings), region="PRESS box", window_samples=w,
                voxels_in_region=int(mask.sum()), voxels_nulled=len(nulled),
                nulled=nulled, skipped_tissue_like=skipped,
                early_over_noise_median=round(float(np.median(ratios)), 2) if ratios else None)
    return out, info
