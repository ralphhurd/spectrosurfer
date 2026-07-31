"""The k-space Fermi filter, in the form the lab's recon actually applies.

The MATLAB computes each axis' weight as::

    fermi_weight = 1 ./ (1 + exp(f - cutoff) / kt)

which divides by ``kt`` **outside** the exponential. A standard Fermi filter is
``1 / (1 + exp((f - cutoff) / kt))``. The difference is not cosmetic — it is a
sharper transition, flatter in the centre and much harder at the edge:

===========  =====  =====  ==========  =====  =====
|k| index        0      2   4 (cutoff)      6     8
===========  =====  =====  ==========  =====  =====
as written   0.991  0.937       0.667  0.213  0.035
standard     0.881  0.731       0.500  0.269  0.119
===========  =====  =====  ==========  =====  =====

This is a bug, but it is the filter **every existing study was reconned with**,
so reproducing a legacy result requires it. Both forms therefore ship, selected
by ``legacy=``.

**The corrected form is the default.** Measured on the full 9x9 grid of
`testcsi53`, correcting it costs nothing and gains sub-voxels: 72 % pass the
`<7` denominator gate versus 64 % for the as-written form, at identical median
CRLB (5 %SD), S/N (10) and linewidth (0.048 ppm). The gain is at the grid edge,
where the buggy roll-off discards real signal; at the centre voxel — dominated
by low k, where both weightings are ~1 — the two are indistinguishable.

Pass ``legacy=True`` to reproduce a prior analysis. That is the uncommon case,
so it is the one that has to be asked for.

Per ``docs/recon-plan.md`` §3.4 the filter itself defaults **off**: it costs a
factor of ~3.7 in effective independent samples for the combined path.
"""

from __future__ import annotations

import numpy as np

#: MATLAB defaults: cutoff at a quarter of the matrix, transition width 2.
DEFAULT_CUTOFF_FRACTION = 0.25
DEFAULT_KT = 2.0


def fermi_axis(
    n: int,
    *,
    cutoff: float | None = None,
    kt: float = DEFAULT_KT,
    legacy: bool = False,
) -> np.ndarray:
    """Fermi weights along one k-space axis of length ``n``.

    Distance is measured from ``n/2 + 1`` in MATLAB's 1-based indexing, which is
    index ``n/2`` here.
    """
    if cutoff is None:
        cutoff = n * DEFAULT_CUTOFF_FRACTION
    distance = np.abs(np.arange(n) - n / 2.0)
    if legacy:
        return 1.0 / (1.0 + np.exp(distance - cutoff) / kt)
    return 1.0 / (1.0 + np.exp((distance - cutoff) / kt))


def fermi_weights(
    shape: tuple[int, int],
    *,
    cutoff: float | None = None,
    kt: float = DEFAULT_KT,
    legacy: bool = False,
) -> np.ndarray:
    """Separable 2-D Fermi weights, ``w[kx, ky] = w_x[kx] * w_y[ky]``."""
    nx, ny = shape
    wx = fermi_axis(nx, cutoff=cutoff, kt=kt, legacy=legacy)
    wy = fermi_axis(ny, cutoff=cutoff, kt=kt, legacy=legacy)
    return np.outer(wx, wy)


def apply_fermi(
    kspace: np.ndarray,
    *,
    cutoff: float | None = None,
    kt: float = DEFAULT_KT,
    legacy: bool = False,
) -> np.ndarray:
    """Weight ``(nx, ny, t)`` k-space by the Fermi filter."""
    if kspace.ndim != 3:
        raise ValueError(f"expected (nx, ny, t) k-space; got {kspace.shape}")
    weights = fermi_weights(kspace.shape[:2], cutoff=cutoff, kt=kt, legacy=legacy)
    return kspace * weights[:, :, None].astype(kspace.dtype)
