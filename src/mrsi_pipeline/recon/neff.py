"""Measure how many *independent* samples a set of sub-voxels really provides.

Averaging N sub-voxels improves SNR by √N only if their noise is independent.
Recon sub-voxels are not: zero-filling interpolates them from a coarser acquired
grid, so neighbours share noise.

The pipeline has so far *estimated* the shortfall geometrically::

    N_independent = effective_voxels / interp_factor²

with ``interp_factor = zerofill / matrix``. That is the right model for the
legacy CSV path, where nothing else acted on the noise — but it is a fixed
property of the acquisition geometry, blind to what the recon did afterwards.
Post-zerofill ECC, for one, roughly doubles the independent count (measured
N_eff at 9×9: 22.6 without, 48.8 with), so the geometric estimate understates it
by about 1.5x on a reconned study.

On the recon path there is no need to assume. The **spatial noise covariance**
can be read straight off the signal-free tail of the FIDs, and any weighted
combination's effective count follows::

    N_eff = (Σw)² · σ̄² / (wᵀ C w)

which reduces to ``Σw)²/Σw²`` — the familiar Kish effective sample size — when
the noise is uncorrelated. Using the same weights the ROI aggregation uses means
the number describes *that* ROI, not a generic block.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Start of the signal-free stretch (ms). By 500 ms a TE30 sLASER FID at these
#: linewidths holds essentially no metabolite signal — §2.4a puts ~0.03% of
#: signal energy past 200 ms — so what remains is noise.
DEFAULT_TAIL_START_MS = 500.0


@dataclass
class SpatialNoise:
    """Measured noise covariance between sub-voxels, in raster order."""

    covariance: np.ndarray  # (n_voxels, n_voxels), Hermitian
    n_samples: int

    @property
    def n_voxels(self) -> int:
        return self.covariance.shape[0]

    @property
    def variance(self) -> np.ndarray:
        """Per-sub-voxel noise variance."""
        return np.abs(np.diag(self.covariance))

    @property
    def correlation(self) -> np.ndarray:
        d = np.sqrt(self.variance)
        d = np.where(d > 0, d, 1.0)
        return self.covariance / np.outer(d, d)

    def effective_n(self, weights: np.ndarray | None = None) -> float:
        """Independent-sample count for a weighted average of these sub-voxels.

        ``weights`` defaults to uniform. Returns ``NaN`` if the weights select
        nothing, and is clamped to ``[1, n]`` — a combination cannot be worth
        less than one sample, nor more than the number of sub-voxels in it.
        """
        n = self.n_voxels
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (n,):
            raise ValueError(f"expected {n} weights; got {w.shape}")
        total = w.sum()
        if total <= 0:
            return float("nan")

        combined = float(np.abs(w @ self.covariance @ w))
        if combined <= 0:
            return float("nan")
        mean_variance = float((w @ self.variance) / total)
        return float(np.clip(total**2 * mean_variance / combined, 1.0, n))

    def subset(self, index: np.ndarray) -> "SpatialNoise":
        """Restrict to a subset of sub-voxels, keeping their cross-terms."""
        index = np.asarray(index)
        return SpatialNoise(
            covariance=self.covariance[np.ix_(index, index)],
            n_samples=self.n_samples,
        )


def spatial_noise(
    fids: np.ndarray,
    sw: float,
    *,
    tail_start_ms: float = DEFAULT_TAIL_START_MS,
) -> SpatialNoise:
    """Measure the inter-sub-voxel noise covariance from the FID tail.

    ``fids`` is ``(n_voxels, n_points)`` in raster order — what
    :meth:`mrsi_pipeline.recon.recon.ReconResult.fids` returns, so the covariance
    is indexed the same way as ``mask_value``.
    """
    fids = np.asarray(fids)
    if fids.ndim != 2:
        raise ValueError(f"expected (n_voxels, n_points); got {fids.shape}")

    n_points = fids.shape[1]
    start = int(round(tail_start_ms * sw / 1000.0))
    if start >= n_points:
        raise ValueError(
            f"tail starts at {tail_start_ms} ms but the FID is only "
            f"{1000.0 * n_points / sw:.0f} ms long"
        )
    tail = fids[:, start:]
    tail = tail - tail.mean(axis=1, keepdims=True)
    covariance = (tail @ tail.conj().T) / tail.shape[1]
    return SpatialNoise(covariance=covariance, n_samples=tail.shape[1])
