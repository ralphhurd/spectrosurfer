"""Noise prewhitening for coil combination.

The existing combination weights each channel by ``|s|²`` with its zero-order
phase removed — the right *form* for a matched filter, but it assumes the
channels have equal and uncorrelated noise. On a dense array neither holds:
neighbouring elements couple, so their noise is correlated, and combining as
though it were not leaves SNR on the table.

The optimal (Roemer) weights are ``Ψ⁻¹ s``, where ``Ψ`` is the inter-channel
noise covariance and ``s`` the per-voxel sensitivity::

    combined = (sᴴ Ψ⁻¹ x) / (sᴴ Ψ⁻¹ s)

This is lossless in principle, unlike randomisation or apodisation — a change of
basis, not a discarding of information.

.. warning::

   **As implemented this loses SNR and must not be enabled.** On `testcsi53`,
   median NAA SNR falls from 16.9 (existing combination) to 4.6. The covariance
   is not the culprit: substituting ``Ψ = I`` gives 3.8, i.e. *worse*, so the
   defect is in the sensitivity term. Using the first FID point as ``s`` — which
   is what the existing combination also does — the textbook ``conj(s)`` matched
   filter scores 3.8 while ``|s|²`` with the phase aligned separately scores
   16.9, a 4.4x gap that should not exist when the channel sensitivities are
   comparable (measured 0.45-0.87 of max). That discrepancy is unexplained and
   is the thing to resolve before this is useful.

   The likely suspect is ``s`` itself: the first FID point is dominated by
   residual water, whose phase varies per voxel with B0 and need not match the
   metabolites'. A smoothed or low-rank sensitivity map, or one estimated from
   the metabolite band rather than ``t=0``, is the obvious next thing to try.

   What *is* established is the premise: the channels are genuinely correlated
   (mean |off-diagonal| 0.173, max 0.58, 80 of 496 pairs above 0.3) with noise
   power varying 2.2x across channels, and ``Ψ`` is well conditioned (17.6). So
   there is real headroom here — this implementation simply does not reach it.

**Where Ψ comes from.** Not the extra frame: that is all zeros in these P-files
(verified), so it is padding rather than a noise reference. Instead the far
off-resonance spectral region, which carries no metabolite signal and — because
noise is white in *t* — has the same covariance as the FID would.

**Why two passes.** Whitening mixes channels, so it cannot be folded into a
single streaming accumulation. But the work factorises: ``Ψ`` and ``s`` are both
small, so pass one collects them, and pass two streams the channels again
applying a per-voxel scalar weight. Peak memory stays at one channel either way
(``docs/recon-plan.md`` §3.10).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Signal-free band used to estimate the covariance (ppm).
DEFAULT_NOISE_BAND = (10.0, 24.0)

#: Water reference (ppm) — the carrier.
WATER_PPM = 4.7

#: Loading added to the covariance diagonal before inversion, as a fraction of
#: its mean. Ψ is well conditioned here (32x32 from ~10^5 samples), but a
#: near-singular estimate would otherwise amplify one channel without limit.
DEFAULT_REGULARISATION = 1e-3


def ppm_axis(n: int, sw: float, hzppm: float) -> np.ndarray:
    freqs = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / sw))
    return WATER_PPM - freqs / hzppm


def noise_samples(
    image: np.ndarray,
    sw: float,
    hzppm: float,
    band: tuple[float, float] = DEFAULT_NOISE_BAND,
) -> np.ndarray:
    """Signal-free spectral samples from one channel's ``(nx, ny, t)`` volume.

    Returned flat: every voxel contributes the whole off-resonance band.
    """
    spectrum = np.fft.fftshift(np.fft.fft(image, axis=-1), axes=-1)
    ppm = ppm_axis(spectrum.shape[-1], sw, hzppm)
    lo, hi = min(band), max(band)
    mask = (ppm >= lo) & (ppm <= hi)
    if not mask.any():
        raise ValueError(f"noise band {band} ppm is outside the sampled range")
    return spectrum[..., mask].reshape(-1)


@dataclass
class NoiseStats:
    """Inter-channel noise covariance and what it implies for combination."""

    covariance: np.ndarray  # (n_coils, n_coils), Hermitian
    n_samples: int

    @property
    def n_coils(self) -> int:
        return self.covariance.shape[0]

    @property
    def correlation(self) -> np.ndarray:
        """Covariance normalised to unit diagonal — the couplings themselves."""
        d = np.sqrt(np.abs(np.diag(self.covariance)))
        d = np.where(d > 0, d, 1.0)
        return self.covariance / np.outer(d, d)

    @property
    def mean_off_diagonal(self) -> float:
        """Mean |correlation| between distinct channels; 0 means nothing to gain."""
        c = np.abs(self.correlation)
        off = ~np.eye(self.n_coils, dtype=bool)
        return float(c[off].mean())

    @property
    def condition_number(self) -> float:
        return float(np.linalg.cond(self.covariance))

    def inverse(self, regularisation: float = DEFAULT_REGULARISATION) -> np.ndarray:
        """``Ψ⁻¹``, with a small diagonal loading for numerical safety."""
        psi = self.covariance
        loaded = psi + np.eye(self.n_coils) * regularisation * np.trace(psi).real / self.n_coils
        return np.linalg.inv(loaded)


def covariance_from_samples(samples: np.ndarray) -> NoiseStats:
    """``Ψ`` from a ``(n_coils, n_samples)`` matrix of noise samples."""
    if samples.ndim != 2:
        raise ValueError(f"expected (n_coils, n_samples); got {samples.shape}")
    n_coils, n_samples = samples.shape
    if n_samples < n_coils:
        raise ValueError(
            f"{n_samples} samples cannot determine a {n_coils}x{n_coils} covariance"
        )
    centred = samples - samples.mean(axis=1, keepdims=True)
    psi = (centred @ centred.conj().T) / n_samples
    return NoiseStats(covariance=psi, n_samples=n_samples)


def roemer_weights(
    sensitivity: np.ndarray,
    stats: NoiseStats,
    regularisation: float = DEFAULT_REGULARISATION,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-voxel combination weights and their normaliser.

    ``sensitivity`` is ``(n_coils, nx, ny)`` complex. Returns ``(weights, norm)``
    where ``weights = Ψ⁻¹ s`` and ``norm = sᴴ Ψ⁻¹ s``, so the combined signal is
    ``Σ conj(weights) · x / norm``.
    """
    n_coils = sensitivity.shape[0]
    if n_coils != stats.n_coils:
        raise ValueError(
            f"{n_coils} sensitivity maps but Ψ is {stats.n_coils}x{stats.n_coils}"
        )
    inverse = stats.inverse(regularisation)
    flat = sensitivity.reshape(n_coils, -1)
    weights = inverse @ flat  # Ψ⁻¹ s, per voxel
    norm = np.einsum("cv,cv->v", flat.conj(), weights).real
    norm = np.where(norm > 0, norm, 1.0)
    return weights.reshape(sensitivity.shape), norm.reshape(sensitivity.shape[1:])
