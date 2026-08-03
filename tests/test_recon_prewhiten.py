"""Noise covariance estimation and Roemer weights.

The combination built on these does **not** currently improve SNR — see the
warning in :mod:`mrsi_pipeline.recon.prewhiten`. These cover the pieces that are
established: the covariance estimator and the weight algebra.
"""

import numpy as np
import pytest

from mrsi_pipeline.recon.prewhiten import (
    NoiseStats,
    covariance_from_samples,
    noise_samples,
    ppm_axis,
    roemer_weights,
)


def test_covariance_recovers_a_known_correlation():
    """Only adjacent channels are mixed, so only they should show coupling.

    Asserting on the mean over *all* pairs would be diluted by the uncorrelated
    majority — for this mixing it comes to 0.09, which says very little.
    """
    rng = np.random.default_rng(0)
    n_coils, n = 8, 20000
    mix = np.eye(n_coils) + 0.4 * np.eye(n_coils, k=1)
    white = rng.normal(size=(n_coils, n)) + 1j * rng.normal(size=(n_coils, n))
    stats = covariance_from_samples(mix @ white)

    assert stats.n_coils == n_coils
    assert np.allclose(stats.covariance, stats.covariance.conj().T, atol=1e-8)

    correlation = np.abs(stats.correlation)
    neighbours = np.diag(correlation, 1)
    distant = correlation[np.triu(np.ones_like(correlation, dtype=bool), k=2)]
    assert neighbours.min() > 0.25, neighbours
    assert distant.max() < 0.1, distant.max()

def test_uncorrelated_channels_show_no_coupling():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, 40000)) + 1j * rng.normal(size=(6, 40000))
    assert covariance_from_samples(x).mean_off_diagonal < 0.05

def test_covariance_rejects_too_few_samples():
    with pytest.raises(ValueError, match="cannot determine"):
        covariance_from_samples(np.zeros((8, 4), dtype=complex))

def test_roemer_weights_reduce_to_matched_filter_for_white_noise():
    """With Psi = I the weights must be conj(s)/sum|s|^2."""
    rng = np.random.default_rng(2)
    s = rng.normal(size=(4, 2, 2)) + 1j * rng.normal(size=(4, 2, 2))
    stats = NoiseStats(covariance=np.eye(4, dtype=complex), n_samples=1000)
    w, norm = roemer_weights(s, stats, regularisation=0.0)
    assert np.allclose(w, s)
    assert np.allclose(norm, (np.abs(s) ** 2).sum(axis=0))

def test_roemer_rejects_mismatched_channel_count():
    stats = NoiseStats(covariance=np.eye(4, dtype=complex), n_samples=100)
    with pytest.raises(ValueError, match="sensitivity maps"):
        roemer_weights(np.zeros((3, 2, 2), dtype=complex), stats)

def test_noise_band_must_lie_inside_the_spectrum():
    with pytest.raises(ValueError, match="outside the sampled range"):
        noise_samples(np.zeros((2, 2, 64), dtype=complex), 5000.0, 127.765093,
                      band=(500.0, 600.0))

def test_ppm_axis_places_water_at_the_carrier():
    ppm = ppm_axis(1024, 5000.0, 127.765093)
    assert ppm[512] == pytest.approx(4.7, abs=1e-6)
