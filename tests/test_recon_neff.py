"""Measured independent-sample counts.

Replaces the geometric `effective_voxels / interp_factor²` estimate on the recon
path, where the covariance can be read off the data instead of assumed.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.recon.neff import SpatialNoise, spatial_noise

SW = 5000.0


def _fids(cov: np.ndarray, n_points: int = 8192, seed: int = 0) -> np.ndarray:
    """FIDs whose tail noise has a prescribed spatial covariance."""
    rng = np.random.default_rng(seed)
    n = cov.shape[0]
    white = rng.normal(size=(n, n_points)) + 1j * rng.normal(size=(n, n_points))
    return np.linalg.cholesky(cov) @ white


def test_independent_voxels_give_n_eff_equal_to_n():
    noise = spatial_noise(_fids(np.eye(9)), SW, tail_start_ms=0.0)
    assert noise.effective_n() == pytest.approx(9.0, rel=0.1)


def test_fully_correlated_voxels_give_one():
    """Nine copies of the same noise carry one sample's worth of information."""
    cov = np.ones((9, 9)) + 1e-9 * np.eye(9)
    noise = spatial_noise(_fids(cov), SW, tail_start_ms=0.0)
    assert noise.effective_n() == pytest.approx(1.0, abs=0.2)


def test_partial_correlation_lands_between():
    cov = 0.5 * np.ones((9, 9)) + 0.5 * np.eye(9)
    got = spatial_noise(_fids(cov), SW, tail_start_ms=0.0).effective_n()
    assert 1.0 < got < 9.0


def test_weights_are_honoured():
    """A weight vector selecting one voxel cannot be worth more than one sample."""
    noise = spatial_noise(_fids(np.eye(6)), SW, tail_start_ms=0.0)
    w = np.zeros(6)
    w[2] = 1.0
    assert noise.effective_n(w) == pytest.approx(1.0, abs=1e-6)


def test_subset_keeps_cross_terms():
    cov = 0.6 * np.ones((8, 8)) + 0.4 * np.eye(8)
    noise = spatial_noise(_fids(cov), SW, tail_start_ms=0.0)
    sub = noise.subset(np.array([0, 1, 2]))
    assert sub.n_voxels == 3
    assert sub.effective_n() < 3.0  # correlation survives the restriction


def test_result_is_clamped_to_the_sample_count():
    noise = spatial_noise(_fids(np.eye(4)), SW, tail_start_ms=0.0)
    assert 1.0 <= noise.effective_n() <= 4.0


def test_zero_weights_give_nan():
    noise = spatial_noise(_fids(np.eye(4)), SW, tail_start_ms=0.0)
    assert np.isnan(noise.effective_n(np.zeros(4)))


def test_wrong_weight_length_is_rejected():
    noise = spatial_noise(_fids(np.eye(4)), SW, tail_start_ms=0.0)
    with pytest.raises(ValueError, match="expected 4 weights"):
        noise.effective_n(np.ones(3))


def test_tail_beyond_the_fid_is_rejected():
    with pytest.raises(ValueError, match="only"):
        spatial_noise(np.zeros((4, 100), dtype=complex), SW, tail_start_ms=500.0)


def test_shape_is_validated():
    with pytest.raises(ValueError, match="n_voxels, n_points"):
        spatial_noise(np.zeros(64, dtype=complex), SW)


def test_aggregate_prefers_the_measurement_over_the_model():
    """A measured count must override `effective_voxels / interp_factor²`."""
    from mrsi_pipeline.analysis.aggregate import _independent_count

    idx = np.array([1, 2, 3, 4])  # mask_values, 1-based
    weights = np.ones(4)
    modelled = _independent_count(idx, weights, 4.0, 2.0, None)
    assert modelled == pytest.approx(1.0)  # 4 / 2^2

    noise = spatial_noise(_fids(np.eye(9)), SW, tail_start_ms=0.0)
    measured = _independent_count(idx, weights, 4.0, 2.0, noise)
    assert measured == pytest.approx(4.0, rel=0.15)  # independent -> full count


def test_aggregate_falls_back_when_indices_are_out_of_range():
    """A covariance from a different grid must not be silently misapplied."""
    from mrsi_pipeline.analysis.aggregate import _independent_count

    noise = spatial_noise(_fids(np.eye(4)), SW, tail_start_ms=0.0)
    got = _independent_count(np.array([50, 51]), np.ones(2), 4.0, 2.0, noise)
    assert got == pytest.approx(1.0)  # fell back to the model
