"""Putting the sub-voxels on one metabolite phase before they are fitted."""
import numpy as np
import pytest

from mrsi_pipeline.recon.phase import NEGLIGIBLE_DEG, align_grid_phase

SW, HZPPM, PTS = 5000.0, 127.8, 1024


def _grid(n=20, seed=0):
    """A coherent grid: one metabolite line, one phase, small noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(PTS) / SW
    base = np.exp(2j * np.pi * (-300.0) * t) * np.exp(-t / 0.15)
    g = np.tile(base, (n, 1)) * rng.uniform(0.8, 1.2, n)[:, None]
    return g + 0.001 * (rng.normal(size=g.shape) + 1j * rng.normal(size=g.shape))


def test_a_grid_that_agrees_is_returned_untouched():
    """🔑 The property that makes this safe to leave on by default.

    Not "almost unchanged" -- unchanged. Every existing study whose voxels
    agree must produce the numbers it always produced.
    """
    g = _grid()
    out, info = align_grid_phase(g, sw=SW, hzppm=HZPPM)
    assert info.rotated == 0
    assert np.array_equal(out, g)


def test_an_inverted_sub_voxel_is_flipped_back():
    g = _grid()
    g[3] = -g[3]                      # a sign, which is what inversion is
    out, info = align_grid_phase(g, sw=SW, hzppm=HZPPM)
    assert info.inverted == 1
    assert np.allclose(out[3], _grid()[3])   # exactly restored, not approximated
    # it now agrees with its neighbours
    assert abs(np.degrees(np.angle(np.sum(out[3] * np.conj(out[0]))))) < 5.0
    # and nothing else moved
    assert np.array_equal(out[[0, 1, 2, 4]], g[[0, 1, 2, 4]])


def test_anything_short_of_inversion_is_left_alone():
    """⚠️ The correction is a SIGN, not an angle.

    Water inversion multiplies by -1; it does not rotate. Rotating a voxel by
    its measured angle leaves the residual water at an arbitrary phase, its
    wing dispersive under the metabolites, and the spline absorbing it -- which
    broadened and mis-phased a real ACC region. A voxel merely tilted is
    LCModel's problem, and LCModel can do it.
    """
    g = _grid()
    g[5] = g[5] * np.exp(1j * np.deg2rad(40.0))
    out, info = align_grid_phase(g, sw=SW, hzppm=HZPPM)
    assert info.inverted == 0
    assert np.array_equal(out, g)


def test_a_voxel_with_no_signal_is_never_spun():
    """It has no phase, only noise -- rotating it would invent an orientation."""
    g = _grid()
    g[5] = g[5] * 1e-4
    out, info = align_grid_phase(g, sw=SW, hzppm=HZPPM)
    assert bool(info.skipped[5])
    assert np.array_equal(out[5], g[5])


def test_the_reference_is_the_grid_not_zero():
    """A grid coherent at some arbitrary phase keeps that phase."""
    g = _grid() * np.exp(1j * 1.1)
    out, info = align_grid_phase(g, sw=SW, hzppm=HZPPM)
    assert info.rotated == 0
    assert np.array_equal(out, g)
