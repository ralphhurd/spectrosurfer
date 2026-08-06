"""Arm 3: bias against local shim quality, over the nine 3x3 blocks."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.arm3 import (BLOCK_LABELS, DEFAULT_MAP_SCALES,
                                    FWHM_PER_SD, block_field_stats,
                                    block_indices, resample_map)


def test_the_flat_field_control_is_included():
    """x0 must be run: if it shows the same between-block spread as x1, the
    spread is noise and the disqualifying test has nothing to disqualify."""
    assert 0.0 in DEFAULT_MAP_SCALES
    assert 1.0 in DEFAULT_MAP_SCALES
    assert max(DEFAULT_MAP_SCALES) > 1.0        # a degraded arm too


def test_blocks_tile_the_analysed_grid_without_overlap():
    blocks = block_indices(32)
    assert set(blocks) == set(BLOCK_LABELS)
    seen = np.zeros((32, 32), dtype=int)
    for rows, cols in blocks.values():
        seen[rows, cols] += 1
    assert seen.sum() == 81                      # the 9x9 analysed grid
    assert seen.max() == 1                       # no sub-voxel counted twice
    # And centred: the analysed grid sits in the middle of the zero-filled volume.
    rows, cols = np.nonzero(seen)
    assert rows.min() == 32 // 2 - 4 and rows.max() == 32 // 2 + 4


def test_a_sub_voxel_map_is_summarised_per_block():
    """Local dispersion combines the spread *between* sub-voxels in the block
    with each one's own *within*-voxel spread — both are shim residual."""
    mean_hz = np.zeros(81)
    sd_hz = np.zeros(81)
    grid = sd_hz.reshape(9, 9)
    grid[0:3, 0:3] = 4.0                          # one noisy block
    stats = block_field_stats(mean_hz, sd_hz)
    assert stats["UL"][0] == pytest.approx(4.0)
    assert stats["BR"][0] == pytest.approx(0.0)


def test_the_map_lands_centred_on_the_acquired_grid():
    """An acquired voxel averages the field over its extent. Sampling the
    nearest sub-voxel instead would miss the centre entirely: with an even
    matrix the acquired centres fall *between* sub-voxels."""
    values = np.zeros(81)
    values.reshape(9, 9)[4, 4] = 10.0             # centre sub-voxel
    out = resample_map(values, (16, 16))
    assert out.max() > 0, "the central sub-voxel must reach the acquired grid"
    peak = np.unravel_index(out.argmax(), out.shape)
    assert abs(peak[0] - 7.5) <= 1 and abs(peak[1] - 7.5) <= 1


def test_the_map_is_extended_not_extrapolated_beyond_the_analysed_grid():
    """The analysed 9x9 covers 45 mm of a 160 mm FOV. Inventing a smooth
    extrapolation outside it would put structure in the simulation that no
    measurement supports."""
    values = np.linspace(0.0, 8.0, 81)
    out = resample_map(values, (16, 16))
    assert out.min() >= values.min() - 1e-9
    assert out.max() <= values.max() + 1e-9


def test_the_sd_to_fwhm_conversion_is_the_gaussian_one():
    """The field spread is quoted as an SD; apodisation wants a FWHM."""
    assert FWHM_PER_SD == pytest.approx(2.3548, abs=1e-3)
