"""Arm 3: bias against local shim quality, over the nine 3x3 blocks."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.arm3 import (BLOCK_LABELS, DEFAULT_MAP_SCALES,
                                    FWHM_PER_SD, block_field_stats,
                                    block_indices, resample_map)


def test_the_scales_bracket_the_observed_linewidth():
    """x1 is NOT the in vivo condition — it runs at half the observed linewidth
    (per-block median 0.024 against 0.048), because extra_gaussian_hz uses the
    phase map's within-voxel SD alone. x2 matches and x4 overshoots, so the two
    bracket the observed spread; x0 stays as the flat-field control, which is
    what carries the disqualifying test."""
    assert 0.0 in DEFAULT_MAP_SCALES            # flat-field control
    assert 2.0 in DEFAULT_MAP_SCALES            # matches in vivo
    assert max(DEFAULT_MAP_SCALES) >= 4.0       # brackets from above
    assert 1.0 not in DEFAULT_MAP_SCALES        # dropped as unphysical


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


def test_an_acquired_voxel_covers_exactly_its_own_sub_voxels():
    """The averaging window is set by position, not index arithmetic.

    A 10 mm acquired voxel spans two 5 mm sub-voxels. An earlier version used a
    window twice that wide, so a single analysed row landed on *two* acquired
    rows and every sharp pattern was smeared before the recon touched it.
    """
    touched = []
    for k in range(9):
        row = np.zeros((9, 9))
        row[k, :] = 1.0
        out = resample_map(row.ravel(), (16, 16))
        touched.append(int(np.count_nonzero(out.mean(axis=1))))
    # Interior rows land on exactly one acquired row; the two edge rows are held
    # outward across the rest of the FOV, which is the documented behaviour.
    assert touched[1:-1] == [1] * 7


def test_a_sub_voxel_on_a_voxel_boundary_is_counted_once():
    """With an even matrix the two grids are offset by half an acquired voxel,
    so every other sub-voxel sits exactly on a boundary. A strict comparison
    drops those from both neighbours and they vanish from the map."""
    values = np.zeros(81)
    values.reshape(9, 9)[4, 4] = 10.0          # the centre, at exactly 0 mm
    out = resample_map(values, (16, 16))
    assert out.max() > 0


def test_a_ramp_survives_resampling_monotonically():
    ramp = np.tile(np.linspace(0.0, 8.0, 9)[:, None], (1, 9))
    out = resample_map(ramp.ravel(), (16, 16))
    assert out.min() >= 0.0 and out.max() <= 8.0
    assert np.all(np.diff(out.mean(axis=1)) >= -1e-9)


def test_the_analysed_grid_oversamples_the_acquisition():
    """Why a stripe MTF on the analysed grid cannot work: 9 sub-voxel rows at
    5 mm come from 4.5 acquired voxels at 10 mm, so they collapse onto ~5
    distinct reconstructed rows. A pattern defined per sub-voxel is not
    independently sampled, and regressing 9 given values against 5 independent
    measurements returns slopes above 1. Define the pattern on the acquired
    grid instead."""
    peaks = []
    for k in range(9):
        row = np.zeros((9, 9))
        row[k, :] = 1.0
        peaks.append(int(np.argmax(resample_map(row.ravel(), (16, 16)).mean(axis=1))))
    assert len(set(peaks)) < 9


def test_the_field_is_sampled_over_the_acquired_voxel_not_the_cell():
    """phase_stats samples geom.voxel_size — the analysed 5 mm cell — but the
    phantom broadens acquired 10 mm voxels, and a gradient spreads further over
    10 mm than 5. Measured on testcsi53: 1.83 Hz over the cell against 2.22 Hz
    over the voxel, which carries the simulated linewidth 0.0415 -> 0.0483 ppm."""
    from mrsi_pipeline.sim.arm3 import acquired_field_stats

    class _Geom:
        voxel_size = (5.0, 5.0)
        slice_thickness = 10.0
        row_dir = np.array([1.0, 0.0, 0.0])
        col_dir = np.array([0.0, 1.0, 0.0])
        normal = np.array([0.0, 0.0, 1.0])
        def analyzed_indices(self, n_cols, n_rows):
            return [(i, j) for i in range(n_cols) for j in range(n_rows)]
        def cell_center(self, ix, iy):
            return np.array([ix * 5.0, iy * 5.0, 0.0])

    captured = []

    class _Phase:
        data = np.zeros((4, 4, 4))
        def __getattr__(self, name):
            raise AttributeError(name)

    import mrsi_pipeline.imaging.phase_stats as ps
    original = ps._sample_box
    ps._sample_box = lambda *a, **k: (captured.append(a[5]), np.zeros(27))[1]
    try:
        acquired_field_stats(_Geom(), _Phase(), None, analysed=2)
    finally:
        ps._sample_box = original
    # Every call must ask for the 10 mm box, with the slice thickness intact.
    assert captured, "no sampling happened"
    for size in captured:
        assert size[0] == pytest.approx(10.0) and size[1] == pytest.approx(10.0)
        assert size[2] == pytest.approx(10.0)
