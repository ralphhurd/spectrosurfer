"""Tests for grid reconciliation (dynamic dims, columns inner loop)."""

from __future__ import annotations

import random

import pandas as pd
import pytest

from mrsi_pipeline.grid.reconcile import (
    GridSpec,
    attach_mask_values,
    derive_grid,
    validate_segmentation_extent,
)


def _full_coords(col_min, col_max, row_min, row_max, shuffle=False):
    pairs = [
        (c, r)
        for r in range(row_min, row_max + 1)
        for c in range(col_min, col_max + 1)
    ]
    if shuffle:
        random.Random(0).shuffle(pairs)
    return pd.DataFrame(pairs, columns=["Col", "Row"])


def test_derive_grid_9x9():
    grid = derive_grid(_full_coords(12, 20, 12, 20))
    assert (grid.n_cols, grid.n_rows, grid.n_subvoxels) == (9, 9, 81)


def test_derive_grid_11x9_dynamic():
    # 140-FOV style: 11 columns x 9 rows = 99 entries.
    grid = derive_grid(_full_coords(12, 22, 12, 20))
    assert (grid.n_cols, grid.n_rows, grid.n_subvoxels) == (11, 9, 99)


def test_mask_value_columns_inner_loop():
    grid = GridSpec(12, 20, 12, 20)  # 9x9
    assert grid.mask_value(12, 12) == 1
    assert grid.mask_value(20, 12) == 9   # last col of first row
    assert grid.mask_value(12, 13) == 10  # wraps to next row
    assert grid.mask_value(16, 14) == 23  # putamen peak in testcsi53
    assert grid.mask_value(20, 20) == 81


def test_mask_value_inner_loop_11cols():
    grid = GridSpec(12, 22, 12, 20)  # 11x9
    assert grid.mask_value(22, 12) == 11   # 11 columns before wrapping
    assert grid.mask_value(12, 13) == 12
    assert grid.mask_value(22, 20) == 99


def test_attach_mask_values_is_order_independent():
    coords = _full_coords(12, 20, 12, 20, shuffle=True)
    grid = derive_grid(coords)
    tagged = attach_mask_values(coords, grid)
    # Every mask_value 1..81 present exactly once regardless of row order.
    assert sorted(tagged["mask_value"]) == list(range(1, 82))
    # Spot-check the formula holds per row.
    row = tagged[(tagged.Col == 16) & (tagged.Row == 14)].iloc[0]
    assert row["mask_value"] == 23


def test_derive_grid_rejects_incomplete():
    coords = _full_coords(12, 20, 12, 20)
    coords = coords.iloc[:-1]  # drop one cell
    with pytest.raises(ValueError, match="complete"):
        derive_grid(coords)


def test_validate_segmentation_extent():
    grid = GridSpec(12, 20, 12, 20)
    validate_segmentation_extent(grid, 81, "put")  # ok
    with pytest.raises(ValueError, match="99 entries"):
        validate_segmentation_extent(grid, 99, "put")
