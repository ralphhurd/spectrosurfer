"""Grid reconciliation between the LCModel CSV and the segmentation files.

The LCModel CSV's own ``Col``/``Row`` labels are not trusted for joining; instead
a canonical ``mask_value`` is computed from the (validated, rectangular) grid
geometry, with the invariant that **columns are the inner loop**::

    n_cols = col_max - col_min + 1
    n_rows = row_max - row_min + 1
    mask_value = (row - row_min) * n_cols + (col - col_min) + 1     # 1-based

Grid dimensions are derived from the data, so an 81-entry 9x9 grid and a
99-entry 11x9 grid are both handled without configuration. Each segmentation
file must contain exactly ``n_cols * n_rows`` entries.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class GridSpec:
    col_min: int
    col_max: int
    row_min: int
    row_max: int

    @property
    def n_cols(self) -> int:
        return self.col_max - self.col_min + 1

    @property
    def n_rows(self) -> int:
        return self.row_max - self.row_min + 1

    @property
    def n_subvoxels(self) -> int:
        return self.n_cols * self.n_rows

    def mask_value(self, col: int, row: int) -> int:
        """1-based mask value for a (col, row), columns as the inner loop."""
        if not (self.col_min <= col <= self.col_max and self.row_min <= row <= self.row_max):
            raise ValueError(f"({col}, {row}) is outside the grid {self}")
        return (row - self.row_min) * self.n_cols + (col - self.col_min) + 1


def derive_grid(coords: pd.DataFrame) -> GridSpec:
    """Derive and validate a rectangular :class:`GridSpec` from ``Col``/``Row``.

    Raises ``ValueError`` if the coordinates are not a complete, duplicate-free
    rectangle spanning their min..max extents.
    """
    if coords.empty:
        raise ValueError("no coordinates to derive a grid from")
    grid = GridSpec(
        col_min=int(coords["Col"].min()),
        col_max=int(coords["Col"].max()),
        row_min=int(coords["Row"].min()),
        row_max=int(coords["Row"].max()),
    )

    pairs = set(map(tuple, coords[["Col", "Row"]].to_numpy().tolist()))
    if len(pairs) != len(coords):
        raise ValueError("duplicate (Col, Row) coordinates in the CSV")
    expected = {
        (c, r)
        for r in range(grid.row_min, grid.row_max + 1)
        for c in range(grid.col_min, grid.col_max + 1)
    }
    if pairs != expected:
        missing = sorted(expected - pairs)
        raise ValueError(
            f"grid is not a complete {grid.n_cols}x{grid.n_rows} rectangle; "
            f"{len(missing)} cells missing, e.g. {missing[:5]}"
        )
    return grid


def attach_mask_values(df: pd.DataFrame, grid: GridSpec) -> pd.DataFrame:
    """Return a copy of ``df`` (with ``Col``/``Row``) plus a ``mask_value`` column."""
    out = df.copy()
    out["mask_value"] = [
        grid.mask_value(int(c), int(r)) for c, r in zip(out["Col"], out["Row"])
    ]
    return out


def validate_segmentation_extent(grid: GridSpec, seg_len: int, name: str) -> None:
    if seg_len != grid.n_subvoxels:
        raise ValueError(
            f"segmentation '{name}' has {seg_len} entries but the CSV grid is "
            f"{grid.n_cols}x{grid.n_rows} = {grid.n_subvoxels} sub-voxels"
        )
