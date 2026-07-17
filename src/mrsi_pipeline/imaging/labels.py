"""Relative-position labels for the 3×3 analyzed macro-voxels.

The 3×3 macro grid is labelled by display position (as seen in panels D/E):
rows top→bottom = Upper / Center / Bottom, columns left→right = Left / Center /
Right, giving ``UL UC UR / CL CC CR / BL BC BR``.

Index convention (matching the P-file grid, as displayed in the radiological-RAS
panel D where anterior/superior is at the top): ``mi`` is the column (0 = left/R …
per-1 = right/L) and ``mj`` is the row (0 = top/anterior … per-1 = bottom/posterior).
"""

from __future__ import annotations

_ROWS = {0: "U", 1: "C", 2: "B"}
_COLS = {0: "L", 1: "C", 2: "R"}


def macro_position_label(mi: int, mj: int, per: int = 3) -> str:
    """Return a position label like ``UL`` for macro cell (column ``mi``, row ``mj``)."""
    if per == 3:
        return _ROWS[mj] + _COLS[mi]
    return f"r{mj}c{mi}"  # fallback for non-3×3 grids
