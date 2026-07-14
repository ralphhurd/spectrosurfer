"""Parse per-structure segmentation ``.txt`` files.

Each file is::

    mask_value tissue%
    1 0.000000
    2 0.048000
    ...

i.e. a header line followed by ``<mask_value> <tissue_fraction>`` rows, one per
sub-voxel, in ``mask_value`` order.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def parse_segmentation_txt(path: str | Path) -> pd.Series:
    """Read a segmentation file into a ``Series`` indexed by ``mask_value``.

    Returns a float Series (tissue fraction, 0..1) named after the file's basename
    token, indexed by integer ``mask_value``. Blank trailing lines are ignored.

    Raises ``ValueError`` if the mask values are not the contiguous range
    ``1..N``.
    """
    path = Path(path)
    values: dict[int, float] = {}
    with path.open() as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            if lineno == 1 and line.lower().startswith("mask_value"):
                continue  # header
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"{path.name}:{lineno}: expected 'mask_value tissue%', got {line!r}"
                )
            mask, frac = parts
            values[int(mask)] = float(frac)

    if not values:
        raise ValueError(f"{path.name}: no data rows found")

    n = len(values)
    expected = set(range(1, n + 1))
    if set(values) != expected:
        missing = sorted(expected - set(values))
        extra = sorted(set(values) - expected)
        raise ValueError(
            f"{path.name}: mask_value must be contiguous 1..{n}; "
            f"missing={missing[:5]} extra={extra[:5]}"
        )

    series = pd.Series(values, name=path.stem).sort_index()
    series.index.name = "mask_value"
    return series
