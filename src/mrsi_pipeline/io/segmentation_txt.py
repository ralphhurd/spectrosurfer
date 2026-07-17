"""Parse per-structure segmentation ``.txt`` files.

Two layouts are supported, both ``<mask_value> <tissue_fraction>`` rows under a
``mask_value tissue%`` header:

**Full** (``<scan>_percentages_<token>.txt``) — one row per sub-voxel, covering
the contiguous range ``1..N``::

    mask_value tissue%
    1 0.000000
    2 0.048000
    ...

**Reduced** (``<scan>_<token>_subvoxel_value_selection.txt``) — only the
sub-voxels with non-zero tissue, so ``mask_value`` is sparse. Absent entries mean
a tissue fraction of 0 and are filled in once the grid size is known::

    mask_value tissue%
    6 0.145000
    7 0.618750
    15 0.025000
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def parse_segmentation_txt(path: str | Path, *, require_contiguous: bool = True) -> pd.Series:
    """Read a segmentation file into a ``Series`` indexed by ``mask_value``.

    Returns a float Series (tissue fraction, 0..1) named after the file's basename
    token, indexed by integer ``mask_value``. Blank trailing lines are ignored.

    With ``require_contiguous`` (the default, for full ``_percentages_`` files)
    the mask values must be exactly ``1..N``. Pass ``require_contiguous=False``
    for reduced selection files, which list only non-zero sub-voxels; those are
    returned sparse and filled against the grid later.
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

    if require_contiguous:
        n = len(values)
        expected = set(range(1, n + 1))
        if set(values) != expected:
            missing = sorted(expected - set(values))
            extra = sorted(set(values) - expected)
            raise ValueError(
                f"{path.name}: mask_value must be contiguous 1..{n}; "
                f"missing={missing[:5]} extra={extra[:5]}"
            )
    elif min(values) < 1:
        raise ValueError(f"{path.name}: mask_value must be >= 1; got {min(values)}")

    series = pd.Series(values, name=path.stem).sort_index()
    series.index.name = "mask_value"
    return series
