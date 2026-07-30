"""Read SAGE ``.sdf`` spectroscopy exports.

Flat binary: little-endian float32, interleaved real/imaginary, one FID per
sub-voxel laid out consecutively. The accompanying ``.shf`` is an ASCII header;
the point count is not recoverable from the ``.sdf`` alone, so it is supplied by
the caller (or read from the ``.shf``).

The MATLAB recon's ``.out`` files share this layout byte-for-byte
(``docs/recon-plan.md`` §2.5), so this reader covers both.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

#: Points per FID in the acquisitions this pipeline handles.
DEFAULT_POINTS = 4096

_SHF_FIELD = re.compile(r"^\s*(?P<key>\w+)\s+(?P<value>.+?)\s*$")


def read_shf(path: str | Path) -> dict[str, str]:
    """Parse a SAGE ``.shf`` header into a flat ``{key: value}`` dict.

    Comment lines (``#``) and section markers (``sagekey_*``) are skipped.
    """
    fields: dict[str, str] = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _SHF_FIELD.match(line)
        if m and not m.group("key").startswith("sagekey"):
            fields[m.group("key")] = m.group("value")
    return fields


def read_sdf(
    path: str | Path,
    *,
    points: int | None = None,
    n_voxels: int | None = None,
) -> np.ndarray:
    """Read an ``.sdf`` into a complex array of shape ``(n_voxels, points)``.

    ``points`` defaults to the sibling ``.shf``'s value when one is present, and
    to :data:`DEFAULT_POINTS` otherwise. Supplying ``n_voxels`` asserts the
    expected sub-voxel count rather than inferring it — a truncated file would
    otherwise reshape into a plausible but wrong grid.
    """
    path = Path(path)
    raw = np.fromfile(path, dtype="<f4")
    if raw.size == 0:
        raise ValueError(f"{path.name}: file is empty")
    if raw.size % 2:
        raise ValueError(
            f"{path.name}: {raw.size} float32 values is odd; expected "
            f"interleaved real/imaginary pairs"
        )

    if points is None:
        points = _points_from_shf(path) or DEFAULT_POINTS

    complex_values = raw[0::2] + 1j * raw[1::2]
    if complex_values.size % points:
        raise ValueError(
            f"{path.name}: {complex_values.size} complex points is not a "
            f"multiple of {points} points per FID; the file may be truncated"
        )
    found = complex_values.size // points

    if n_voxels is not None and found != n_voxels:
        raise ValueError(
            f"{path.name}: holds {found} sub-voxels, expected {n_voxels}"
        )
    return complex_values.reshape(found, points)


def _points_from_shf(sdf_path: Path) -> int | None:
    """Point count from the sibling ``.shf``, if it is there and says so."""
    shf = sdf_path.with_suffix(".shf")
    if not shf.exists():
        return None
    fields = read_shf(shf)
    for key in ("dimension_1_points", "np", "points", "dimension1_points"):
        if key in fields:
            try:
                return int(float(fields[key].split()[0]))
            except (ValueError, IndexError):
                continue
    return None
