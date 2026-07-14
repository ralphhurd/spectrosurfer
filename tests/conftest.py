"""Synthetic fixture factories.

No real scan data is committed, so tests build tiny synthetic LCModel CSV and
segmentation TXT files on disk (``tmp_path``) that exercise the same code paths.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _fmt(v: float | str) -> str:
    return v if isinstance(v, str) else f"{v:.6f}"


@pytest.fixture
def write_segmentation_txt():
    """Return ``fn(path, fractions)`` writing a ``mask_value tissue%`` file.

    ``fractions`` is a sequence indexed 0-based; mask_value = index + 1.
    """

    def _write(path: str | Path, fractions) -> Path:
        path = Path(path)
        lines = ["mask_value tissue%"]
        for i, frac in enumerate(fractions, start=1):
            lines.append(f"{i} {frac:.6f}")
        path.write_text("\n".join(lines) + "\n")
        return path

    return _write


@pytest.fixture
def write_lcmodel_csv():
    """Return ``fn(path, subvoxels, metabolites)`` writing an LCModel CSV.

    ``subvoxels`` is a list of ``(col, row, {metab: (value, sd, ratio)})`` in the
    exact row order desired (so tests can scramble the grid ordering). Metabolite
    columns are written as ``(<m>, <m> %SD, <m>/Cre+PCr)`` triplets.
    """

    def _write(path: str | Path, subvoxels, metabolites) -> Path:
        path = Path(path)
        header = ["Col ", " Row "]
        for m in metabolites:
            header += [f" {m}", f" {m} %SD", f" {m}/Cre+PCr"]
        lines = [",".join(header)]
        for col, row, data in subvoxels:
            cells = [str(col), str(row)]
            for m in metabolites:
                value, sd, ratio = data[m]
                cells += [_fmt(value), _fmt(sd), _fmt(ratio)]
            lines.append(",".join(cells))
        path.write_text("\n".join(lines) + "\n")
        return path

    return _write
