"""Synthetic fixture factories.

No real scan data is committed, so tests build tiny synthetic LCModel CSV and
segmentation TXT files on disk (``tmp_path``) that exercise the same code paths.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Qt tests must run headless.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _isolated_workspace(tmp_path_factory, monkeypatch):
    """Keep tests off the real private workspace and saved GUI settings.

    The desktop GUI restores its last workspace from QSettings and creates
    ``~/Desktop/MRS_scratch`` when Scratch/Private is active (workspaces.py).
    """
    root = tmp_path_factory.mktemp("ws")
    import mrsi_pipeline.workspaces as ws
    monkeypatch.setattr(ws, "LOCAL_PRIVATE_ROOT", root / "MRS_scratch")
    try:
        from PySide6.QtCore import QSettings
    except ImportError:
        return
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(root / "settings"))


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


@pytest.fixture
def synthetic_scan(tmp_path, write_lcmodel_csv, write_segmentation_txt):
    """Write a tiny 2x2 single-structure scan and return (data_dir, scan_id).

    Grid cols 12-13 x rows 12-13 -> mask 1..4 (columns inner loop). Putamen
    tissue = [0.5, 0.2, 0.0, 0.9]; all fits pass the default gates.
    """
    scan = "s01"
    metabs = ["NAA", "Gln", "Glu", "Glu+Gln", "Lac", "Cre+PCr"]

    def cell(ratio):
        return {m: (1.0, 5.0, ratio) for m in metabs}

    subvoxels = [
        (12, 12, cell(1.0)),
        (13, 12, cell(2.0)),
        (12, 13, cell(3.0)),
        (13, 13, cell(4.0)),
    ]
    write_lcmodel_csv(tmp_path / f"{scan}_r_subcort.csv", subvoxels, metabs)
    # Putamen carries the signal; the other structures exist but are empty, as a
    # real scan always ships the full file set.
    write_segmentation_txt(tmp_path / f"{scan}_percentages_put.txt", [0.5, 0.2, 0.0, 0.9])
    for token in ("caud", "pal", "thal", "ins", "nacc"):
        write_segmentation_txt(tmp_path / f"{scan}_percentages_{token}.txt", [0.0, 0.0, 0.0, 0.0])
    write_segmentation_txt(tmp_path / f"{scan}_percentages_gm.txt", [0.8, 0.8, 0.8, 0.8])
    write_segmentation_txt(tmp_path / f"{scan}_percentages_wm.txt", [0.2, 0.2, 0.2, 0.2])
    return tmp_path, scan


def _have_qt() -> bool:
    try:
        import PySide6  # noqa: F401
        return True
    except ImportError:
        return False


def pytest_collection_modifyitems(config, items):
    """A server install has no Qt (no ``gui`` extra; run with ``-p no:pytest-qt``):
    skip the desktop-GUI tests instead of erroring on their ``qtbot`` fixture."""
    if _have_qt():
        return
    skip = pytest.mark.skip(reason="desktop GUI test: PySide6 not installed")
    for item in items:
        if "qtbot" in getattr(item, "fixturenames", ()) or "needs_qt" in item.keywords:
            item.add_marker(skip)
