"""Assembling per-voxel LCModel fits into the study CSV.

The central risk is a Col/Row transposition. LCModel emits ``Row, Col`` and the
pipeline requires ``Col , Row``, so getting it backwards is a one-line mistake
that produces a *mirrored but numerically plausible* map. On a square 9×9 grid
nothing detects it, which is why the non-square 9×11 case below is the real
guard and not merely extra coverage.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from mrsi_pipeline.grid.reconcile import derive_grid
from mrsi_pipeline.io.lcmodel_csv import parse_lcmodel_csv
from mrsi_pipeline.lcmodel.assemble import (
    VoxelFit,
    read_voxel_csv,
    write_assembled_csv,
)
from mrsi_pipeline.lcmodel.tab import TabResult

BENCH = Path(
    os.environ.get("MRSI_TEST_BENCH", Path.home() / "Desktop/local_lcmodel/bench")
)

METABS = ["NAA", "Cre", "PCr"]


def _lcmodel_csv(path: Path, *, value: float = 1.0, leading=("Row", "Col")) -> Path:
    """A minimal stand-in for one LCModel per-voxel .csv."""
    header = list(leading)
    row = ["  1", "  1"]
    for m in METABS:
        header += [m, f"{m} %SD", f"{m}/Cre+PCr"]
        row += [f"{value:.3f}", "  5", f"{value:.3f}"]
    path.write_text(", ".join(header) + "\n" + ", ".join(row) + "\n")
    return path


def _tab(fwhm: float = 0.05, snr: float = 20.0) -> TabResult:
    return TabResult(concentrations=[], fwhm_ppm=fwhm, snr=snr)


def _fit(tmp_path: Path, col: int, row: int, value: float = 1.0) -> VoxelFit:
    csv_path = _lcmodel_csv(tmp_path / f"v_{col}_{row}.csv", value=value)
    return VoxelFit.from_outputs(col, row, csv_path, _tab())


# --- reading LCModel's own per-voxel csv ---------------------------------


def test_read_voxel_csv_drops_lcmodels_row_col(tmp_path):
    """LCModel's leading 1,1 is not a grid position and must not leak through."""
    columns, values = read_voxel_csv(_lcmodel_csv(tmp_path / "a.csv"))
    assert columns[:3] == ["NAA", "NAA %SD", "NAA/Cre+PCr"]
    assert len(columns) == len(METABS) * 3
    assert len(values) == len(columns)
    assert "1" not in values[:1]  # the 1,1 pair is gone, not shifted in


def test_read_voxel_csv_rejects_unexpected_column_order(tmp_path):
    """If LCModel ever emitted Col,Row we must fail, not silently transpose."""
    path = _lcmodel_csv(tmp_path / "a.csv", leading=("Col", "Row"))
    with pytest.raises(ValueError, match="transposed"):
        read_voxel_csv(path)


def test_read_voxel_csv_rejects_multi_voxel_file(tmp_path):
    path = _lcmodel_csv(tmp_path / "a.csv")
    path.write_text(path.read_text() + path.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="one voxel per invocation"):
        read_voxel_csv(path)


# --- assembly ------------------------------------------------------------


def test_assembled_csv_parses_through_the_pipeline_parser(tmp_path):
    fits = [_fit(tmp_path, c, r) for r in (13, 14) for c in (13, 14, 15)]
    out = write_assembled_csv(fits, tmp_path / "study.csv")

    table = parse_lcmodel_csv(out)
    assert table.metabolites == METABS
    assert table.extra_names == ["fwhm_ppm", "snr"]
    assert table.n_subvoxels == 6
    assert table.extras is not None
    assert table.extras.iloc[0]["snr"] == pytest.approx(20.0)


def test_grid_is_not_transposed_on_a_non_square_grid(tmp_path):
    """The load-bearing test: 9 columns x 11 rows must not come back 11 x 9.

    A square grid cannot detect this, so the legacy 140-FOV shape is what
    actually protects the Col/Row convention.
    """
    cols = range(13, 22)  # 9 columns
    rows = range(12, 23)  # 11 rows
    fits = [_fit(tmp_path, c, r) for r in rows for c in cols]
    out = write_assembled_csv(fits, tmp_path / "legacy.csv")

    table = parse_lcmodel_csv(out)
    grid = derive_grid(table.coords)
    assert (grid.n_cols, grid.n_rows) == (9, 11)
    assert grid.n_subvoxels == 99
    assert (grid.col_min, grid.col_max) == (13, 21)
    assert (grid.row_min, grid.row_max) == (12, 22)


def test_rows_are_written_columns_inner_loop(tmp_path):
    """Raster order must match the mask_value convention, whatever order in."""
    scrambled = [
        _fit(tmp_path, 15, 14), _fit(tmp_path, 13, 13),
        _fit(tmp_path, 14, 14), _fit(tmp_path, 14, 13),
    ]
    out = write_assembled_csv(scrambled, tmp_path / "s.csv")
    table = parse_lcmodel_csv(out)
    pairs = list(zip(table.coords["Col"], table.coords["Row"]))
    assert pairs == [(13, 13), (14, 13), (14, 14), (15, 14)]

    # And mask_value follows from that ordering, columns varying fastest.
    grid = derive_grid(table.coords[:2])
    assert grid.mask_value(13, 13) == 1 and grid.mask_value(14, 13) == 2


def test_position_comes_from_the_caller_not_lcmodel(tmp_path):
    """Every LCModel csv says 1,1; the assembled file must say what we asked."""
    fits = [_fit(tmp_path, 17, 21), _fit(tmp_path, 18, 21)]
    table = parse_lcmodel_csv(write_assembled_csv(fits, tmp_path / "p.csv"))
    assert sorted(table.coords["Col"]) == [17, 18]
    assert list(table.coords["Row"]) == [21, 21]


def test_fwhm_and_snr_are_appended_per_voxel(tmp_path):
    a = VoxelFit.from_outputs(13, 13, _lcmodel_csv(tmp_path / "a.csv"), _tab(0.051, 18))
    b = VoxelFit.from_outputs(14, 13, _lcmodel_csv(tmp_path / "b.csv"), _tab(0.072, 25))
    table = parse_lcmodel_csv(write_assembled_csv([a, b], tmp_path / "x.csv"))
    assert list(table.extras["fwhm_ppm"]) == pytest.approx([0.051, 0.072])
    assert list(table.extras["snr"]) == pytest.approx([18.0, 25.0])


def test_nan_fwhm_survives_assembly(tmp_path):
    """A fit with no $$MISC still belongs in the study CSV."""
    fit = VoxelFit.from_outputs(
        13, 13, _lcmodel_csv(tmp_path / "a.csv"), _tab(math.nan, math.nan)
    )
    table = parse_lcmodel_csv(write_assembled_csv([fit], tmp_path / "n.csv"))
    assert math.isnan(table.extras.iloc[0]["snr"])


def test_mismatched_metabolite_columns_are_rejected(tmp_path):
    """Two basis sets in one study would silently misalign every triplet."""
    good = _fit(tmp_path, 13, 13)
    other = tmp_path / "other.csv"
    other.write_text("Row, Col, NAA, NAA %SD, NAA/Cre+PCr\n  1,  1, 1.0, 5, 1.0\n")
    bad = VoxelFit.from_outputs(14, 13, other, _tab())
    with pytest.raises(ValueError, match="same basis set"):
        write_assembled_csv([good, bad], tmp_path / "x.csv")


def test_a_failed_denominator_does_not_abort_the_study(tmp_path):
    """When Cre+PCr fails outright, LCModel forms ratios against something else.

    ``testcsi_legacy`` voxel (12,11) fits Cre+PCr at ``0.000 999%``, so its
    header reads ``/Cr`` rather than ``/Cre+PCr``. The metabolites are the same
    — only the denominator differs — so the study must still assemble.
    """
    good = _fit(tmp_path, 11, 11)

    other = tmp_path / "cr.csv"
    header = ["Row", "Col"]
    row = ["  1", "  1"]
    for m in METABS:
        header += [m, f"{m} %SD", f"{m}/Cr"]
        row += ["2.000", "999" if m != "NAA" else "  8", "0.500"]
    other.write_text(", ".join(header) + "\n" + ", ".join(row) + "\n")
    odd = VoxelFit.from_outputs(12, 11, other, _tab())

    out = write_assembled_csv([good, odd], tmp_path / "study.csv")
    lines = out.read_text().splitlines()
    assert lines[0].count("/Cre+PCr") == len(METABS)  # the study header wins

    odd_row = [c.strip() for c in lines[2].split(",")]
    assert odd_row[:2] == ["12", "11"]
    assert odd_row[2] == "2.000"  # its own concentration is kept
    assert odd_row[4] == ""  # the ratio measured a different quantity: blanked


def test_a_different_basis_is_still_rejected(tmp_path):
    """Blanking ratios must not weaken the real guard: a differing metabolite set."""
    good = _fit(tmp_path, 11, 11)
    other = tmp_path / "other.csv"
    other.write_text("Row, Col, Tau, Tau %SD, Tau/Cr\n  1,  1, 1.0, 5, 1.0\n")
    bad = VoxelFit.from_outputs(12, 11, other, _tab())
    with pytest.raises(ValueError, match="same basis set"):
        write_assembled_csv([good, bad], tmp_path / "x.csv")


def test_duplicate_positions_are_rejected(tmp_path):
    fits = [_fit(tmp_path, 13, 13), _fit(tmp_path, 13, 13)]
    with pytest.raises(ValueError, match="duplicate"):
        write_assembled_csv(fits, tmp_path / "x.csv")


def test_empty_input_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no fits"):
        write_assembled_csv([], tmp_path / "x.csv")


# --- against real LCModel output -----------------------------------------


@pytest.mark.skipif(
    not (BENCH / "bench_base.csv").exists(), reason=f"reference files not in {BENCH}"
)
def test_assembles_real_lcmodel_output(tmp_path):
    """Real LCModel csv + tab, including its truncated long metabolite names."""
    from mrsi_pipeline.lcmodel.tab import parse_tab

    tab = parse_tab(BENCH / "bench_base.tab")
    fits = [
        VoxelFit.from_outputs(c, r, BENCH / "bench_base.csv", tab)
        for r in (13, 14) for c in (13, 14, 15)
    ]
    table = parse_lcmodel_csv(write_assembled_csv(fits, tmp_path / "real.csv"))

    assert len(table.metabolites) == 42
    assert table.extra_names == ["fwhm_ppm", "snr"]
    # LCModel truncates long names in its csv (MM14+Lip13a+Lip13b+MM12 ->
    # MM14+Lip13a+L). Keep its spelling so existing configs keep resolving.
    assert "MM14+Lip13a+L" in table.metabolites
    assert table.extras.iloc[0]["fwhm_ppm"] == pytest.approx(0.053)
    assert derive_grid(table.coords).n_subvoxels == 6
