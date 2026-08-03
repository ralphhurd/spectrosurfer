"""Hand-picked regions.

No new machinery: any `<scan>_percentages_<name>.txt` is already discovered and
reported as anatomy — the 3x3 selection blocks are exactly this. `mrsi-region`
only saves writing one row per sub-voxel by hand.
"""

from __future__ import annotations

import pytest

from mrsi_pipeline.cli.region import build_parser, selected_mask_values, write_region
from mrsi_pipeline.grid.reconcile import GridSpec

GRID = GridSpec(col_min=13, col_max=21, row_min=13, row_max=21)  # 9x9


def _args(**kw):
    base = dict(cols=None, rows=None, voxels=None, mask_values=None)
    base.update(kw)
    return type("Args", (), base)()


def test_box_selection_uses_col_row_labels():
    """Col/Row are what the CSV and the spectral grid show, so pick from a plot."""
    got = selected_mask_values(_args(cols="13-14", rows="13"), GRID)
    assert got == [1, 2]  # mask_value counts columns fastest


def test_explicit_voxels():
    assert selected_mask_values(_args(voxels=["17,17", "18,17"]), GRID) == [41, 42]


def test_mask_values_pass_through_and_deduplicate():
    got = selected_mask_values(_args(mask_values="41,42,41"), GRID)
    assert got == [41, 42]


def test_omitting_one_axis_spans_it():
    """--cols alone means 'these columns, every row'."""
    got = selected_mask_values(_args(cols="13"), GRID)
    assert len(got) == 9
    assert got[0] == 1


def test_voxels_outside_the_grid_are_rejected():
    with pytest.raises(SystemExit, match="outside the grid"):
        selected_mask_values(_args(voxels=["40,13"]), GRID)


def test_no_selection_is_rejected():
    with pytest.raises(SystemExit, match="--cols/--rows"):
        selected_mask_values(_args(), GRID)


def test_written_file_is_dense_and_parses(tmp_path):
    """Dense, not sparse: validate_segmentation_extent checks the full grid."""
    from mrsi_pipeline.io.segmentation_txt import parse_segmentation_txt

    path = write_region(tmp_path / "s_percentages_pick.txt", [2, 5], 9, weight=1.0)
    series = parse_segmentation_txt(path)
    assert len(series) == 9
    assert series.loc[2] == pytest.approx(1.0)
    assert series.loc[5] == pytest.approx(1.0)
    assert series.loc[1] == pytest.approx(0.0)


def test_partial_weights_are_supported(tmp_path):
    from mrsi_pipeline.io.segmentation_txt import parse_segmentation_txt

    path = write_region(tmp_path / "s_percentages_pick.txt", [3], 4, weight=0.4)
    assert parse_segmentation_txt(path).loc[3] == pytest.approx(0.4)


def test_reserved_tokens_are_refused(tmp_path, capsys):
    """gm/wm/subcort are tissue classes; naming a region after one would shadow it."""
    from mrsi_pipeline.cli.region import main

    code = main(["--data-dir", str(tmp_path), "--name", "wm", "--cols", "1"])
    assert code == 1
    assert "reserved" in capsys.readouterr().err


def test_parser_exposes_every_selection_form():
    parser = build_parser()
    flags = {a.dest for a in parser._actions}
    assert {"cols", "rows", "voxels", "mask_values", "weight", "force"} <= flags
