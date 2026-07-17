"""Reduced (_subvoxel_value_selection) segmentation files as a fallback."""

from __future__ import annotations

from pathlib import Path

import pytest

from mrsi_pipeline.io.config import (
    DEFAULT_CSV_SUFFIX,
    LEGACY_CSV_SUFFIX,
    PipelineConfig,
    discover_structure_tokens,
    resolve_csv_path,
    resolve_structure_path,
)
from mrsi_pipeline.pipeline import run_pipeline


def write_reduced(path: Path, pairs: dict[int, float]) -> Path:
    lines = ["mask_value tissue%"]
    lines += [f"{k} {v:.6f}" for k, v in sorted(pairs.items())]
    path.write_text("\n".join(lines) + "\n")
    return path


def _grid_csv(tmp_path, write_lcmodel_csv, scan="s01"):
    """2x2 grid (mask 1..4) with two metabolites."""
    metabs = ["NAA", "Cre+PCr"]
    subvoxels = [
        (12, 12, {m: (1.0, 5.0, 1.0) for m in metabs}),
        (13, 12, {m: (1.0, 5.0, 2.0) for m in metabs}),
        (12, 13, {m: (1.0, 5.0, 3.0) for m in metabs}),
        (13, 13, {m: (1.0, 5.0, 4.0) for m in metabs}),
    ]
    return write_lcmodel_csv(tmp_path / f"{scan}_r_subcort.csv", subvoxels, metabs)


def test_discovery_finds_reduced_only_regions(tmp_path, write_segmentation_txt):
    write_segmentation_txt(tmp_path / "s01_percentages_put.txt", [0.5, 0.2, 0.0, 0.9])
    write_reduced(tmp_path / "s01_thal_subvoxel_value_selection.txt", {2: 0.4})
    write_reduced(tmp_path / "s01_newloc_subvoxel_value_selection.txt", {3: 0.7})
    # Reserved tokens are still excluded even in reduced form.
    write_reduced(tmp_path / "s01_subcort_subvoxel_value_selection.txt", {1: 1.0})

    assert discover_structure_tokens(tmp_path, "s01") == ["put", "thal", "newloc"]


def test_percentages_preferred_over_reduced(tmp_path, write_segmentation_txt):
    full = write_segmentation_txt(tmp_path / "s01_percentages_put.txt", [0.5, 0.2, 0.0, 0.9])
    write_reduced(tmp_path / "s01_put_subvoxel_value_selection.txt", {1: 0.9})
    assert resolve_structure_path(tmp_path, "s01", "put") == full


def test_reduced_used_when_percentages_absent(tmp_path):
    reduced = write_reduced(tmp_path / "s01_put_subvoxel_value_selection.txt", {1: 0.9})
    assert resolve_structure_path(tmp_path, "s01", "put") == reduced


def test_reduced_is_zero_filled_to_grid(tmp_path, write_lcmodel_csv, write_segmentation_txt):
    _grid_csv(tmp_path, write_lcmodel_csv)
    # Only mask 1 and 4 carry tissue; 2 and 3 are absent -> 0.
    write_reduced(tmp_path / "s01_put_subvoxel_value_selection.txt", {1: 0.5, 4: 0.9})
    write_segmentation_txt(tmp_path / "s01_percentages_gm.txt", [0.8] * 4)
    write_segmentation_txt(tmp_path / "s01_percentages_wm.txt", [0.2] * 4)

    result = run_pipeline(PipelineConfig.from_scan_dir(tmp_path, "s01", metabolite_set="all"))
    tissue = result.segmentation.structures["put"]
    assert list(tissue.index) == [1, 2, 3, 4]
    assert tissue.loc[2] == 0.0 and tissue.loc[3] == 0.0
    row = result.results[result.results.metabolite == "NAA"].iloc[0]
    # Weighted over mask 1 (w0.5,r1) and mask 4 (w0.9,r4) only.
    assert row["n_in_structure"] == 2
    assert row["weighted_mean"] == pytest.approx((0.5 * 1 + 0.9 * 4) / 1.4)


def test_reduced_beyond_grid_errors(tmp_path, write_lcmodel_csv, write_segmentation_txt):
    _grid_csv(tmp_path, write_lcmodel_csv)
    write_reduced(tmp_path / "s01_put_subvoxel_value_selection.txt", {1: 0.5, 9: 0.9})
    write_segmentation_txt(tmp_path / "s01_percentages_gm.txt", [0.8] * 4)
    write_segmentation_txt(tmp_path / "s01_percentages_wm.txt", [0.2] * 4)
    with pytest.raises(ValueError, match="mask_value 9 but the grid has only 4"):
        run_pipeline(PipelineConfig.from_scan_dir(tmp_path, "s01"))


LC_HEADER = "Col , Row , NAA, NAA %SD, NAA/Cre+PCr\n12,12,1.0,5,1.0\n"
RESULTS_HEADER = "structure,metabolite,weighted_mean\nput,NAA,0.95\n"


def test_resolve_csv_prefers_plain_name(tmp_path):
    plain = tmp_path / "s01_r_subcort.csv"
    plain.write_text(LC_HEADER)
    assert resolve_csv_path(tmp_path, "s01", DEFAULT_CSV_SUFFIX) == plain
    # A request for the legacy suffix still finds the plain file.
    assert resolve_csv_path(tmp_path, "s01", LEGACY_CSV_SUFFIX) == plain


def test_resolve_csv_accepts_legacy_fixed_name(tmp_path):
    # testcsi53 was a one-off "_fixed" export; the default suffix still finds it.
    legacy = tmp_path / "s01_r_subcort_fixed.csv"
    legacy.write_text(LC_HEADER)
    assert resolve_csv_path(tmp_path, "s01", DEFAULT_CSV_SUFFIX) == legacy


def test_resolve_csv_accepts_any_name(tmp_path):
    # The CSV may be named anything; it's identified by its Col , Row header.
    odd = tmp_path / "whatever_export_v2.csv"
    odd.write_text(LC_HEADER)
    assert resolve_csv_path(tmp_path, "s01", DEFAULT_CSV_SUFFIX) == odd


def test_resolve_csv_ignores_program_written_csvs(tmp_path):
    lc = tmp_path / "scan_export.csv"
    lc.write_text(LC_HEADER)
    # Outputs this program writes into the same folder must not be mistaken
    # for the input fit table.
    (tmp_path / "results.csv").write_text(RESULTS_HEADER)
    (tmp_path / "qc.csv").write_text(RESULTS_HEADER)
    assert resolve_csv_path(tmp_path, "s01", DEFAULT_CSV_SUFFIX) == lc


def test_resolve_csv_errors_when_none(tmp_path):
    (tmp_path / "results.csv").write_text(RESULTS_HEADER)
    with pytest.raises(ValueError, match="no LCModel CSV found"):
        resolve_csv_path(tmp_path, "s01", DEFAULT_CSV_SUFFIX)


def test_resolve_csv_errors_when_ambiguous(tmp_path):
    (tmp_path / "one.csv").write_text(LC_HEADER)
    (tmp_path / "two.csv").write_text(LC_HEADER)
    with pytest.raises(ValueError, match="multiple LCModel CSVs"):
        resolve_csv_path(tmp_path, "s01", DEFAULT_CSV_SUFFIX)
