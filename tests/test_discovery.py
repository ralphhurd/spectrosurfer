"""Auto-discovery of arbitrary anatomical regions by file token."""

from __future__ import annotations

from mrsi_pipeline.io.config import PipelineConfig, detect_scan_id, discover_structure_tokens
from mrsi_pipeline.pipeline import run_pipeline


def test_detect_scan_id_and_exam(tmp_path):
    from mrsi_pipeline.imaging.discover import detect_exam

    (tmp_path / "testcsi25_r_subcort.csv").write_text("Col , Row\n")
    (tmp_path / "25364_2_1.dicom").mkdir()
    (tmp_path / "25364_4_1_pfile.7").mkdir()
    assert detect_scan_id(tmp_path) == "testcsi25"
    assert detect_exam(tmp_path) == "25364"


def test_detect_scan_id_fallbacks(tmp_path):
    (tmp_path / "sub7_percentages_put.txt").write_text("mask_value tissue%\n1 0.5\n")
    assert detect_scan_id(tmp_path) == "sub7"
    (tmp_path / "sub7_percentages_put.txt").unlink()
    (tmp_path / "sub7_thal_subvoxel_value_selection.txt").write_text("mask_value tissue%\n1 0.5\n")
    assert detect_scan_id(tmp_path) == "sub7"
    assert detect_scan_id(tmp_path / "nope") is None


def _scan_with_regions(tmp_path, write_lcmodel_csv, write_segmentation_txt, tokens):
    scan = "s01"
    metabs = ["NAA", "Cre+PCr"]
    subvoxels = [
        (12, 12, {m: (1.0, 5.0, 1.0) for m in metabs}),
        (13, 12, {m: (1.0, 5.0, 2.0) for m in metabs}),
        (12, 13, {m: (1.0, 5.0, 3.0) for m in metabs}),
        (13, 13, {m: (1.0, 5.0, 4.0) for m in metabs}),
    ]
    write_lcmodel_csv(tmp_path / f"{scan}_r_subcort.csv", subvoxels, metabs)
    for token in tokens:
        write_segmentation_txt(tmp_path / f"{scan}_percentages_{token}.txt", [0.5, 0.2, 0.0, 0.9])
    return tmp_path, scan


def test_discover_excludes_reserved_and_labels_by_token(
    tmp_path, write_lcmodel_csv, write_segmentation_txt
):
    # An arbitrary region "newloc" alongside a known one and reserved files.
    _scan_with_regions(
        tmp_path, write_lcmodel_csv, write_segmentation_txt,
        ["put", "newloc", "gm", "wm", "subcort"],
    )
    tokens = discover_structure_tokens(tmp_path, "s01")
    # Known region first, arbitrary one after; gm/wm/subcort excluded.
    assert tokens == ["put", "newloc"]


def test_pipeline_reports_arbitrary_region(
    tmp_path, write_lcmodel_csv, write_segmentation_txt
):
    _scan_with_regions(
        tmp_path, write_lcmodel_csv, write_segmentation_txt, ["newlocation", "gm", "wm"]
    )
    cfg = PipelineConfig.from_scan_dir(tmp_path, "s01", metabolite_set="all")
    result = run_pipeline(cfg)
    # gm/wm present -> the synthesised wm75 WM reference accompanies the region.
    assert set(result.results["structure"]) == {"newlocation", "wm75"}
    # NAA ratio present and finite for the discovered region.
    row = result.results[result.results.metabolite == "NAA"].iloc[0]
    assert row["structure"] == "newlocation"
    assert row["n_in_structure"] == 3


def test_from_scan_dir_errors_when_no_regions(tmp_path, write_lcmodel_csv):
    write_lcmodel_csv(
        tmp_path / "s01_r_subcort.csv",
        [(12, 12, {"NAA": (1, 5, 1), "Cre+PCr": (1, 5, 1)})],
        ["NAA", "Cre+PCr"],
    )
    try:
        PipelineConfig.from_scan_dir(tmp_path, "s01")
    except ValueError as exc:
        assert "no 's01_percentages_" in str(exc)
        # Error shows the absolute location searched, not a relative fragment.
        assert str(tmp_path) in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for missing region files")


def test_from_scan_dir_expands_user_path(tmp_path, monkeypatch, write_lcmodel_csv, write_segmentation_txt):
    # A "~"-based path is expanded relative to HOME.
    monkeypatch.setenv("HOME", str(tmp_path))
    _scan_with_regions(tmp_path, write_lcmodel_csv, write_segmentation_txt, ["put", "gm", "wm"])
    cfg = PipelineConfig.from_scan_dir("~", "s01")
    assert cfg.csv_path.is_absolute()
    assert "put" in cfg.structure_paths
