"""The single-voxel manifest: where a study outside the data root came from (RH, 2026-11-10:
a downloaded outside study on the desktop showed no box views and an empty MRSinMRS)."""
import json

import pytest

from mrsi_pipeline.svs.cli import read_svs_manifest, write_svs_manifest


def test_manifest_records_source_exam_and_merges_per_voxel(tmp_path):
    src = tmp_path / "NAC_1"
    staged = tmp_path / "staged"
    (staged / "18671_4_1_pfile.7").mkdir(parents=True)
    src.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    write_svs_manifest(out, "NAC_1", src, staged, ["svs4", "svs5"])
    write_svs_manifest(out, "NAC_1", src, staged, ["svs5"], exclude_coils=[3, 1])   # a --series rerun
    m = read_svs_manifest(out, "NAC_1")
    assert m["data_dir"] == str(src) and m["exam"] == "18671" and m["figures_dir"] == "18671_figures"
    from mrsi_pipeline import __version__ as v
    assert m["voxels"] == {"svs4": {"exclude_coils": None, "pipeline_version": v},
                           "svs5": {"exclude_coils": [1, 3], "pipeline_version": v}}
    assert read_svs_manifest(out, "other") == {}


def test_output_only_study_finds_its_exam_figures_through_the_manifest(tmp_path):
    pytest.importorskip("pandas")
    from mrsi_pipeline.web.discovery import list_studies
    out = tmp_path / "out"
    (out / "18671_figures").mkdir(parents=True)
    (out / "18671_figures" / "18671_svs4_box.png").write_bytes(b"png")
    (out / "NAC_1_svs_results.csv").write_text("structure,metabolite\nsvs4,NAA\n")
    (out / "NAC_1_svs_manifest.json").write_text(json.dumps(
        {"data_dir": str(tmp_path / "gone"), "exam": "18671", "voxels": {}}))
    v = next(s for s in list_studies(tmp_path / "no_data_root", out) if s.base == "NAC_1")
    assert v.exam == "18671" and v.figures_dir == "18671_figures"


def test_study_page_shows_prescription_screenshots_from_the_source_folder(tmp_path):
    """RH 2026-11-10: the scanner screenshots left in the study folder go on the study page;
    a TIFF with a same-name JPEG is listed once, a TIFF alone is served as PNG, and the
    route serves nothing but the listed images."""
    pytest.importorskip("fastapi")
    PIL = pytest.importorskip("PIL.Image")
    from fastapi.testclient import TestClient

    from mrsi_pipeline.web.app import create_app
    src = tmp_path / "NAC_1"
    src.mkdir()
    PIL.new("RGB", (8, 8)).save(src / "Bilat_ACC.jpg")
    PIL.new("RGB", (8, 8)).save(src / "Bilat_ACC.tiff")
    PIL.new("RGB", (8, 8)).save(src / "L_caudate.tiff")
    (src / "P1.7").write_bytes(b"x")
    out = tmp_path / "out"
    out.mkdir()
    (out / "NAC_1_svs_results.csv").write_text("structure,metabolite\nsvs4,NAA\n")
    write_svs_manifest(out, "NAC_1", src, src, ["svs4"])
    c = TestClient(create_app(None, out))
    page = c.get("/study/NAC_1").text
    assert "name=Bilat_ACC.jpg" in page and "name=L_caudate.tiff" in page and "Bilat_ACC.tiff" not in page
    r = c.get("/study/NAC_1/source-image", params={"name": "L_caudate.tiff"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    for bad in ("P1.7", "../out/NAC_1_svs_results.csv", "Bilat_ACC.tiff"):
        assert c.get("/study/NAC_1/source-image", params={"name": bad}).status_code == 404
