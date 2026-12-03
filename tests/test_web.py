"""Web GUI (Phase 1 read-only viewer) — gated on the optional `web` extra."""

from __future__ import annotations

import zipfile

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from mrsi_pipeline.web.app import create_app  # noqa: E402
from mrsi_pipeline.web.discovery import list_studies  # noqa: E402

PNG = bytes.fromhex(  # 1x1 PNG, so the file is a real image the browser can load
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000d49444154789c636060606000000005000156dd8d3b0000000049454e44ae426082"
)


@pytest.fixture
def out_tree(tmp_path):
    """A minimal output tree: one study 'demo' (exam 20099) with MRSI + SVS + figures."""
    root = tmp_path / "GUI_output"
    root.mkdir()
    (root / "demo_8_1_r_subcort.csv").write_text("Col ,Row ,NAA,NAA %SD\n9,6,4.2,14\n")
    (root / "demo_8_1_regional_results.csv").write_text("structure,NAA\npcc,4.2\n")
    (root / "demo_svs_results.csv").write_text(
        "structure,metabolite,ratio_af\nsvs1,NAA,1.6\n")
    (root / "demo_svs1_composition.csv").write_text("tissue,frac\ngm,0.6\n")
    regions = root / "demo_8_1_regions"; regions.mkdir()
    (regions / "demo_8_1_acc.pdf").write_bytes(b"%PDF-1.4 region")
    (regions / "demo_8_1_acc.csv").write_text("metabolite,conc\nNAA,4.2\n")
    (regions / "demo_8_1_acc.RAW").write_bytes(b"bulky intermediate")  # must NOT be bundled
    (root / "demo_seg").mkdir()
    svs = root / "demo_svs"; svs.mkdir()
    (svs / "demo_svs1.pdf").write_bytes(b"%PDF-1.4 fake")
    figs = root / "20099_figures"; figs.mkdir()
    (figs / "20099_panelA.png").write_bytes(PNG)
    (figs / "demo_8_1_panelC.png").write_bytes(PNG)
    (figs / "demo_8_1_panelCE.png").write_bytes(PNG)   # spectra over segmentation
    return root


@pytest.fixture
def client(out_tree):
    return TestClient(create_app(None, out_tree))


def test_index_lists_the_study(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "/study/demo" in r.text


def test_discovery_finds_mrsi_svs_and_figures(out_tree):
    (studies,) = list_studies(None, out_tree)
    assert studies.base == "demo"
    assert studies.mrsi_fits == ["demo_8_1"]
    assert studies.has_svs is True
    assert studies.figures_dir == "20099_figures"


def test_figure_pngs_include_panel_ce(out_tree):
    from mrsi_pipeline.web.discovery import figure_pngs
    names = [p.name for p in figure_pngs(out_tree, "20099_figures", "demo")]
    assert "demo_8_1_panelCE.png" in names
    assert "20099_panelA.png" in names


def test_each_mrsi_series_and_voxel_gets_its_own_line_and_gallery_row(out_tree):
    from mrsi_pipeline.web.discovery import scan_figures, svs_voxels
    figs = out_tree / "20099_figures"
    (out_tree / "demo_6_1_r_subcort.csv").write_text("Col ,Row ,NAA\n9,6,4.2\n")
    (figs / "demo_6_1_panelA.png").write_bytes(PNG)
    (figs / "20099_svs1_box.png").write_bytes(PNG)
    (figs / "20099_svs1_megre.png").write_bytes(PNG)
    # Two series now: the exam-named panel A belongs to neither of them.
    assert "panelA" not in scan_figures(out_tree, "20099_figures", "demo_8_1")
    assert scan_figures(out_tree, "20099_figures", "demo_8_1", only_scan=True)["panelA"].name \
        == "20099_panelA.png"
    assert scan_figures(out_tree, "20099_figures", "demo_6_1")["panelA"].name == "demo_6_1_panelA.png"
    (v,) = svs_voxels(out_tree, "20099_figures", "demo")
    assert v["label"] == "demo_SVS1"
    assert {"fit", "composition", "box", "megre"} <= set(v) and "seg" not in v


def test_repeated_svs_series_keep_their_own_figures(out_tree):
    # troy: svs3_1, svs3_2 (one series acquired twice), svs4. Each repeat keeps its
    # own box; a repeat without one borrows its sibling's (same prescription).
    from mrsi_pipeline.web.discovery import svs_voxels
    figs, svs = out_tree / "20099_figures", out_tree / "demo_svs"
    for ident in ("3_1", "3_2", "4", "10"):
        (svs / f"demo_svs{ident}.pdf").write_bytes(b"%PDF-1.4")
    for ident in ("3_1", "4", "10"):
        (figs / f"20099_svs{ident}_box.png").write_bytes(PNG)
    (figs / "20099_svs3_1_seg.png").write_bytes(PNG)
    rows = {v["ident"]: v for v in svs_voxels(out_tree, "20099_figures", "demo")}
    assert list(rows) == ["1", "3_1", "3_2", "4", "10"]
    assert rows["3_1"]["box"].name == "20099_svs3_1_box.png"
    assert rows["3_2"]["box"].name == "20099_svs3_1_box.png"       # borrowed
    assert rows["3_2"]["seg"].name == "20099_svs3_1_seg.png"
    assert rows["4"]["box"].name == "20099_svs4_box.png"
    assert rows["10"]["box"].name == "20099_svs10_box.png"
    assert "box" not in rows["1"]


def test_spf_fits_are_found_beside_svs(out_tree):
    # The SVS path names an SPF fit <base>_spf14.pdf; its box view stays _svs14_box.
    from mrsi_pipeline.web.discovery import svs_voxels
    (out_tree / "demo_svs" / "demo_spf14.pdf").write_bytes(b"%PDF-1.4")
    (out_tree / "20099_figures" / "20099_svs14_box.png").write_bytes(PNG)
    rows = {v["ident"]: v for v in svs_voxels(out_tree, "20099_figures", "demo")}
    assert rows["14"]["fit"].name == "demo_spf14.pdf"
    assert rows["14"]["box"].name == "20099_svs14_box.png"
    assert rows["14"]["label"] == "demo_SPF14"


def test_study_page_has_fits_svs_and_figures(client):
    r = client.get("/study/demo")
    assert r.status_code == 200
    assert "/results/demo_8_1" in r.text          # MRSI fit link
    assert "demo_svs1.pdf" in r.text              # SVS fit PDF
    assert "20099_panelA.png" in r.text           # figure panel


def test_results_and_svs_tables_render(client):
    assert client.get("/results/demo_8_1").status_code == 200
    assert "4.2" in client.get("/results/demo_8_1").text
    assert client.get("/svs/demo").status_code == 200


def test_file_serves_within_the_tree_and_blocks_traversal(client):
    ok = client.get("/file", params={"path": "20099_figures/20099_panelA.png"})
    assert ok.status_code == 200 and ok.headers["content-type"] == "image/png"
    assert client.get("/file", params={"path": "../../etc/passwd"}).status_code == 404
    assert client.get("/file", params={"path": "does/not/exist.png"}).status_code == 404


def test_bundle_zip_contains_the_artifacts(client):
    r = client.get("/study/demo/bundle.zip")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    names = zipfile.ZipFile(__import__("io").BytesIO(r.content)).namelist()
    assert "demo/demo_8_1_r_subcort.csv" in names
    assert "demo/demo_svs_results.csv" in names
    assert "demo/demo_svs1.pdf" in names
    assert "demo/20099_panelA.png" in names
    # SVS composition + the regional spectra (grouped), but not the RAW intermediate
    assert "demo/demo_svs1_composition.csv" in names
    assert "demo/demo_8_1_regions/demo_8_1_acc.pdf" in names
    assert "demo/demo_8_1_regions/demo_8_1_acc.csv" in names
    assert not any(n.endswith(".RAW") for n in names)


def test_missing_study_and_fit_are_404(client):
    assert client.get("/study/nope").status_code == 404
    assert client.get("/results/nope_1").status_code == 404
    assert client.get("/svs/nope").status_code == 404


def test_study_page_offers_regional_pdfs_under_each_mrsi_fit(client):
    r = client.get("/study/demo")
    assert "demo_8_1_regions/demo_8_1_acc.pdf" in r.text   # regional LCModel fit
    assert ">acc<" in r.text                                # labelled by region
    assert "/regional/demo_8_1?back=demo" in r.text        # regional table page


def test_study_page_offers_svs_composition_csvs(client):
    r = client.get("/study/demo")
    assert "demo_svs1_composition.csv" in r.text


def test_table_renders_any_csv_in_the_tree_and_only_csv(client):
    r = client.get("/table", params={"path": "demo_svs1_composition.csv", "back": "demo"})
    assert r.status_code == 200 and "gm" in r.text
    assert client.get("/table", params={"path": "demo_svs/demo_svs1.pdf"}).status_code == 404
    assert client.get("/table", params={"path": "../../etc/passwd"}).status_code == 404


def test_exam_named_panel_ce_from_a_gui_export_is_listed(out_tree):
    from mrsi_pipeline.web.discovery import figure_pngs
    figs = out_tree / "20099_figures"
    (figs / "demo_8_1_panelCE.png").unlink()
    (figs / "20099_panelCE.png").write_bytes(PNG)
    names = [p.name for p in figure_pngs(out_tree, "20099_figures", "demo")]
    assert "20099_panelCE.png" in names


def test_two_raw_folders_with_one_study_name_are_flagged(tmp_path):
    """list_studies keeps the first folder of a name; the second would share its
    outputs, so the study list warns (CNI admin review, 2026-12-03)."""
    import gzip

    def pz(p, exam, series):
        p.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "w") as z:
            z.writestr(f"{exam}_{series}_1_pfile.7/P{10000 + series}.7.gz", gzip.compress(b"P"))

    data = tmp_path / "MRS_data"
    pz(data / "cni" / "spectrowips" / "testcsi53" / "32599" / "acq" / "32599_5_1_pfile.7.zip", 32599, 5)
    pz(data / "copy" / "spectrowips" / "testcsi53" / "32599" / "acq" / "32599_5_1_pfile.7.zip", 32599, 5)
    pz(data / "cni" / "spectrowips" / "testcsi57" / "unknown" / "acq" / "34812_11_1_pfile.7.zip", 34812, 11)
    out = tmp_path / "GUI_output"
    out.mkdir()
    views = {v.base: v for v in list_studies(data, out)}
    assert set(views) == {"testcsi53", "testcsi57"}
    assert len(views["testcsi53"].duplicates) == 1 and not views["testcsi57"].duplicates
    page = TestClient(create_app(data, out)).get("/").text
    assert "Two raw folders share a study name" in page and "⚠ duplicate" in page
