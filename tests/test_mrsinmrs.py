"""MRSinMRS checklist builder and Word writer (reporting/mrsinmrs.py)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from mrsi_pipeline.reporting import mrsinmrs as m

CONTROL = """ $LCMODL
 PPMST=     4.0000
 PPMEND=    0.2000
 DKNTMN=     0.05
 FILBAS='/x/y/slaser_30ms.basis'
 CHCOMB(1)='NAA+NAAG'
 CHCOMB(2)='Cre+PCr'
 ECCDON= .FALSE.
 $END
"""


def _regional(structures, snr=30.0, fwhm=0.04, passed=True):
    rows = []
    for s in structures:
        for met, crlb in (("NAA+NAAG", 2.0), ("Cre+PCr", 3.0), ("Glu", 6.0)):
            rows.append(dict(structure=s, metabolite=met, ratio_af=1.0, crlb_af=crlb, fwhm_af=fwhm,
                             snr_af=snr, quality_pass=passed))
    return pd.DataFrame(rows)


@pytest.fixture
def study(tmp_path):
    for scan, desc, snr in (("st1_4", "Cortical sLASER 30 CHESS", 30.0),
                            ("st1_6", "Cortical sLASER 30 CHESS", 40.0),
                            ("st1_8", "L Subcort sLASER 30 VAPOR", 12.0)):
        man = {"pipeline_version": "0.10.0", "mrs_core_version": "0.1.0",
               "acquisition": {"series_desc": desc, "te_ms": 30, "zerofill": 32, "coils": 32,
                               "info": {"manufacturer": "GE", "field_t": 3.0, "frequency_mhz": 127.8,
                                        "system_id": "SYS", "software": "28", "nex": 1, "psd": "slaser"}},
               "lcmodel": {"version": "LCModel (Version 6.3-1N)", "basis": "/b/our.basis"},
               "recon": {"ecc_reference": "smooth", "ecc_post_zerofill": True},
               "quality_gate": {"class": "cortical", "max_fwhm_ppm": 0.048, "min_snr": 25},
               "n_independent": {"source": "measured", "whole_grid": 99.0, "n_subvoxels": 99}}
        (tmp_path / f"{scan}_recon_manifest.json").write_text(json.dumps(man))
        _regional(["acc", "pcc"], snr=snr, passed=snr > 25).to_csv(
            tmp_path / f"{scan}_regional_results_all.csv", index=False)
        pd.DataFrame(dict(structure=["acc", "pcc"], metabolite="NAA", n_independent=[10.0, 20.0])).to_csv(
            tmp_path / f"{scan}_recon_results.csv", index=False)
        (tmp_path / f"{scan}_fits").mkdir()
        (tmp_path / f"{scan}_fits" / "a.CONTROL").write_text(CONTROL)
    # an unrelated study whose id shares the prefix must not be picked up
    (tmp_path / "st10_4_recon_manifest.json").write_text("{}")
    return tmp_path


def test_read_control():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.CONTROL"
        p.write_text(CONTROL)
        c = m.read_control(p)
    assert c["PPMST"] == 4.0 and c["PPMEND"] == 0.2 and c["DKNTMN"] == 0.05
    assert c["CHCOMB"] == ["NAA+NAAG", "Cre+PCr"] and c["ECCDON"] is False
    assert c["FILBAS"].endswith("slaser_30ms.basis")


def test_columns_group_repeats_and_range(study):
    check = m.build("st1", study)
    names = [c.name for c in check.columns]
    assert names == ["Cortical sLASER 30 CHESS", "L Subcort sLASER 30 VAPOR"]
    cort = check.columns[0]
    assert cort.scans == ["st1_4", "st1_6"]
    assert "S/N 30–40" in cort.values["4a"][0]
    assert cort.values["1a"] == ("3 T (127.800 MHz)", m.HEADER)
    assert "fit range 0.2–4 ppm" in cort.values["3d"][0] and "DKNTMN 0.05" in cort.values["3d"][0]
    assert "regional N_independent median 15.0" in cort.values["4c"][0]
    # every row present; site-only items say so
    assert set(cort.values) == {r[1] for r in m.ROWS}
    assert cort.values["2h"] == ("not recorded", m.NOT_RECORDED)
    assert any("no site profile" in n for n in check.notes)


def test_site_profile_protocol_match(study, tmp_path_factory):
    site = tmp_path_factory.mktemp("site") / "site.yaml"
    site.write_text(m.SITE_TEMPLATE)
    check = m.build("st1", study, site_path=site)
    cort, sub = check.columns
    assert cort.values["2g"][0].startswith("CHESS") and cort.values["2g"][1] == m.SITE
    assert sub.values["2g"][0].startswith("VAPOR")
    assert cort.values["2h"][1] == m.SITE
    # the study override is found without --site-profile
    (study / "st1_mrsinmrs_site.yaml").write_text("shimming: study shim\n")
    assert m.build("st1", study).columns[0].values["2h"] == ("study shim", m.SITE)


def test_no_outputs(tmp_path):
    with pytest.raises(ValueError):
        m.build("nothing", tmp_path)


def test_docx_round_trip(study, tmp_path):
    docx = pytest.importorskip("docx")
    from mrsi_pipeline.reporting.mrsinmrs_docx import write_docx
    out = write_docx(m.build("st1", study), tmp_path / "c.docx")
    table = docx.Document(str(out)).tables[0]
    hdr = [c.text for c in table.rows[0].cells][1:]
    assert hdr[0].startswith("Cortical sLASER 30 CHESS") and hdr[1].startswith("L Subcort sLASER 30 VAPOR")
    texts = [r.cells[0].text for r in table.rows]
    assert "1. Hardware" in texts and "4. Data quality" in texts
    assert len(table.rows) == 1 + 4 + len(m.ROWS)


def test_protocol_entries_merge_per_key():
    site = {"protocols": [{"match": "*CHESS*", "water_suppression": "CHESS"},
                          {"match": "*sLASER*", "sequence": "sLASER"},
                          {"match": "*", "sequence": "CHECK", "water_suppression": "CHECK"}]}
    assert m._protocol(site, "Cortical sLASER 30 CHESS") == {
        "match": "*CHESS*", "water_suppression": "CHESS", "sequence": "sLASER"}
    assert m._protocol(site, "R_Subcort_sLASER_30")["water_suppression"] == "CHECK"
    assert m._protocol(site, "R_Subcort_sLASER_30")["sequence"] == "sLASER"


# ---- browser builder (2026-11-03) ---------------------------------------------

@pytest.fixture(autouse=True)
def _no_global_site(tmp_path_factory, monkeypatch):
    """A site profile in the real ~/.config must not leak into these tests."""
    monkeypatch.setattr(m, "GLOBAL_SITE", tmp_path_factory.mktemp("cfg") / "none.yaml")


def test_column_keys_and_series(study):
    c = m.build("st1", study)
    assert [x.key for x in c.columns] == ["mrsi:st1_4", "mrsi:st1_8"]
    assert c.columns[0].series_desc == "Cortical sLASER 30 CHESS"


def test_edits_apply_revert_and_feed_the_site(study):
    c = m.build("st1", study)
    m.save_edits(study, "st1", {"mrsi:st1_4": {"1c": "GE UHP (header software 28)", "2h": "HOS shim"}},
                 site_items=[("mrsi:st1_4", "1c"), ("mrsi:st1_4", "2g")], check=c)
    c2 = m.build("st1", study)
    assert c2.column("mrsi:st1_4").values["1c"] == ("GE UHP (header software 28)", m.EDITED)
    assert c2.column("mrsi:st1_4").values["2h"] == ("HOS shim", m.EDITED)
    # the site value loses the header part, so the other column shows it once
    other = c2.column("mrsi:st1_8").values["1c"][0]
    assert other == "GE UHP (header software 28)"
    # a protocol edit (2g) needs its text in the edits: none given here, so no entry
    own = m.load_site(m.study_profile_path(study, "st1"))
    assert own["manufacturer_model"] == "GE UHP" and "protocols" not in own
    # a protocol item goes to an entry matching that column's series description
    m.save_edits(study, "st1", {"mrsi:st1_8": {"2g": "VAPOR, 8 pulses"}}, site_items=[("mrsi:st1_8", "2g")], check=c2)
    own = m.load_site(m.study_profile_path(study, "st1"))
    assert own["protocols"][0] == {"match": "L Subcort sLASER 30 VAPOR", "water_suppression": "VAPOR, 8 pulses"}
    # an emptied cell reverts to the generated text
    m.save_edits(study, "st1", {"mrsi:st1_4": {"2h": ""}})
    assert m.build("st1", study).column("mrsi:st1_4").values["2h"][1] != m.EDITED


def test_study_profile_lays_over_the_site_profile(study, tmp_path_factory):
    site = tmp_path_factory.mktemp("site") / "site.yaml"
    site.write_text(m.SITE_TEMPLATE)
    m.study_profile_path(study, "st1").write_text("shimming: study shim\n")
    c = m.build("st1", study, site_path=site)
    col = c.columns[0]
    assert col.values["2h"] == ("study shim", m.SITE)
    assert col.values["2g"][0].startswith("CHESS (3 pulses")        # still from the site profile


def _png(path):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, np.zeros((8, 8)))
    return path


def test_figures_composition_methods_and_docx(study, tmp_path):
    docx = pytest.importorskip("docx")
    from mrsi_pipeline.reporting.mrsinmrs_docx import write_docx
    _png(study / "9901_figures" / "st1_4_panelA.png")
    _png(study / "st1_4_regions" / "st1_4_acc.png")
    (study / "st1_4_regions" / "st1_4_acc.pdf").write_bytes(b"%PDF")
    c = m.build("st1", study)
    cand = m.figure_candidates(c, study)
    assert [f["id"] for f in cand["mrsi:st1_4"]["2b"]] == ["st1_4:panelA"]
    assert [f["id"] for f in cand["mrsi:st1_4"]["4d"]] == ["st1_4:fit:acc"]
    (study / "st1_svs9_composition.csv").write_text(
        "region,fraction\ngm,0.6\nwm,0.3\ncsf,0.1\nacc,0.45\nput,0.0\n\nbox_mm,20x20x20\nvolume_ml,8.0\n")
    header, rows = m.svs_composition_table(study, "st1", ["svs9"])
    assert header == ["Region", "svs9"] and rows[0] == ["box", "20x20x20 mm, 8.0 mL"]
    assert ["GM", "60 %"] in rows and ["acc", "45 %"] in rows and not any(r[0] == "put" for r in rows)
    text = m.methods_text(c, ["mrsi:st1_4"])
    assert "3 T (127.800 MHz)" in text and ": ." not in text and ";." not in text
    figs = {"mrsi:st1_4": {"2b": cand["mrsi:st1_4"]["2b"], "4d": cand["mrsi:st1_4"]["4d"]}}
    p = m.next_docx_path(study, "st1")
    write_docx(c, p, columns=["mrsi:st1_4"], figures=figs, composition=(header, rows), methods=text)
    assert m.next_docx_path(study, "st1").name.endswith("_2.docx")           # never overwrites
    d = docx.Document(str(p))
    assert len(d.inline_shapes) == 2 and len(d.tables[0].columns) == 2
    cells = [r.cells[1].text for r in d.tables[0].rows]
    assert any(t.endswith("(Fig. 1)") for t in cells) and any(t.endswith("(Fig. 2)") for t in cells)
    heads = [x.text for x in d.paragraphs if x.style.name.startswith("Heading")]
    assert "Table 2. Single-voxel tissue composition" in heads and "Methods" in heads


def test_web_builder_routes(study):
    pytest.importorskip("docx")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mrsi_pipeline.web.app import create_app
    client = TestClient(create_app(None, study))
    page = client.get("/study/st1/mrsinmrs")
    assert page.status_code == 200 and 'data-key="mrsi:st1_4"' in page.text
    body = {"edits": {"mrsi:st1_4": {"1e": "dielectric pad"}}, "site_items": [],
            "selection": {"columns": ["mrsi:st1_4"], "figures": {}, "composition": [], "methods": True},
            "methods_text": "", "methods_edited": False}
    assert client.post("/study/st1/mrsinmrs/save", json=body).json() == {"ok": True}
    assert m.load_selection(study, "st1")["columns"] == ["mrsi:st1_4"]
    r = client.post("/study/st1/mrsinmrs.docx", json=body)
    assert r.status_code == 200 and r.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.wordprocessingml")
    assert (study / r.headers["content-disposition"].split('"')[1]).is_file()


def test_svs_column_reports_only_the_chosen_voxels(study):
    res = []
    for v, snr in (("svs9", 20.0), ("svs10", 40.0), ("svs11", 30.0)):
        for met in ("NAA+NAAG", "Cre+PCr"):
            res.append(dict(structure=v, metabolite=met, ratio_af=1.0, crlb_af=3.0, fwhm_af=0.03, snr_af=snr,
                            quality_pass=True))
    pd.DataFrame(res).to_csv(study / "st1_svs_results.csv", index=False)
    c = m.build("st1", study)
    col = next(x for x in c.columns if x.kind == "SVS")
    assert col.scans == ["svs9", "svs10", "svs11"] == col.all_scans          # natural order
    assert "S/N 20–40" in col.values["4a"][0]
    c2 = m.build("st1", study, voxels={col.key: ["svs11", "svs9"]})
    col2 = c2.column(col.key)
    assert col2.scans == ["svs9", "svs11"] and col2.all_scans == col.all_scans
    assert "S/N 20–30" in col2.values["4a"][0] and "0 of 2 voxels" in col2.values["4b"][0]
    assert m.build("st1", study, voxels={col.key: []}).column(col.key).scans == col.scans   # empty = all


def test_web_voxel_change_drops_stale_edits(study):
    pytest.importorskip("docx")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mrsi_pipeline.web.app import create_app
    pd.DataFrame([dict(structure=v, metabolite="Cre+PCr", ratio_af=1.0, crlb_af=3.0, fwhm_af=0.03, snr_af=30.0,
                       quality_pass=True) for v in ("svs9", "svs10")]).to_csv(study / "st1_svs_results.csv", index=False)
    key = next(x for x in m.build("st1", study).columns if x.kind == "SVS").key
    client = TestClient(create_app(None, study))
    sel = {"columns": [], "figures": {}, "composition": ["svs10"], "methods": False}
    body = {"edits": {key: {"2c": "hand-written sizes", "1e": "pad"}}, "site_items": [],
            "selection": {**sel, "svs_voxels": {key: ["svs9", "svs10"]}}}
    client.post("/study/st1/mrsinmrs/save", json=body)
    assert m.build("st1", study).column(key).values["2c"] == ("hand-written sizes", m.EDITED)
    body = {"edits": {}, "site_items": [], "selection": {**sel, "svs_voxels": {key: ["svs9"]}}}
    client.post("/study/st1/mrsinmrs/save", json=body)
    col = m.build("st1", study, voxels={key: ["svs9"]}).column(key)
    assert col.values["2c"][1] != m.EDITED and col.values["1e"] == ("pad", m.EDITED)   # only the voxel items go
    page = client.get("/study/st1/mrsinmrs").text
    assert 'value="svs9" checked>' in page and 'value="svs10" >' in page     # the picker shows the choice


def test_scanner_model_comes_from_the_exam_dicom_not_the_system_id(tmp_path):
    """The P-file has only the site's system ID ('No2', 'CNIMRI'); the DICOM series of the
    same exam carry the model and the full release (GE zips each series)."""
    import io
    import zipfile

    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("x", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Manufacturer, ds.ManufacturerModelName = "GE MEDICAL SYSTEMS", "SIGNA Premier"
    ds.SoftwareVersions = ["30", "LX", "SIGNA_LX1.MR30.1_R01B_2430.c"]
    ds.SOPClassUID = meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    (tmp_path / "1Plane Loc").mkdir()
    with zipfile.ZipFile(tmp_path / "1Plane Loc" / "123_1_1.dicom.zip", "w") as z:
        z.writestr("123_1_1/i0001.dcm", buf.getvalue())
    m.exam_scanner.cache_clear()
    sc = m.exam_scanner(tmp_path)
    assert sc == {"manufacturer": "GE MEDICAL SYSTEMS", "model": "SIGNA Premier", "software": "MR30.1_R01B_2430.c"}
    info = {"system_id": "No2", "software": "30"}
    assert m._model_text(sc, info, {"manufacturer_model": "GE UHP"}) == \
        ("SIGNA Premier, software MR30.1_R01B_2430.c", m.HEADER)       # the exam beats the site guess
    assert m._model_text({}, info, {}) == ("model not in the header; software 30", m.HEADER)
    assert m._software_release(["28", "LX", "MR Software release:RX28.0_R04_UHP3T_2111.a"]) == \
        "RX28.0_R04_UHP3T_2111.a"
    assert m._vendor(sc) == "GE"


def test_svs_software_version_is_the_fits_not_the_writers(tmp_path):
    """3a of an SVS column names the version that fitted the voxels (from the SVS
    manifest), not the version writing the checklist (0.12.1 fix)."""
    import json

    from mrsi_pipeline import __version__
    from mrsi_pipeline.reporting.mrsinmrs import _svs_pipeline_version

    man = tmp_path / "s1_svs_manifest.json"
    assert _svs_pipeline_version(tmp_path, "s1", ["svs9"]) == "(version not recorded)"
    man.write_text(json.dumps({"pipeline_version": "0.11.7", "voxels": {"svs9": {}}}))
    assert _svs_pipeline_version(tmp_path, "s1", ["svs9"]) == "0.11.7"   # old manifest
    man.write_text(json.dumps({"pipeline_version": __version__, "voxels": {
        "svs9": {"pipeline_version": "0.11.7"}, "svs10": {"pipeline_version": __version__}}}))
    assert _svs_pipeline_version(tmp_path, "s1", ["svs9"]) == "0.11.7"
    assert _svs_pipeline_version(tmp_path, "s1", ["svs10"]).startswith(f"{__version__} (mrs-core")
    assert _svs_pipeline_version(tmp_path, "s1", ["svs9", "svs10"]).startswith("0.11.7 / ")
