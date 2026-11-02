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
