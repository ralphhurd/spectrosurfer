"""Browser regional results: Core / Alternate / All, and flagged rows shown."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from mrsi_pipeline.web.app import create_app  # noqa: E402
from mrsi_pipeline.web.discovery import select_metabolites  # noqa: E402

HEADER = ("structure,metabolite,ratio_af,crlb_af,fwhm_af,snr_af,n_voxels,effective_voxels,"
          "quality_class,quality_pass,quality_note\n")


def _rows(names, region="acc", ok=True):
    note = "" if ok else "FWHM 0.060 >= 0.048"
    return "".join(f"{region},{m},1.0,5,0.05,20,10,6.0,cortical,{ok},{note}\n" for m in names)


@pytest.fixture
def client(tmp_path):
    core = ["NAA", "Gln", "Glu", "GPC+Pch", "MYO"]
    allm = core + ["Lac", "GSH", "Cre+PCr", "NAA+NAAG"]
    (tmp_path / "s_8_regional_results.csv").write_text(
        HEADER + _rows(core) + _rows(core, "wm75", ok=False))
    (tmp_path / "s_8_regional_results_all.csv").write_text(
        HEADER + _rows(allm) + _rows(allm, "wm75", ok=False))
    (tmp_path / "t_8_regional_results.csv").write_text(HEADER + _rows(core))  # core only
    return TestClient(create_app(None, tmp_path))


def _metabolites(page):
    return {m for m in ("NAA", "Gln", "Glu", "GPC+Pch", "MYO", "Lac", "GSH", "NAA+NAAG",
                        "Cre+PCr") if f"<td>{m}</td>" in page}


def test_core_is_the_default(client):
    page = client.get("/regional/s_8?back=s").text
    assert _metabolites(page) == {"NAA", "Gln", "Glu", "GPC+Pch", "MYO"}
    assert 'value="core" checked' in page


def test_all_shows_every_metabolite_but_the_denominator(client):
    page = client.get("/regional/s_8?set=all").text
    assert {"Lac", "GSH", "NAA+NAAG"} <= _metabolites(page)
    assert "<td>Cre+PCr</td>" not in page


def test_alternate_takes_a_typed_list_case_insensitively(client):
    page = client.get("/regional/s_8?set=alt&alt=lac,%20gsh").text
    assert _metabolites(page) == {"Lac", "GSH"}


def test_an_unknown_alternate_name_is_reported_not_guessed(client):
    page = client.get("/regional/s_8?set=alt&alt=Lac,Xyz").text
    assert "not in this table: Xyz" in page and "<table" not in page


def test_flagged_rows_are_marked_and_keep_their_values(client):
    page = client.get("/regional/s_8").text
    assert page.count('class="flagged"') == 5          # wm75, five core metabolites
    assert "⚑" in page and "FWHM 0.060 &gt;= 0.048" in page


def test_csv_download_is_what_is_shown(client):
    r = client.get("/regional/s_8/csv?set=alt&alt=Lac")
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("structure,metabolite") and len(lines) == 3   # acc + wm75
    assert "attachment" in r.headers["content-disposition"]


def test_core_only_study_says_how_to_get_the_rest(client):
    page = client.get("/regional/t_8?set=all").text
    assert "mrsi-refresh" in page


def test_select_metabolites_rules():
    avail = ["NAA", "Glu", "Lac", "Cre+PCr"]
    assert select_metabolites(avail, "core")[0] == ["NAA", "Glu"]
    assert select_metabolites(avail, "all")[0] == ["NAA", "Glu", "Lac"]
    assert select_metabolites(avail, "alt", "LAC")[0] == ["Lac"]
    assert select_metabolites(avail, "alt", "")[1]


def test_the_page_has_a_download_button_for_what_is_shown(client):
    page = client.get("/regional/s_8?set=alt&alt=Lac,GSH").text
    assert 'class="button download"' in page
    assert "/regional/s_8/csv?set=alt&alt=Lac%2CGSH" in page
    assert 'class="button download"' not in client.get("/regional/s_8?set=alt&alt=Xyz").text
