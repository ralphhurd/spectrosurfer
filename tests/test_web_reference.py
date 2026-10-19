"""Web: the study page's Reference form, the regional highlights, and path safety."""
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from mrsi_pipeline.web.app import create_app  # noqa: E402


@pytest.fixture
def setup(tmp_path):
    f = pd.DataFrame({"structure": ["acc", "acc", "wm75"], "metabolite": ["NAA", "Glu", "NAA"],
                      "ratio_af": [1.1, 0.9, 1.3], "crlb_af": [2.0, 5.0, 2.0],
                      "conc_mM_est": [10.0, 8.0, 9.0], "quality_pass": [True] * 3})
    for name in ("s_8_regional_results.csv", "s_8_regional_results_all.csv"):
        f.to_csv(tmp_path / name, index=False)
    (tmp_path / "references").mkdir()
    pd.DataFrame({"structure": ["acc", "acc", "wm75"], "metabolite": ["NAA", "Glu", "NAA"],
                  "mM": [9.5, 7.9, 9.05]}).to_csv(tmp_path / "references" / "control.csv",
                                                  index=False)
    return TestClient(create_app(None, tmp_path)), tmp_path


def test_post_applies_the_reference_and_the_regional_page_highlights(setup):
    client, root = setup
    r = client.post("/reference/s", data={"kind": "table", "table": "control.csv"},
                    follow_redirects=False)
    assert r.status_code == 303 and "beyond" in r.headers["location"]
    out = pd.read_csv(root / "s_8_regional_results_all.csv")
    assert list(out["exceeds_sd"]) == [True, False, False]
    page = client.get("/regional/s_8?set=all").text
    assert page.count('<td class="exceeds">') == 1       # acc NAA's delta_mM
    assert ".xlsx (highlighted)" in page
    r = client.post("/reference/s", data={"kind": "clear"}, follow_redirects=False)
    assert "ref_mM" not in pd.read_csv(root / "s_8_regional_results_all.csv")


def test_arbitrary_paths_and_unknown_scans_are_refused(setup):
    client, root = setup
    for data in ({"kind": "table", "table": "../s_8_regional_results.csv"},
                 {"kind": "table", "table": "/etc/passwd"},
                 {"kind": "scan", "scan": "nope_8"},
                 {"kind": "bogus"}):
        assert client.post("/reference/s", data=data).status_code == 400
    assert client.post("/reference/none", data={"kind": "truth"}).status_code == 404
    assert "ref_mM" not in pd.read_csv(root / "s_8_regional_results_all.csv")
