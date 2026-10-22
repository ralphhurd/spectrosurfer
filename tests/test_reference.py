"""Reference comparison: delta mM, SD, exceeds-SD flags, persistence and the .xlsx."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from mrsi_pipeline.quant import reference as R


def _frame():
    return pd.DataFrame({
        "structure": ["acc", "acc", "acc", "acc", "wm75"],
        "metabolite": ["NAA", "Glu", "GABA", "GSSG", "NAA"],
        "ratio_af": [1.1, 0.85, 0.1, 0.0, 1.3],
        "crlb_af": [2.0, 5.0, 20.0, 999.0, 2.0],
        "conc_mM_est": [10.0, 8.0, 1.0, 0.0, np.nan],
        "gm_frac": [0.6, 0.6, 0.6, 0.6, 0.05],
        "wm_frac": [0.3, 0.3, 0.3, 0.3, 0.95],
        "quality_pass": [True] * 5,
    })


def test_compare_delta_sd_and_flags():  # (delta and the estimate's SD)
    f = _frame()
    ref = pd.Series([9.5, 7.9, 1.0, 0.0, 11.0], index=f.index)
    out = R.compare(f, ref, "x")
    assert list(out.columns)[-1] == "quality_pass"
    r = out.set_index(["structure", "metabolite"])
    assert r.loc[("acc", "NAA"), "delta_mM"] == pytest.approx(0.5)
    assert r.loc[("acc", "NAA"), "sd_mM"] == pytest.approx(0.2)        # 10 x 2 %
    assert "delta_sd" not in out
    assert r.loc[("acc", "NAA"), "exceeds_sd"] is True or r.loc[("acc", "NAA"), "exceeds_sd"] == True  # noqa: E712
    assert r.loc[("acc", "Glu"), "exceeds_sd"] == False                 # 0.1 < 0.4  # noqa: E712
    assert math.isnan(r.loc[("acc", "GSSG"), "sd_mM"])                  # %SD 999 -> undefined
    assert pd.isna(r.loc[("acc", "GSSG"), "exceeds_sd"])
    assert pd.isna(r.loc[("wm75", "NAA"), "delta_mM"])                  # no mM yet
    assert set(out["reference"]) == {"x"}


def test_truth_reference_is_the_gm_wm_mix_of_each_row():
    from mrsi_pipeline.synthetic.score import roi_truth
    from mrsi_pipeline.synthetic.study import TRUTH_DIR, load_truths
    if not (TRUTH_DIR / "ideal_acc.COORD").is_file():
        pytest.skip("ideal truths not on this machine")
    f = _frame()
    vals = R.reference_values({"kind": "truth"}, f, None)
    gm, wm = load_truths()
    assert vals.iloc[0] == pytest.approx(roi_truth(gm.mM, wm.mM, 0.6, 0.3, "NAA")[1])
    assert vals.iloc[4] == pytest.approx(roi_truth(gm.mM, wm.mM, 0.05, 0.95, "NAA")[1])


def test_scan_and_table_references_match_by_roi_and_metabolite(tmp_path):
    f = _frame()
    other = f.assign(conc_mM_est=[9.0, 7.0, 0.8, 0.0, 12.0]).iloc[::-1]   # order-free
    other.to_csv(tmp_path / "ctl_8_regional_results_all.csv", index=False)
    v = R.reference_values({"kind": "scan", "scan": "ctl_8"}, f, tmp_path)
    assert list(v) == [9.0, 7.0, 0.8, 0.0, 12.0]
    pd.DataFrame({"structure": ["acc"], "metabolite": ["Glu"], "mM": [7.5]}).to_csv(
        tmp_path / "t.csv", index=False)
    v = R.reference_values({"kind": "table", "path": str(tmp_path / "t.csv")}, f, tmp_path)
    assert v.iloc[1] == 7.5 and v.isna().sum() == 4
    pd.DataFrame({"structure": ["acc"], "conc": [1]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        R.reference_values({"kind": "table", "path": str(tmp_path / "bad.csv")}, f, tmp_path)


def test_apply_is_idempotent_clear_restores_and_the_xlsx_highlights(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    f = _frame()
    for name in ("s_8_regional_results.csv", "s_8_regional_results_all.csv"):
        f.to_csv(tmp_path / name, index=False)
    pd.DataFrame({"structure": ["acc", "acc"], "metabolite": ["NAA", "Glu"],
                  "mM": [9.5, 7.9]}).to_csv(tmp_path / "ref.csv", index=False)
    ref = {"kind": "table", "path": str(tmp_path / "ref.csv"), "label": "control"}
    note = R.apply_reference(tmp_path, "s_8", ref)
    assert "1 of 2 values beyond" in note
    once = pd.read_csv(tmp_path / "s_8_regional_results_all.csv")
    assert R.apply_reference(tmp_path, "s_8") == note                    # reuses the stored ref
    pd.testing.assert_frame_equal(once, pd.read_csv(tmp_path / "s_8_regional_results_all.csv"))
    ws = openpyxl.load_workbook(tmp_path / "s_8_regional_results_all.xlsx").active
    header = [c.value for c in ws[1]]
    col = header.index("delta_mM") + 1
    filled = [ws.cell(row=i, column=col).fill.fgColor.rgb for i in range(2, ws.max_row + 1)]
    assert [x.endswith(R.FILL) for x in filled] == [True, False, False, False, False]
    R.clear_reference(tmp_path, "s_8")
    back = pd.read_csv(tmp_path / "s_8_regional_results_all.csv")
    assert not set(R.COLUMNS) & set(back.columns)
    assert not (tmp_path / "s_8_regional_results_all.xlsx").exists()
    assert R.current(tmp_path, "s_8") is None


def test_study_scans_selects_a_studys_mrsi_scans(tmp_path):
    for s in ("sim_8", "sim_10", "simother_8", "sim"):
        (tmp_path / f"{s}_regional_results.csv").write_text("structure,metabolite\n")
    assert sorted(R.study_scans(tmp_path, "sim")) == ["sim", "sim_10", "sim_8"]


def test_truth_dir_is_found_beside_the_sims_or_from_the_environment(tmp_path, monkeypatch):
    from mrsi_pipeline.synthetic import study as S

    server = tmp_path / "MRS_data" / "mrsi_sims" / "truth" / "ideal"
    server.mkdir(parents=True)
    (server / "ideal_acc.COORD").write_text("")
    monkeypatch.delenv("MRSI_TRUTH_DIR", raising=False)
    monkeypatch.setattr(S, "TRUTH_DIR_CANDIDATES", (tmp_path / "Desktop" / "truth", server))
    assert S.default_truth_dir() == server               # the Mac's copy is absent
    monkeypatch.setenv("MRSI_TRUTH_DIR", str(tmp_path / "elsewhere"))
    assert S.default_truth_dir() == tmp_path / "elsewhere"


def test_an_unresolvable_stored_reference_does_not_fail_the_anchor(tmp_path, monkeypatch, capsys):
    """A finished fit keeps its results when its reference cannot be computed."""
    from mrsi_pipeline.quant import anchor as A
    from mrsi_pipeline.quant import reference as R

    def boom(*a, **k):
        raise FileNotFoundError("no ideal_acc.COORD")
    monkeypatch.setattr(R, "current", lambda root, scan: {"kind": "truth"})
    monkeypatch.setattr(R, "apply_reference", boom)
    A._reapply_reference(tmp_path, "sim_x_8")              # does not raise
    assert "stored reference not re-applied" in capsys.readouterr().err
