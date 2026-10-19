"""The no-MM GABA fit (``mrsi-recon --gaba-fit nomm``): control, merge, anchored mM."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from mrsi_pipeline.lcmodel import gaba_nomm
from mrsi_pipeline.lcmodel.control import LCModelControl


def _control(tmp_path: Path) -> str:
    return LCModelControl(basis=tmp_path / "b.basis", raw=tmp_path / "s_acc.RAW",
                          title="s acc", tab=tmp_path / "s_acc.tab", csv=tmp_path / "s_acc.csv",
                          ps=tmp_path / "s_acc.PS").render()


def test_nomm_control_omits_every_mm_and_lipid_term_and_moves_outputs(tmp_path):
    text = gaba_nomm.nomm_control(_control(tmp_path), tmp_path / "s_acc_nomm")
    lines = [ln.strip() for ln in text.splitlines()]
    omitted = [ln.split("=", 1)[1].strip().strip("'") for ln in lines if ln.startswith("CHOMIT")]
    assert omitted == list(gaba_nomm.OMIT) and f"NOMIT = {len(gaba_nomm.OMIT)}" in lines
    combos = [ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("CHCOMB")]
    assert "'NAA+NAAG'" in combos and "'Glu+Gln'" in combos
    assert not any(t in c for c in combos for t in gaba_nomm.OMIT)
    assert f"NCOMBI = {len(combos)}" in lines
    assert f"FILTAB='{tmp_path / 's_acc_nomm.tab'}'" in lines
    assert f"FILPS='{tmp_path / 's_acc_nomm.PS'}'" in lines
    assert f"FILRAW='{tmp_path / 's_acc.RAW'}'" in lines          # same spectrum
    assert any(ln.startswith("TITLE=") and "no MM/lipid" in ln for ln in lines)
    assert lines.index("$END") > max(i for i, ln in enumerate(lines) if ln.startswith("CHOMIT"))
    # Idempotent on its own output: no duplicated omit lists.
    again = gaba_nomm.nomm_control(text, tmp_path / "s_acc_nomm")
    assert again.count("CHOMIT(1)") == 1


def _tab(gaba_ratio: float, sd: int) -> str:
    return (" LCModel (Version 6.3-1N)\n title\n\n$$CONC 3 lines\n"
            "    Conc.  %SD /Cre+PC  Metabolite\n"
            f" 1.00E-01   5%   1.000 NAA\n 1.00E-02  {sd:2d}%   {gaba_ratio:.3f} GABA\n"
            "$$MISC  1 lines\n  FWHM = 0.030 ppm    S/N =  40\n")


def test_merge_puts_the_no_mm_gaba_on_gaba_rows_only_and_is_idempotent(tmp_path):
    scan = "s"
    regions = tmp_path / f"{scan}_regions"
    regions.mkdir()
    (regions / f"{scan}_acc_nomm.tab").write_text(_tab(0.082, 21))
    rows = pd.DataFrame({"structure": ["acc", "acc", "wm75"], "metabolite": ["NAA", "GABA", "GABA"],
                         "ratio_af": [1.1, 0.10, 0.07], "quality_pass": [True, True, True]})
    for name in (f"{scan}_regional_results.csv", f"{scan}_regional_results_all.csv"):
        rows.to_csv(tmp_path / name, index=False)
    note = gaba_nomm.merge_scan(tmp_path, scan)
    assert "1 regions" in note
    for name in (f"{scan}_regional_results.csv", f"{scan}_regional_results_all.csv"):
        out = pd.read_csv(tmp_path / name)
        assert list(out.columns)[-1] == "quality_pass"            # verdict still closes the row
        g = out.set_index(["structure", "metabolite"])
        assert g.loc[("acc", "GABA"), "gaba_nomm_ratio"] == pytest.approx(0.082)
        assert g.loc[("acc", "GABA"), "gaba_nomm_crlb"] == 21
        assert math.isnan(g.loc[("acc", "NAA"), "gaba_nomm_ratio"])
        assert math.isnan(g.loc[("wm75", "GABA"), "gaba_nomm_ratio"])   # no no-MM fit there
    gaba_nomm.merge_scan(tmp_path, scan)
    assert list(pd.read_csv(tmp_path / f"{scan}_regional_results.csv").columns).count(
        "gaba_nomm_ratio") == 1
    # No no-MM fits on disk: the columns go, nothing else changes.
    (regions / f"{scan}_acc_nomm.tab").unlink()
    gaba_nomm.merge_scan(tmp_path, scan)
    assert "gaba_nomm_ratio" not in pd.read_csv(tmp_path / f"{scan}_regional_results.csv")


def test_mm_estimate_uses_the_default_fits_anchored_scale():
    frame = pd.DataFrame({"metabolite": ["GABA", "NAA"], "ratio_af": [0.10, 1.2],
                          "conc_mM_est": [0.95, 11.4], "gaba_nomm_ratio": [0.08, float("nan")]})
    out = gaba_nomm.mm_estimate(frame)
    assert out.loc[0, "gaba_nomm_mM_est"] == pytest.approx(round(0.08 * 9.5, 2))
    assert math.isnan(out.loc[1, "gaba_nomm_mM_est"])
    assert "gaba_nomm_mM_est" not in gaba_nomm.mm_estimate(frame.drop(columns="gaba_nomm_ratio"))
