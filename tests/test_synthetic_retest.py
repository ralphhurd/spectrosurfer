"""Synthetic test-retest plan and scoring."""
from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.synthetic.mrsi import SessionSpec
from mrsi_pipeline.synthetic.score import roi_truth, score_session, scored, summarise
from mrsi_pipeline.synthetic.study import retest_plan


def test_retest_plan_varies_only_what_is_asked():
    base = SessionSpec(sigma_rel=0.004, linewidth_ppm=0.03)
    plan = retest_plan(3, base, fwhm_retest=0.05, snr_ratio_retest=0.5)
    assert [e["session"] for e in plan] == ["V01S1", "V01S2", "V02S1", "V02S2", "V03S1", "V03S2"]
    s1, s2 = plan[0]["spec"], plan[1]["spec"]
    assert s1["linewidth_ppm"] == 0.03 and s2["linewidth_ppm"] == 0.05
    assert s2["sigma_rel"] == pytest.approx(2 * s1["sigma_rel"])
    assert s1["seed"] != s2["seed"] and s1["shim_seed"] != s2["shim_seed"]
    assert plan[0]["subject_offset"] == plan[1]["subject_offset"]
    assert plan[0]["rx_offset"] != plan[1]["rx_offset"]
    same = retest_plan(1, base, vary_shim=False, rx_sd_mm=0, rx_sd_deg=0)
    assert same[0]["spec"]["shim_seed"] == same[1]["spec"]["shim_seed"] == base.shim_seed
    assert same[0]["rx_offset"]["shift_mm"] == [0.0, 0.0, 0.0]
    assert retest_plan(2, base) == retest_plan(2, base)            # reproducible


GM = {"NAA": 9.0, "NAAG": 1.0, "Cre": 5.0, "PCr": 3.0}
WM = {"NAA": 7.0, "NAAG": 2.0, "Cre": 3.5, "PCr": 2.5}


def test_roi_truth_mixes_by_the_reported_fractions():
    ratio, mm = roi_truth(GM, WM, 0.6, 0.3, "NAA+NAAG")
    assert mm == pytest.approx((0.6 * 10 + 0.3 * 9) / 0.9)
    assert ratio == pytest.approx((0.6 * 10 + 0.3 * 9) / (0.6 * 8 + 0.3 * 6))
    assert roi_truth(GM, WM, 0.6, 0.3, "GSSG") == (0.0, 0.0)   # absent: truth 0
    assert not scored("MM14+Lip13a") and not scored("-CrCH2") and scored("GPC+Pch")


def _row(session_value, structure="acc", met="NAA+NAAG"):
    return dict(structure=structure, metabolite=met, gm_frac="0.6", wm_frac="0.3",
                snr_af="30", fwhm_af="0.03", ratio_af=str(session_value), crlb_af="5",
                conc_mM_est="")


def test_summary_within_subject_sd_from_pairs():
    man = lambda s: dict(session=s, gm_mM=GM, wm_mM=WM)  # noqa: E731
    vals = {"V01S1": 1.10, "V01S2": 1.20, "V02S1": 1.00, "V02S2": 1.20}
    rows = [r for s, v in vals.items() for r in score_session(man(s), [_row(v)])]
    summ = summarise(rows, {"V01": ("V01S1", "V01S2"), "V02": ("V02S1", "V02S2")})[0]
    assert summ["n"] == 4
    assert summ["within_subject_sd_ratio"] == pytest.approx(np.sqrt((0.1 ** 2 + 0.2 ** 2) / 2 / 2))
    assert summ["mean_diff_ratio"] == pytest.approx(0.15)
    truth = roi_truth(GM, WM, 0.6, 0.3, "NAA+NAAG")[0]
    assert summ["bias_ratio"] == pytest.approx(np.mean(list(vals.values())) - truth)
    assert summ["reported_sd_ratio"] == pytest.approx(np.mean([v * 0.05 for v in vals.values()]))
