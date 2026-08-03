"""Divergence between the two estimators (§3.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mrsi_pipeline.lcmodel.compare import compare_estimators, divergent, summary


def _tables(mean_of_ratios, ratio_of_means, se=0.05, crlb=5.0, n=4, eff=3.0):
    left = pd.DataFrame([{
        "structure": "put", "metabolite": "NAA",
        "weighted_mean": mean_of_ratios, "weighted_se": se,
        "n_voxels": n, "effective_voxels": eff, "fwhm_ppm": 0.05,
        "snr_roi_effective": 20.0,
    }])
    right = pd.DataFrame([{
        "structure": "put", "metabolite": "NAA",
        "ratio_af": ratio_of_means, "crlb_af": crlb,
        "fwhm_af": 0.05, "snr_af": 25.0,
    }])
    return left, right


def test_identical_estimators_give_zero_divergence():
    """One sub-voxel means nothing to average: the two must coincide exactly."""
    got = compare_estimators(*_tables(1.0, 1.0)).iloc[0]
    assert got.delta == pytest.approx(0.0)
    assert got.z == pytest.approx(0.0)


def test_delta_and_percent_follow_the_difference():
    got = compare_estimators(*_tables(1.0, 0.9)).iloc[0]
    assert got.delta == pytest.approx(-0.1)
    assert got.pct_delta == pytest.approx(-10.0)


def test_z_combines_both_uncertainties():
    """Using only one side's error bar would overstate significance."""
    left, right = _tables(1.0, 0.9, se=0.05, crlb=5.0)
    got = compare_estimators(left, right).iloc[0]
    se_af = 0.9 * 0.05
    assert got.se_af == pytest.approx(se_af)
    assert got.z == pytest.approx(-0.1 / np.hypot(0.05, se_af))


def test_a_large_difference_with_large_errors_is_not_flagged():
    """Divergence only matters relative to what the measurement can resolve."""
    got = compare_estimators(*_tables(1.0, 0.5, se=0.4, crlb=60.0))
    assert abs(got.iloc[0].z) < 3.0
    assert divergent(got).empty


def test_a_small_difference_with_tight_errors_is_flagged():
    got = compare_estimators(*_tables(1.0, 0.9, se=0.005, crlb=0.5))
    assert abs(got.iloc[0].z) > 3.0
    assert len(divergent(got)) == 1
    assert "check the regional .PS" in summary(got)


def test_rows_missing_from_either_side_are_dropped():
    """A region with no surviving sub-voxels has no regional fit to compare."""
    left, right = _tables(1.0, 1.0)
    left = pd.concat([left, left.assign(structure="nacc")], ignore_index=True)
    got = compare_estimators(left, right)
    assert list(got.structure) == ["put"]


def test_zero_mean_does_not_raise():
    got = compare_estimators(*_tables(0.0, 0.0))
    assert len(got) == 1
    assert not np.isfinite(got.iloc[0].pct_delta) or got.iloc[0].pct_delta == 0


def test_summary_reports_when_nothing_is_comparable():
    empty = pd.DataFrame(columns=["structure", "metabolite"])
    assert "no (structure, metabolite) pairs" in summary(
        compare_estimators(empty.assign(weighted_mean=[], weighted_se=[]),
                           empty.assign(ratio_af=[], crlb_af=[])))
