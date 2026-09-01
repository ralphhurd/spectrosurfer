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
        "snr": 18.0, "snr_roi_effective": 20.0,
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
    se_fit_of_avg = 0.9 * 0.05
    assert got.se_fit_of_avg == pytest.approx(se_fit_of_avg)
    assert got.z == pytest.approx(-0.1 / np.hypot(0.05, se_fit_of_avg))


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


def test_the_two_error_bars_are_both_absolute_before_they_are_combined():
    """`se_avg_of_fits` is an empirical SD of the ratio values over √N — absolute.
    `se_fit_of_avg` starts as a CRLB *percentage*, so `compare_estimators`
    multiplies by the ratio before the quadrature sum. Combining a relative with
    an absolute one would make `z` scale with the metabolite's concentration.

    Pinned because the bias study showed what this distinction costs elsewhere:
    weighting by 1/%SD² is value² weighting, and it was the one scheme that made
    accuracy *worse* (+4.1 points at S/N 3, against −6.9 for the absolute form).
    """
    small = compare_estimators(*_tables(1.0, 1.0, se=0.0, crlb=10.0))
    large = compare_estimators(*_tables(4.0, 4.0, se=0.0, crlb=10.0))
    # Same %SD, four times the concentration -> four times the absolute SE.
    assert (large["se_fit_of_avg"].iloc[0]
            == pytest.approx(4 * small["se_fit_of_avg"].iloc[0]))
    assert small["se_fit_of_avg"].iloc[0] == pytest.approx(0.10)


def test_aggregation_weights_are_tissue_fraction_not_inverse_variance():
    """The pipeline does **not** do inverse-variance weighting anywhere, which
    is why the 1/%SD² trap cannot arise in it. Tissue fraction is known before
    any fit and is independent of the fitted value — the same property that
    makes a PRESS-overlap gate principled where a %SD gate is not."""
    import inspect

    from mrsi_pipeline.analysis import aggregate

    source = inspect.getsource(aggregate.aggregate)
    assert "weights = tissue" in source
    assert "crlb" not in source.lower()


def test_each_column_carries_the_estimator_it_came_from():
    """🔑 The two ratio columns were named mean_of_ratios / ratio_of_means, and
    RH could not tell which was which. Every column now says its estimator in
    words, and each quality measure appears for BOTH.

    ⚠️ Short suffixes must not come back. This table sits beside
    <scan>_regional_results.csv, whose ``ratio_af`` is the FIT-OF-AVERAGE
    column -- "af" there abbreviates average-then-fit. Read as "average of
    fits" it names the opposite estimator, so an ``_af`` here would mean the
    reverse of an ``_af`` one file over.
    """
    from mrsi_pipeline.lcmodel.compare import AVG_OF_FITS, FIT_OF_AVG

    got = compare_estimators(*_tables(1.0, 0.9, se=0.05, crlb=5.0))
    for measure in ("ratio", "crlb_pct", "se", "fwhm_ppm", "snr"):
        for side in (FIT_OF_AVG, AVG_OF_FITS):
            assert f"{measure}_{side}" in got.columns, f"{measure}_{side}"
    assert not [c for c in got.columns if c.endswith(("_af", "_fa"))]

    row = got.iloc[0]
    # the values land on the side they came from, not merely the names
    assert row[f"ratio_{FIT_OF_AVG}"] == pytest.approx(0.9)     # regional fit
    assert row[f"ratio_{AVG_OF_FITS}"] == pytest.approx(1.0)    # per-voxel mean
    assert row[f"fwhm_ppm_{AVG_OF_FITS}"] == pytest.approx(0.05)
    assert row[f"snr_{FIT_OF_AVG}"] == pytest.approx(25.0)
    assert row[f"snr_{AVG_OF_FITS}"] == pytest.approx(18.0)


def test_crlb_and_se_are_given_for_both_sides():
    """Each side reports only one of the pair natively — LCModel a CRLB
    percentage for the regional fit, the aggregation a standard error for the
    per-voxel mean. Both are converted so the pairs are comparable, which is
    the whole point of showing them side by side.
    """
    from mrsi_pipeline.lcmodel.compare import AVG_OF_FITS, FIT_OF_AVG

    row = compare_estimators(*_tables(2.0, 0.9, se=0.05, crlb=5.0)).iloc[0]
    # regional: CRLB% given, SE derived
    assert row[f"crlb_pct_{FIT_OF_AVG}"] == pytest.approx(5.0)
    assert row[f"se_{FIT_OF_AVG}"] == pytest.approx(0.9 * 0.05)
    # per-voxel: SE given, CRLB% derived
    assert row[f"se_{AVG_OF_FITS}"] == pytest.approx(0.05)
    assert row[f"crlb_pct_{AVG_OF_FITS}"] == pytest.approx(100 * 0.05 / 2.0)
