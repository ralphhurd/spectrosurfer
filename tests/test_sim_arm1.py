"""Arm 1's readouts. The expensive crossing is run by hand; this pins the maths."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.arm1 import (ARM1_WATER_RATIO, DENOMINATOR_COMPONENTS,
                                    Cell, scored_metabolites,
                                    knot_branch_check,
                                    summed_absolute_bias, summed_percent_bias,
                                    truth_ratios, write_cells)
from mrsi_pipeline.sim.phantom import MIN_WATER_RATIO_FOR_ECC
from mrsi_pipeline.sim.truth import ARTEFACT_COMPONENTS, GroundTruth


@pytest.fixture
def truth():
    ppm = np.linspace(4.3, 0.1, 40)
    return GroundTruth(
        ppm=ppm,
        amplitudes={"NAA": 8.0, "Glu": 6.0, "Gln": 1.0, "Cre": 4.0, "PCr": 4.0,
                    "Crn": 0.0, "-CrCH2": 0.0, "MYO": 5.0},
        unit_curves={k: np.zeros_like(ppm) for k in
                     ("NAA", "Glu", "Gln", "Cre", "PCr", "Crn", "-CrCH2", "MYO")},
        composite=np.zeros_like(ppm),
    )


def test_artefact_and_zero_components_are_not_scored(truth):
    """RH: -CrCH2 is "a fudge factor for poor water suppression slop" and Crn
    fits to zero. A percentage bias against zero is undefined, and folding them
    into a total would let a fit that invents signal look arbitrarily bad."""
    names = scored_metabolites(truth)
    assert all(a not in names for a in ARTEFACT_COMPONENTS)
    assert "NAA" in names and "Glu" in names
    assert all(truth.amplitudes[n] > 0 for n in names)


def test_ratios_are_to_creatine_plus_phosphocreatine(truth):
    r = truth_ratios(truth)
    assert r["Glu"] == pytest.approx(6.0 / 8.0)
    assert r["NAA"] == pytest.approx(1.0)
    # Glx is reported as its own endpoint, not summed from two scored rows.
    assert r["Glu+Gln"] == pytest.approx(7.0 / 8.0)


def test_summed_bias_is_absolute_so_redistribution_cannot_cancel(truth):
    """Glu up and MYO down is exactly what arm 1 measures; a signed sum would
    report that as no bias at all."""
    reference = truth_ratios(truth)
    names = scored_metabolites(truth)
    measured = dict(reference)
    measured["Glu"] = reference["Glu"] * 1.20
    measured["MYO"] = reference["MYO"] * 0.80
    expected = 0.20 * reference["Glu"] + 0.20 * reference["MYO"]
    assert summed_absolute_bias(measured, reference, names) == pytest.approx(expected)
    assert summed_percent_bias(measured, reference, names) == pytest.approx(40.0)


def test_a_missing_metabolite_contributes_nothing_rather_than_crashing(truth):
    reference = truth_ratios(truth)
    names = scored_metabolites(truth)
    partial = {"Glu": reference["Glu"] * 1.1}
    assert summed_absolute_bias(partial, reference, names) == pytest.approx(
        0.1 * reference["Glu"])


def test_the_water_level_lets_ecc_run(truth):
    """Every arm-1 phantom must clear the ECC guard, or the condition that is
    the whole point of the study cannot be evaluated."""
    assert ARM1_WATER_RATIO >= MIN_WATER_RATIO_FOR_ECC


def test_the_csv_carries_truth_measurement_and_bias(tmp_path, truth):
    cell = Cell(0.05, 8e-4, "fermi+ecc", "voxel", 0, 14.0, 0.05, 37,
                {"Glu": 0.9, "NAA": 1.0, "MYO": 0.5})
    path = write_cells([cell], truth, tmp_path / "a.csv")
    rows = path.read_text().splitlines()
    assert rows[0].startswith("linewidth_ppm,sigma,condition,estimator")
    glu = next(r for r in rows if ",Glu," in r)
    # truth 0.75, measured 0.9 -> +20%
    assert ",0.75,0.9,20.0," in glu
    assert "sum_abs_bias_tcr" in rows[0]


def test_the_total_is_in_units_of_the_denominator_not_percent(truth):
    """RH: "if absolute bias for each metabolite is scaled by the cre+pcr
    denominator, doesn't that properly weight the effects in the sum".

    It does. Everything is already a ratio to Cre+PCr, so an absolute
    difference is one common unit and each metabolite enters in proportion to
    the signal it carries. A percentage total divides by each metabolite's own
    truth, so a component at 1% of tCr contributes a hundred times what NAA
    does for the same error in the spectrum.
    """
    reference = truth_ratios(truth)
    names = scored_metabolites(truth)
    big, small = "NAA", "Gln"
    assert reference[big] > 5 * reference[small]

    delta = 0.02
    for name in (big, small):
        measured = dict(reference)
        measured[name] = reference[name] + delta
        # Same error in the spectrum -> same contribution to the total.
        assert summed_absolute_bias(measured, reference, names) == pytest.approx(delta)
    # Whereas the percentage version weights them by 1/truth.
    a = dict(reference); a[big] = reference[big] + delta
    b = dict(reference); b[small] = reference[small] + delta
    assert (summed_percent_bias(b, reference, names)
            > 5 * summed_percent_bias(a, reference, names))


def test_the_denominator_halves_are_excluded_from_the_total(truth):
    """Cre/tCr + PCr/tCr == 1 exactly, so their errors are anti-correlated and
    counting both double-counts one degree of freedom — the Cre/PCr split, which
    RH has ruled out as an endpoint. It drove the whole 'ECC makes the 5x5 sum
    45% worse' reading before it was removed."""
    reference = truth_ratios(truth)
    assert reference["Cre"] + reference["PCr"] == pytest.approx(1.0)
    names = scored_metabolites(truth)
    assert all(m not in names for m in DENOMINATOR_COMPONENTS)

    # A pure split error must not register in the total at all.
    measured = dict(reference)
    measured["Cre"] = reference["Cre"] + 0.05
    measured["PCr"] = reference["PCr"] - 0.05
    assert summed_absolute_bias(measured, reference, names) == pytest.approx(0.0)


def _cell(condition, knots, estimator="sum5x5", width=0.05, sigma=8e-4):
    return Cell(width, sigma, condition, estimator, 0, 100.0, width, knots, {})


def test_a_knot_branch_difference_between_conditions_is_flagged():
    """The ECC "anomaly" in one line: post-ZF ECC narrowed the 5x5 sum, which
    pulled the knot count 41 -> 64, and the branch change made ECC look 39%
    worse despite a 1.38x SNR gain. Matched at 20 knots it is 10% better."""
    warnings = knot_branch_check([_cell("fermi", 41), _cell("fermi+ecc", 64)])
    assert len(warnings) == 1
    assert "different spline branches" in warnings[0]
    assert "confounded" in warnings[0]


def test_matched_knot_counts_pass():
    assert knot_branch_check([_cell("fermi", 20), _cell("fermi+ecc", 20)]) == []
    # Small differences are noise, not a branch.
    assert knot_branch_check([_cell("fermi", 35), _cell("fermi+ecc", 37)]) == []


def test_a_single_condition_cannot_be_confounded_with_itself():
    assert knot_branch_check([_cell("fermi", 41), _cell("fermi", 64)]) == []


def test_estimators_are_checked_separately():
    """The voxel fits were fine (75 vs 76 knots) while the sums were not."""
    cells = [_cell("fermi", 75, "voxel"), _cell("fermi+ecc", 76, "voxel"),
             _cell("fermi", 41, "sum5x5"), _cell("fermi+ecc", 64, "sum5x5")]
    warnings = knot_branch_check(cells)
    assert len(warnings) == 1
    assert warnings[0].startswith("sum5x5")
