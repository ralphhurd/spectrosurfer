"""Arm 1's readouts. The expensive crossing is run by hand; this pins the maths."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.arm1 import (ARM1_WATER_RATIO, Cell, scored_metabolites,
                                    summed_absolute_bias, truth_ratios,
                                    write_cells)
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
    assert summed_absolute_bias(measured, reference, names) == pytest.approx(40.0)


def test_a_missing_metabolite_contributes_nothing_rather_than_crashing(truth):
    reference = truth_ratios(truth)
    names = scored_metabolites(truth)
    partial = {"Glu": reference["Glu"] * 1.1}
    assert summed_absolute_bias(partial, reference, names) == pytest.approx(10.0)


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
