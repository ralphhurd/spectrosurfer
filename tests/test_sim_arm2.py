"""Arm 2: the Glu titration. Pins the readouts, not the expensive sweep."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.arm2 import (CROSSTALK, CROSSTALK_BY_METABOLITE,
                                    DEFAULT_SCALES, DEFAULT_SCALES_BY_METABOLITE,
                                    TitrationPoint, crosstalk, response,
                                    write_points)


def _points(slope=1.0, intercept=0.0, quad=0.0, gln_slope=0.0, n=8):
    out = []
    for scale in DEFAULT_SCALES:
        glu = 0.763 * scale
        for rep in range(n):
            measured = intercept + slope * glu + quad * glu ** 2
            out.append(TitrationPoint(
                scale, 0.05, 8e-4, "voxel", rep, 20.0, 37,
                {"Glu": glu, "Gln": 0.150, "NAA": 1.109},
                {"Glu": measured, "Gln": 0.150 + gln_slope * glu, "NAA": 1.109}))
    return out


def test_a_perfect_estimator_gives_unit_slope_and_no_curvature():
    r = response(_points())[(0.05, 8e-4, "voxel")]
    assert r["slope"] == pytest.approx(1.0)
    assert r["intercept"] == pytest.approx(0.0, abs=1e-9)
    assert r["curvature"] == pytest.approx(0.0, abs=1e-9)
    assert r["r2"] == pytest.approx(1.0)


def test_slope_compression_is_what_costs_a_group_comparison():
    """Measured at S/N 7 the slope is 0.75: a true 10% difference reads as 7.5%.

    An intercept only shifts everything and cancels in a comparison; a slope
    below 1 shrinks the effect itself, which no per-subject correction recovers.
    """
    compressed = response(_points(slope=0.75, intercept=0.28))
    r = compressed[(0.05, 8e-4, "voxel")]
    assert r["slope"] == pytest.approx(0.75)
    assert r["curvature"] == pytest.approx(0.0, abs=1e-9)   # linear, just flat


def test_curvature_is_reported_relative_to_the_swept_range():
    """A bare quadratic coefficient is not comparable between conditions with
    different slopes, so it is scaled by the linear rise over the same span."""
    straight = response(_points())[(0.05, 8e-4, "voxel")]
    bent = response(_points(quad=0.5))[(0.05, 8e-4, "voxel")]
    assert abs(bent["curvature"]) > abs(straight["curvature"]) + 0.05


def test_crosstalk_is_zero_for_an_untouched_metabolite():
    slopes = crosstalk(_points(), names=("Gln", "NAA"))
    assert slopes["Gln"] == pytest.approx(0.0, abs=1e-9)
    assert slopes["NAA"] == pytest.approx(0.0, abs=1e-9)


def test_negative_gln_crosstalk_is_detected():
    """Glu taken from Gln leaves Glx flat while Glu itself is wrong — measured
    at -0.024 tCr/tCr at S/N 110, worsening to -0.091 at S/N 3."""
    slopes = crosstalk(_points(gln_slope=-0.05), names=("Gln",))
    assert slopes["Gln"] == pytest.approx(-0.05)


def test_gln_leads_the_crosstalk_list():
    assert CROSSTALK[0] == "Gln"
    assert "Glu+Gln" in CROSSTALK


def test_the_swept_range_is_physiological_not_down_to_zero():
    """LCModel's soft non-negativity misbehaves near zero, so including those
    points would bend the fitted line by construction."""
    assert min(DEFAULT_SCALES) >= 0.5
    assert 1.0 in DEFAULT_SCALES
    assert max(DEFAULT_SCALES) <= 2.0


def test_gaba_titration_runs_from_zero_up():
    """Unlike Glu, GABA is titrated from 0 upward — detectability and the
    non-negativity floor at low GABA are the point, so the near-zero rungs stay."""
    scales = DEFAULT_SCALES_BY_METABOLITE["GABA"]
    assert min(scales) == 0.0                      # zero GABA is a real endpoint
    assert max(scales) >= 2.8                       # up to ~0.4/tCr at ref 0.14
    assert scales != DEFAULT_SCALES                 # not the Glu ladder


def test_gaba_crosstalk_watches_its_own_neighbours():
    """GABA's overlap partners, not Glu's: Glx, NAA, MYO, Tau, GSH."""
    names = CROSSTALK_BY_METABOLITE["GABA"]
    assert {"Glu", "Gln", "Glu+Gln", "NAA"} <= set(names)
    # crosstalk() defaults names to the titrated metabolite's own partners: a
    # GABA sweep with Glu trading against it shows up on Glu, not on Gln.
    pts = []
    for scale in DEFAULT_SCALES_BY_METABOLITE["GABA"]:
        gaba = 0.141 * scale
        pts.append(TitrationPoint(scale, 0.03, 8e-4, "voxel", 0, 20.0, 37,
                                  {"GABA": gaba, "Glu": 0.763 - 0.2 * gaba, "Gln": 0.150},
                                  {"GABA": gaba, "Glu": 0.763 - 0.2 * gaba, "Gln": 0.150}))
    slopes = crosstalk(pts, metabolite="GABA")
    assert slopes["Glu"] == pytest.approx(-0.2, abs=1e-6)


def test_avg25_is_a_distinct_estimator_in_the_response():
    """The within-acquisition avg_of_fits ('avg25') is grouped apart from the
    region sum ('sum5x5'), so its response slope is read separately."""
    pts = _points(slope=1.0)                       # 'voxel' points
    for p in _points(slope=0.6):                   # a compressed 'avg25' arm
        pts.append(TitrationPoint(p.scale, p.linewidth_ppm, p.sigma, "avg25",
                                  p.replicate, p.snr, p.n_knots,
                                  p.truth_ratios, p.ratios))
    out = response(pts)
    assert (0.05, 8e-4, "voxel") in out and (0.05, 8e-4, "avg25") in out
    assert out[(0.05, 8e-4, "avg25")]["slope"] == pytest.approx(0.6)


def test_the_csv_records_the_truth_that_goes_with_each_scale(tmp_path):
    path = write_points(_points(n=1), tmp_path / "t.csv")
    rows = path.read_text().splitlines()
    assert rows[0].startswith("scale,linewidth_ppm,sigma,estimator")
    glu = [r for r in rows if ",Glu," in r]
    truths = sorted({float(r.split(",")[8]) for r in glu})
    assert len(truths) == len(DEFAULT_SCALES)     # truth moves with the scale
