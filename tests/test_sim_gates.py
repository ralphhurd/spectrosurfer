"""Gate selection bias, on a phantom where every voxel is identical."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.gates import (DENOMINATOR_LIMITS, METABOLITE_LIMITS,
                                     VoxelFit, selection_bias, write_gate_table)

TRUTH = 0.763


def _fits(n=200, seed=0):
    """A uniform grid: one truth, noise-driven scatter, and %SD = SD/value.

    That last identity is the whole mechanism — for a given noise level a voxel
    whose fitted value lands high gets a low %SD and survives the gate.
    """
    rng = np.random.default_rng(seed)
    values = TRUTH * (1.0 + 0.30 * rng.normal(size=n))
    noise_sd = TRUTH * 0.30
    return [VoxelFit(0.05, 8e-4, (0, k), 0, 10.0, v,
                     100.0 * noise_sd / abs(v), 8.0)
            for k, v in enumerate(values)]


def test_the_ungated_mean_is_unbiased_on_a_uniform_grid():
    stats = selection_bias(_fits(), TRUTH)
    assert stats["kept_fraction"] == 1.0
    assert abs(stats["bias_pct"]) < 5.0
    assert stats["selection_pct"] == pytest.approx(0.0)


def test_gating_on_a_metabolites_own_sd_selects_on_its_value():
    """%SD = SD/value, so the gate keeps the voxels that read high. This is the
    bias the shipped default turns off by setting metab_crlb_limit to None."""
    loose = selection_bias(_fits(), TRUTH, metabolite_limit=60.0)
    tight = selection_bias(_fits(), TRUTH, metabolite_limit=30.0)
    assert tight["kept_fraction"] < loose["kept_fraction"]
    assert tight["selection_pct"] > loose["selection_pct"] > 0.0


def test_a_gate_on_an_independent_quantity_does_not_select():
    """The denominator's %SD is the same in every voxel here, so it can only
    keep all or none — it cannot shift the mean."""
    stats = selection_bias(_fits(), TRUTH, denominator_limit=10.0)
    assert stats["kept_fraction"] == 1.0
    assert stats["selection_pct"] == pytest.approx(0.0)


def test_the_selection_term_is_separated_from_the_fits_own_bias():
    """bias_pct mixes the two; selection_pct is the gate alone, which is what a
    uniform phantom makes measurable and real data does not."""
    fits = _fits()
    stats = selection_bias(fits, TRUTH, metabolite_limit=25.0)
    ungated = selection_bias(fits, TRUTH)
    assert stats["selection_pct"] == pytest.approx(
        100.0 * (stats["mean"] - ungated["mean"]) / ungated["mean"])


def test_an_empty_gate_result_does_not_crash():
    stats = selection_bias(_fits(), TRUTH, metabolite_limit=0.001)
    assert stats["n"] == 0 and np.isnan(stats["mean"])


def test_the_shipped_default_is_among_the_limits_tested():
    assert None in METABOLITE_LIMITS          # metabolite gate ships off
    assert 10.0 in DENOMINATOR_LIMITS         # denominator ships at 10


def test_the_table_covers_every_gate_and_limit(tmp_path):
    path = write_gate_table(_fits(), TRUTH, tmp_path / "g.csv")
    rows = path.read_text().splitlines()
    assert rows[0].startswith("linewidth_ppm,sigma,mean_snr,gate,limit")
    assert len(rows) - 1 == len(METABOLITE_LIMITS) + len(DENOMINATOR_LIMITS) + 3


def _weighted(fits, weights):
    w = np.asarray(weights, float)
    return float(np.average([f.ratio for f in fits], weights=w))


def test_weighting_by_relative_sd_is_weighting_by_value_squared():
    """The trap: LCModel reports %SD, a *relative* uncertainty, so 1/%SD^2 is
    value^2 weighting wearing a statistical name. Measured at +4.1 points at
    S/N 3, the only scheme that made accuracy worse."""
    fits = _fits()
    relative = _weighted(fits, [1.0 / f.pct_sd ** 2 for f in fits])
    plain = _weighted(fits, np.ones(len(fits)))
    assert relative > plain


def test_weighting_by_absolute_sd_does_not_select():
    """sigma = ratio * %SD/100 is the absolute uncertainty, and on a uniform
    grid it is the same in every voxel — so the weights are flat and the mean
    cannot be pulled. This is the version worth adopting."""
    fits = _fits()
    absolute = _weighted(fits, [1.0 / (f.ratio * f.pct_sd / 100.0) ** 2
                                for f in fits])
    plain = _weighted(fits, np.ones(len(fits)))
    assert absolute == pytest.approx(plain, rel=1e-6)


def test_weighting_keeps_every_voxel_unlike_a_gate():
    """A gate at S/N 3 kept 12-31 % of the grid to buy its accuracy; weighting
    buys a comparable improvement while using all of it."""
    fits = _fits()
    weights = np.array([1.0 / (f.ratio * f.pct_sd / 100.0) ** 2 for f in fits])
    assert np.all(weights > 0)
    assert len(weights) == len(fits)
