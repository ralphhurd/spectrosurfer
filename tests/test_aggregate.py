"""Tests for gates, metabolite-set resolution, and weighted aggregation."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from mrsi_pipeline.analysis.aggregate import aggregate, weighted_stats
from mrsi_pipeline.io.config import Gates, PipelineConfig
from mrsi_pipeline.metabolites.table import resolve_metabolite_set
from mrsi_pipeline.segmentation.structures import Segmentation


def test_weighted_stats_hand_computed():
    values = pd.Series([2.0, 1.0], index=[1, 4])
    weights = pd.Series([0.5, 0.9], index=[1, 4])
    mean, sd, n, coverage = weighted_stats(values, weights)
    # mean = (0.5*2 + 0.9*1) / 1.4 = 1.9/1.4
    assert mean == pytest.approx(1.9 / 1.4)
    assert coverage == pytest.approx(1.4)
    assert n == 2
    # var = (0.5*(2-m)^2 + 0.9*(1-m)^2)/1.4
    m = 1.9 / 1.4
    var = (0.5 * (2 - m) ** 2 + 0.9 * (1 - m) ** 2) / 1.4
    assert sd == pytest.approx(math.sqrt(var))


def test_weighted_stats_single_and_empty():
    mean, sd, n, cov = weighted_stats(pd.Series([3.0], index=[1]), pd.Series([0.4], index=[1]))
    assert mean == pytest.approx(3.0) and math.isnan(sd) and n == 1
    mean, sd, n, cov = weighted_stats(pd.Series([], dtype=float), pd.Series([], dtype=float))
    assert math.isnan(mean) and n == 0 and cov == 0


def _long(records):
    return pd.DataFrame.from_records(
        records, columns=["Col", "Row", "metabolite", "value", "sd", "ratio", "mask_value"]
    )


def test_aggregate_tissue_weighted_with_gating():
    # 2x2 grid, mask 1..4 (columns inner loop). Structure includes mask 1,2,4.
    tissue = pd.Series({1: 0.5, 2: 0.2, 3: 0.0, 4: 0.9})
    tissue.index.name = "mask_value"
    seg = Segmentation(structures={"putamen": tissue}, gm_fraction=None)

    # NAA ratios; Cre+PCr provides the denominator CRLB (sd).
    # mask 2's denominator fit is bad (999) -> excluded by quality gate.
    long = _long(
        [
            (1, 1, "NAA", 0, 10, 2.0, 1),
            (2, 1, "NAA", 0, 10, 4.0, 2),
            (1, 2, "NAA", 0, 10, 9.0, 3),  # excluded by tissue (0.0)
            (2, 2, "NAA", 0, 10, 1.0, 4),
            (1, 1, "Cre+PCr", 0, 5, 1.0, 1),
            (2, 1, "Cre+PCr", 0, 999, 1.0, 2),
            (1, 2, "Cre+PCr", 0, 5, 1.0, 3),
            (2, 2, "Cre+PCr", 0, 5, 1.0, 4),
        ]
    )
    denom_sd = long[long.metabolite == "Cre+PCr"].set_index("mask_value")["sd"]

    res = aggregate(long, seg, denom_sd, ["NAA"], Gates())
    row = res.iloc[0]
    assert row["structure"] == "putamen"
    assert row["n_in_structure"] == 3  # tissue > 0.1 for mask 1,2,4
    assert row["n_voxels"] == 2  # mask 2 dropped by denom CRLB gate
    # weighted mean over mask 1 (w0.5,r2) and mask 4 (w0.9,r1)
    assert row["weighted_mean"] == pytest.approx((0.5 * 2 + 0.9 * 1) / 1.4)
    assert row["effective_voxels"] == pytest.approx(1.4)


def test_effective_snr_accounts_for_interpolation():
    from mrsi_pipeline.analysis.aggregate import effective_snr

    # 3x3 block of a 2x zero-filled grid: 9 sub-voxels are only ~2.25 independent
    # samples, so the gain is sqrt(2.25)=1.5x — not sqrt(9)=3x.
    assert effective_snr(10.0, effective_voxels=9.0, interp_factor=2.0) == \
        pytest.approx(15.0)
    # Fewer than one independent sample -> no gain, never a penalty.
    assert effective_snr(10.0, effective_voxels=1.0, interp_factor=2.0) == \
        pytest.approx(10.0)
    # Unknown interpolation -> blank rather than an optimistic sqrt(N).
    assert math.isnan(effective_snr(10.0, 9.0, None))
    assert math.isnan(effective_snr(float("nan"), 9.0, 2.0))


def test_weighted_se_corrects_for_interpolation():
    from mrsi_pipeline.analysis.aggregate import weighted_se

    # 9 sub-voxels of a 2x zero-filled grid are ~2.25 independent samples, so the
    # SE is sd/1.5 — NOT the sd/3 that a naive sqrt(9) would give.
    assert weighted_se(3.0, effective_voxels=9.0, interp_factor=2.0) == \
        pytest.approx(2.0)
    assert weighted_se(3.0, 9.0, 2.0) > 3.0 / math.sqrt(9.0)  # naive is understated
    # Unknown interpolation -> blank rather than an optimistic error bar.
    assert math.isnan(weighted_se(3.0, 9.0, None))
    # No SD (a single contributing sub-voxel) -> no SE.
    assert math.isnan(weighted_se(float("nan"), 9.0, 2.0))


def test_aggregate_emits_weighted_se_only_with_interp_factor():
    tissue = pd.Series({1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0})
    tissue.index.name = "mask_value"
    seg = Segmentation(structures={"put": tissue}, gm_fraction=None)
    long = _long([
        (1, 1, "NAA", 0, 10, 2.0, 1), (2, 1, "NAA", 0, 10, 4.0, 2),
        (1, 2, "NAA", 0, 10, 6.0, 3), (2, 2, "NAA", 0, 10, 8.0, 4),
        (1, 1, "Cre+PCr", 0, 5, 1.0, 1), (2, 1, "Cre+PCr", 0, 5, 1.0, 2),
        (1, 2, "Cre+PCr", 0, 5, 1.0, 3), (2, 2, "Cre+PCr", 0, 5, 1.0, 4),
    ])
    denom_sd = long[long.metabolite == "Cre+PCr"].set_index("mask_value")["sd"]

    row = aggregate(long, seg, denom_sd, ["NAA"], Gates(), interp_factor=2.0).iloc[0]
    # 4 effective voxels / 2^2 = 1 independent sample -> SE equals the SD.
    assert row["weighted_se"] == pytest.approx(row["weighted_sd"])

    blank = aggregate(long, seg, denom_sd, ["NAA"], Gates()).iloc[0]
    assert math.isnan(blank["weighted_se"])
    assert math.isfinite(blank["weighted_sd"])  # the SD itself is unaffected


def test_aggregate_reports_fwhm_and_snr_when_present():
    tissue = pd.Series({1: 1.0, 2: 1.0, 3: 0.0, 4: 1.0})
    tissue.index.name = "mask_value"
    seg = Segmentation(structures={"put": tissue}, gm_fraction=None)
    long = _long([
        (1, 1, "NAA", 0, 10, 2.0, 1), (2, 1, "NAA", 0, 10, 4.0, 2),
        (1, 2, "NAA", 0, 10, 9.0, 3), (2, 2, "NAA", 0, 10, 3.0, 4),
        (1, 1, "Cre+PCr", 0, 5, 1.0, 1), (2, 1, "Cre+PCr", 0, 5, 1.0, 2),
        (1, 2, "Cre+PCr", 0, 5, 1.0, 3), (2, 2, "Cre+PCr", 0, 5, 1.0, 4),
    ])
    denom_sd = long[long.metabolite == "Cre+PCr"].set_index("mask_value")["sd"]
    extras = pd.DataFrame(
        {"fwhm_ppm": [0.05, 0.07, 0.99, 0.09], "snr": [4.0, 6.0, 99.0, 8.0]},
        index=pd.Index([1, 2, 3, 4], name="mask_value"),
    )

    res = aggregate(long, seg, denom_sd, ["NAA"], Gates(),
                    extras=extras, interp_factor=2.0)
    row = res.iloc[0]
    # Averaged over the same gated sub-voxels (1,2,4) — mask 3 is out of the ROI,
    # so its outlier values must not leak in.
    assert row["fwhm_ppm"] == pytest.approx((0.05 + 0.07 + 0.09) / 3)
    assert row["snr"] == pytest.approx((4.0 + 6.0 + 8.0) / 3)
    assert row["snr_roi_effective"] == pytest.approx(6.0)  # 3 eff voxels / 2^2 < 1


def test_aggregate_omits_extra_columns_when_absent():
    tissue = pd.Series({1: 1.0, 2: 1.0})
    tissue.index.name = "mask_value"
    seg = Segmentation(structures={"put": tissue}, gm_fraction=None)
    long = _long([
        (1, 1, "NAA", 0, 10, 2.0, 1), (2, 1, "NAA", 0, 10, 4.0, 2),
        (1, 1, "Cre+PCr", 0, 5, 1.0, 1), (2, 1, "Cre+PCr", 0, 5, 1.0, 2),
    ])
    denom_sd = long[long.metabolite == "Cre+PCr"].set_index("mask_value")["sd"]
    res = aggregate(long, seg, denom_sd, ["NAA"], Gates())
    assert "snr" not in res.columns and "fwhm_ppm" not in res.columns


def test_metabolite_set_resolution(tmp_path):
    cfg = PipelineConfig(
        csv_path=tmp_path / "x.csv",
        structure_paths={},
        metabolite_set="core",
    )
    available = ["NAA", "Gln", "Glu", "GPC+Pch", "MYO", "Glu+Gln", "Cre+PCr", "Lac"]
    assert resolve_metabolite_set(available, cfg) == ["NAA", "Gln", "Glu", "GPC+Pch", "MYO"]

    cfg.metabolite_set = "all"
    got = resolve_metabolite_set(available, cfg)
    assert "Cre+PCr" not in got and "Lac" in got and len(got) == 7

    cfg.metabolite_set = "alt"
    cfg.alt_metabolites = ["Lac", "NAA"]
    assert resolve_metabolite_set(available, cfg) == ["Lac", "NAA"]


def test_core_tolerates_missing_metabolites_but_alt_does_not(tmp_path):
    """Widening CORE_METABOLITES must not break CSVs that predate the change.

    ``core`` is a default the user never typed, so a CSV missing one of its
    names is reported on without it. ``alt`` is typed by name, so it still
    raises — the two cases are not the same request.
    """
    cfg = PipelineConfig(
        csv_path=tmp_path / "x.csv",
        structure_paths={},
        metabolite_set="core",
    )
    older = ["NAA", "Gln", "Glu", "Cre+PCr"]  # no GPC+Pch, no MYO
    with pytest.warns(RuntimeWarning, match=r"GPC.Pch.*MYO|MYO.*GPC.Pch"):
        assert resolve_metabolite_set(older, cfg) == ["NAA", "Gln", "Glu"]

    # Nothing of core present at all is still an error, not an empty report.
    with pytest.raises(ValueError, match="none of the core metabolites"):
        resolve_metabolite_set(["Lac", "Cre+PCr"], cfg)

    cfg.metabolite_set = "alt"
    cfg.alt_metabolites = ["GPC+Pch"]
    with pytest.raises(ValueError, match=r"not in CSV: \['GPC\+Pch'\]"):
        resolve_metabolite_set(older, cfg)


def test_alt_metabolites_case_insensitive(tmp_path):
    cfg = PipelineConfig(
        csv_path=tmp_path / "x.csv",
        structure_paths={},
        metabolite_set="alt",
        alt_metabolites=["glu+gln", "  naa ", "CRE+PCR", "Lac"],
    )
    available = ["NAA", "Glu", "Glu+Gln", "Cre+PCr", "Lac"]
    # Resolves to the CSV's canonical casing; whitespace tolerated; denominator dropped.
    assert resolve_metabolite_set(available, cfg) == ["Glu+Gln", "NAA", "Lac"]

    cfg.alt_metabolites = ["nope", "naa"]
    with pytest.raises(ValueError, match=r"not in CSV: \['nope'\]"):
        resolve_metabolite_set(available, cfg)


def test_metabolite_set_requires_denominator(tmp_path):
    cfg = PipelineConfig(csv_path=tmp_path / "x.csv", structure_paths={})
    with pytest.raises(ValueError, match="denominator"):
        resolve_metabolite_set(["NAA", "Glu"], cfg)


def test_metabolite_gate_is_off_by_default_and_still_available():
    """It selected on the value, not the quality — so it is opt-in now.

    `%SD = SD/value`, so for a given absolute uncertainty a larger fitted value
    passes more easily. Measured across both studies, the sub-voxels the 30%
    gate kept averaged 94-205% higher than those it rejected.
    """
    import pandas as pd

    from mrsi_pipeline.analysis.gates import quality_pass
    from mrsi_pipeline.io.config import Gates

    idx = pd.Index([1, 2, 3], name="mask_value")
    metab_sd = pd.Series([5.0, 99.0, 5.0], index=idx)   # voxel 2 hopeless
    denom_sd = pd.Series([3.0, 3.0, 99.0], index=idx)   # voxel 3 denominator gone

    off = quality_pass(metab_sd, denom_sd, None, Gates())
    assert Gates().metab_crlb_limit is None
    assert list(off) == [True, True, False]  # only the denominator gates

    on = quality_pass(metab_sd, denom_sd, None, Gates(metab_crlb_limit=30.0))
    assert list(on) == [True, False, False]  # reproduces the old behaviour
