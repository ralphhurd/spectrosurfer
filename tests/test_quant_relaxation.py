"""Tissue-water scaling and 3T relaxation correction (Gasparovic 2006)."""

from __future__ import annotations

import math

import pytest

from mrsi_pipeline.quant.relaxation import (
    PURE_WATER_MM,
    WATER_DENSITY,
    fallback_scaling,
    metabolite_factor,
    relax_att,
    water_scaling,
)

TE, TR = 30.0, 2000.0


def test_relax_att_limits():
    # Fully relaxed (TR huge) and no echo (TE 0) -> no attenuation.
    assert relax_att(1000.0, 100.0, te_ms=0.0, tr_ms=1e9) == pytest.approx(1.0)
    # Either mechanism only attenuates, never amplifies.
    r = relax_att(1000.0, 100.0, te_ms=TE, tr_ms=TR)
    assert 0.0 < r < 1.0


def test_pure_wm_reproduces_the_lcmodel_default_wconc():
    """WCONC for a pure white-matter voxel ~ LCModel's own 35880 default."""
    ws = water_scaling({"wm": 1.0}, TE, TR)
    assert ws.wconc == pytest.approx(PURE_WATER_MM * WATER_DENSITY["wm"], rel=1e-6)
    assert ws.wconc == pytest.approx(36111.0, abs=1.0)   # within a hair of 35880


def test_csf_raises_wconc_on_a_parenchymal_basis():
    """More CSF -> higher metabolite concentration per unit parenchyma
    (the (1 - f_csf) correction), so WCONC rises with CSF fraction."""
    low = water_scaling({"gm": 0.45, "wm": 0.45, "csf": 0.10}, TE, TR).wconc
    high = water_scaling({"gm": 0.30, "wm": 0.30, "csf": 0.40}, TE, TR).wconc
    assert high > low


def test_fractions_are_renormalised_over_the_three_tissues():
    """A box only half-covered by brain still yields fractions summing to 1
    and is flagged low-coverage."""
    ws = water_scaling({"gm": 0.15, "wm": 0.1, "csf": 0.05}, TE, TR)  # sums to 0.3
    assert sum(ws.fractions.values()) == pytest.approx(1.0)
    assert ws.low_coverage is True


def test_atth2o_is_one_matching_cpb():
    """The acquired water reference is taken at face value (ATTH2O=1), the cpb-mrs
    convention on this shared 37 C basis — an explicit water relaxation attenuation
    double-counted its calibrated WCONC and pulled concentrations ~1.5x low."""
    ws = water_scaling({"gm": 0.4, "wm": 0.4, "csf": 0.2}, TE, TR)
    assert ws.atth2o == 1.0


def test_fallback_is_white_matter_and_flagged():
    fb = fallback_scaling(TE, TR)
    assert fb.fractions == {"gm": 0.0, "wm": 1.0, "csf": 0.0}
    assert fb.low_coverage is True


def test_metabolite_factor_known_and_unknown():
    naa = metabolite_factor("NAA", TE, TR)
    assert 0.0 < naa < 1.0
    # Shorter-T2 creatine is attenuated more than NAA at the same TE.
    assert metabolite_factor("Cr", TE, TR) < naa
    # An untabulated metabolite returns None (never a silent 1.0).
    assert metabolite_factor("Tau", TE, TR) is None


def test_all_tissue_voxel_does_not_divide_by_zero():
    ws = water_scaling({"csf": 1.0}, TE, TR)
    assert math.isfinite(ws.wconc) and ws.wconc > 0


def test_creatine_uses_deelchand_laser_ch3_ch2_proton_weighted():
    """RH 2026-09-30: CH3 195 / CH2 161 ms (Deelchand 2018, LASER), proton-weighted."""
    import math
    from mrsi_pipeline.quant.relaxation import ASSUMED_T2_MS, metabolite_factor_or_assumed
    f, src = metabolite_factor_or_assumed("Cre", 30.0)
    expected = (3 * math.exp(-30 / 195) + 2 * math.exp(-30 / 161)) / 5
    assert f == pytest.approx(expected) and src == "literature"
    assert 1 / f == pytest.approx(1.181, abs=0.001)          # was 1.218 at 152 ms
    assert metabolite_factor("PCr", 30.0, 2000.0) == pytest.approx(expected)
    assert ASSUMED_T2_MS == 202.0                            # untabulated ones unchanged
