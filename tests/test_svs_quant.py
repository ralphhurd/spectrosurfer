"""SVS absolute-quantification wiring: water scale attach + mM post-correction."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mrsi_pipeline.imaging.pfile import MRSIGeometry
from mrsi_pipeline.lcmodel.regional import RegionCombination
from mrsi_pipeline.svs.cli import (
    _add_absolute_concentrations,
    _apply_water_scale,
)


def _geom(te_ms=30.0, tr_ms=2000.0) -> MRSIGeometry:
    z = np.zeros(3)
    return MRSIGeometry(
        center=z, row_dir=z, col_dir=z, normal=z, fov=(1.0, 1.0),
        slice_thickness=1.0, matrix=(1, 1), zerofill=1, press_center=z,
        press_size=np.ones(3), psd="slaser", revision=27.0,
        te_ms=te_ms, tr_ms=tr_ms,
    )


def _combo(region="svs3"):
    fid = np.ones(8, dtype=complex)
    return RegionCombination(region=region, fid=fid, mask_values=[1], weights=[1.0])


def test_apply_water_scale_attaches_reference_and_scaling():
    combo = _combo()
    result = SimpleNamespace(water=np.full(8, 5.0, dtype=complex))
    scale = _apply_water_scale(combo, result, _geom(),
                               {"gm": 0.5, "wm": 0.4, "csf": 0.1}, "3")
    assert scale is not None
    assert combo.water is not None and np.allclose(combo.water, 5.0)
    assert combo.wconc > 0 and combo.atth2o == 1.0  # cpb convention
    assert combo.attmet == 1.0


def test_apply_water_scale_without_te_tr_declines():
    combo = _combo()
    result = SimpleNamespace(water=np.ones(8, dtype=complex))
    scale = _apply_water_scale(combo, result, _geom(te_ms=float("nan")),
                               {"wm": 1.0}, "3")
    assert scale is None
    assert combo.water is None            # nothing attached -> stays ratio-only


def test_apply_water_scale_falls_back_without_segmentation():
    combo = _combo()
    result = SimpleNamespace(water=np.ones(8, dtype=complex))
    scale = _apply_water_scale(combo, result, _geom(), None, "3")
    assert scale is not None and scale.low_coverage    # WM default
    assert combo.water is not None


def test_add_absolute_concentrations_post_corrects_only_scaled_regions():
    from mrsi_pipeline.lcmodel.tab import Concentration, TabResult

    scaled = _combo("svs3")
    scaled.water = np.ones(8, dtype=complex)      # marks it water-scaled
    plain = _combo("spf4")                        # no water reference

    voxels = [("3", "P.7", "svs"), ("4", "P2.7", "spf")]
    geometries = {"3": _geom(), "4": _geom()}

    def _tab(pairs):
        return TabResult(
            concentrations=[Concentration(metabolite=m, concentration=c,
                                           pct_sd=5.0, ratio=0.0)
                            for m, c in pairs],
            fwhm_ppm=0.05, snr=20.0)

    fits = {
        "svs3": _tab([("NAA", 10.0), ("Tau", 3.0)]),
        "spf4": _tab([("NAA", 8.0)]),
    }
    frame = pd.DataFrame([
        {"structure": "svs3", "metabolite": "NAA"},
        {"structure": "svs3", "metabolite": "Tau"},   # untabulated relaxation
        {"structure": "spf4", "metabolite": "NAA"},    # region not water-scaled
    ])

    out = _add_absolute_concentrations(frame, [scaled, plain], fits, voxels, geometries)
    conc = {(r.structure, r.metabolite): r.conc_af for r in out.itertuples()}
    mM = {(r.structure, r.metabolite): r.conc_mM_af for r in out.itertuples()}

    # Apparent concentration is read from the fit for the water-scaled region.
    assert conc[("svs3", "NAA")] == 10.0
    # And the fully-relaxed value is boosted (divided by its factor < 1).
    assert mM[("svs3", "NAA")] > 10.0
    # Untabulated metabolite: filled with the assumed T2 and marked so (2026-09-29).
    from mrsi_pipeline.quant.relaxation import ASSUMED_T2_MS
    src = {(r.structure, r.metabolite): r.conc_mM_source for r in out.itertuples()}
    assert conc[("svs3", "Tau")] == 3.0
    assert mM[("svs3", "Tau")] == round(3.0 / math.exp(-30.0 / ASSUMED_T2_MS), 2)
    assert src[("svs3", "Tau")] == "assumed T2" and src[("svs3", "NAA")] == "literature"
    # Unscaled region: both NaN, never a ratio masquerading as a concentration.
    assert math.isnan(conc[("spf4", "NAA")]) and math.isnan(mM[("spf4", "NAA")])


def test_sums_are_their_parts_lipids_stay_blank_and_mM_has_two_decimals():
    from mrsi_pipeline.lcmodel.tab import Concentration, TabResult

    scaled = _combo("svs3")
    scaled.water = np.ones(8, dtype=complex)
    pairs = [("NAA", 10.0), ("NAAG", 1.0), ("NAA+NAAG", 11.0), ("GABA", 1.5),
             ("Cre", 6.0), ("GABA+Cre", 7.5), ("Lip13a", 4.0), ("MM09+Lip09", 9.0)]
    fits = {"svs3": TabResult(
        concentrations=[Concentration(metabolite=m, concentration=c, pct_sd=5.0, ratio=0.0)
                        for m, c in pairs], fwhm_ppm=0.05, snr=20.0)}
    frame = pd.DataFrame([{"structure": "svs3", "metabolite": m} for m, _ in pairs])
    out = _add_absolute_concentrations(frame, [scaled], fits, [("3", "P.7", "svs")],
                                       {"3": _geom()}).set_index("metabolite")
    naa, naag = out.loc["NAA", "conc_mM_af"], out.loc["NAAG", "conc_mM_af"]
    assert out.loc["NAA+NAAG", "conc_mM_af"] == pytest.approx(naa + naag, abs=0.011)
    assert out.loc["NAA+NAAG", "conc_mM_source"] == "sum"
    assert out.loc["GABA+Cre", "conc_mM_source"] == "sum (assumed T2)"
    for lip in ("Lip13a", "MM09+Lip09"):
        assert math.isnan(out.loc[lip, "conc_mM_af"]) and out.loc[lip, "conc_mM_source"] == ""
    for v in out["conc_mM_af"].dropna():
        assert round(v, 2) == v


def test_water_scaling_counts_labelled_csf_only_sulcal_as_grey_matter():
    """RH 2026-09-30 (option 2): the in-mask unlabelled ('sulcal') voxels did not
    dilute the metabolites as CSF must, so the water scaling ignores them as CSF."""
    from mrsi_pipeline.quant.relaxation import water_scaling
    from mrsi_pipeline.svs.compose import scaling_fractions
    comp = {"gm": 0.40, "wm": 0.30, "csf": 0.30, "csf_ventricular": 0.05, "acc": 0.2}
    f = scaling_fractions(comp)
    assert f == pytest.approx({"gm": 0.65, "wm": 0.30, "csf": 0.05})
    # lower WCONC than treating all 30 % as CSF -> lower (less inflated) concentrations
    assert water_scaling(f, 30, 2000).wconc < water_scaling(comp, 30, 2000).wconc
    # a pre-0.10.0 composition (no csf_ventricular) is used as it is
    old = {"gm": 0.5, "wm": 0.4, "csf": 0.1}
    assert scaling_fractions(old) == pytest.approx(old)
