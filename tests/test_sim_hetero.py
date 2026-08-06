"""Heterogeneous phantoms: composition that varies in space."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.hetero import (GM_WM_RATIO, composition_maps,
                                      overlap_gate, region_truth)


@pytest.fixture
def gm():
    """A left-to-right grey-matter gradient on the analysed grid."""
    return np.tile(np.linspace(0.1, 0.9, 9), (9, 1))


def test_zero_contrast_reproduces_a_uniform_phantom_exactly(gm):
    """The control every heterogeneous arm needs: without it, a difference
    cannot be attributed to heterogeneity rather than to the rebuild."""
    maps = composition_maps(gm, (16, 16), contrast=0.0)
    for weights in maps.values():
        assert weights == pytest.approx(np.ones((16, 16)))


def test_the_mean_composition_is_held_as_contrast_rises(gm):
    """Otherwise changing the contrast changes the region's mean as well as its
    spread, and the two effects cannot be told apart."""
    for contrast in (0.5, 1.0, 2.0):
        maps = composition_maps(gm, (16, 16), contrast=contrast)
        for weights in maps.values():
            assert weights.mean() == pytest.approx(1.0)


def test_contrast_scales_the_spread(gm):
    one = composition_maps(gm, (16, 16), contrast=1.0)["Glu"]
    two = composition_maps(gm, (16, 16), contrast=2.0)["Glu"]
    assert two.std() > 1.8 * one.std()


def test_metabolites_move_in_their_own_directions(gm):
    """GPC is higher in white matter where Glu is higher in grey, so their maps
    must be anti-correlated — which is what makes a displaced ratio wrong."""
    maps = composition_maps(gm, (16, 16), contrast=1.0)
    assert GM_WM_RATIO["Glu"] > 1.0 and GM_WM_RATIO["GPC"] < 1.0
    correlation = np.corrcoef(maps["Glu"].ravel(), maps["GPC"].ravel())[0, 1]
    assert correlation < -0.9


def test_tcr_is_nearly_invariant_by_construction(gm):
    """Cre up and PCr down, so the denominator barely moves and a ratio's
    numerator carries the tissue effect."""
    maps = composition_maps(gm, (16, 16), contrast=1.0)
    tcr = 0.552 * maps["Cre"] + 0.448 * maps["PCr"]
    assert tcr.std() < 0.4 * maps["Glu"].std()


def test_region_truth_is_the_weighted_mean_not_the_nominal_truth(gm):
    """An average-then-fit estimate scored against the nominal truth would be
    charged for the region's composition rather than its own error."""
    maps = composition_maps(gm, (16, 16), contrast=1.0)
    amplitudes = {"Glu": 574.0, "NAA": 834.0}
    whole = region_truth(amplitudes, maps)
    assert whole["Glu"] == pytest.approx(574.0)          # mean is held

    mask = np.zeros((16, 16), dtype=bool)
    mask[:, :8] = True                                    # the low-GM half
    half = region_truth(amplitudes, maps, mask=mask)
    assert half["Glu"] < whole["Glu"]


def test_a_metabolite_absent_from_the_ratios_is_uniform(gm):
    maps = composition_maps(gm, (16, 16), contrast=1.0)
    assert "Lac" not in maps
    assert region_truth({"Lac": 10.0}, maps)["Lac"] == pytest.approx(10.0)


def test_the_overlap_gate_is_geometry_only():
    """Its whole justification: known pre-fit and independent of every measured
    value, which %SD, S/N, sigma and FWHM all fail."""
    keep = overlap_gate((32, 32), (160.0, 160.0), (45.0, 50.0), threshold=0.9)
    assert keep.dtype == bool
    assert keep[16, 16]                        # the centre survives
    assert not keep[0, 0]                      # far outside the box does not
    # Stricter thresholds keep fewer voxels, monotonically.
    loose = overlap_gate((32, 32), (160.0, 160.0), (45.0, 50.0), threshold=0.5)
    assert loose.sum() > keep.sum()
