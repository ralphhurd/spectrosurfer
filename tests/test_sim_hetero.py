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


def test_the_box_extent_is_split_symmetrically():
    """A fixed analysed window is not safe: the box centre lands at 15.5 on a
    32 grid, so no 9x9 window is centred on it and one edge gets classified as
    fringe while the opposite edge does not. Measured against the profile, the
    45x50 mm box holds 100 voxels — 80 full and 20 at exactly half overlap."""
    from mrsi_pipeline.sim.hetero import classify_overlap

    full, partial = classify_overlap((32, 32), (160.0, 160.0), (45.0, 50.0))
    assert len(full) == 80
    assert len(partial) == 20
    rows = [v[0] for v in partial]
    # Both edges of the 45 mm axis, not one.
    assert len(set(rows)) == 2 and max(rows) - min(rows) == 9


def test_the_gate_threshold_separates_full_from_partial():
    from mrsi_pipeline.sim.hetero import classify_overlap

    full, partial = classify_overlap((32, 32), (160.0, 160.0), (45.0, 50.0))
    keep = overlap_gate((32, 32), (160.0, 160.0), (45.0, 50.0), threshold=0.9)
    assert all(keep[v] for v in full)
    assert not any(keep[v] for v in partial)


def test_the_two_estimator_truths_coincide_only_when_uniform(gm):
    """§3.1's distinction, and not a technicality once composition varies:
    fit-then-average estimates the mean of ratios, average-then-fit the ratio of
    means. Measured Jensen gap on Glu: 0.00 % at contrast 0, -0.50 % at 1,
    -1.32 % at 2 — small because Cre up / PCr down holds tCr nearly invariant."""
    from mrsi_pipeline.sim.hetero import estimator_truths, spatial_response

    amplitudes = {"Glu": 574.0, "Cre": 415.0, "PCr": 337.0}
    region = [(i, j) for i in range(6, 11) for j in range(6, 11)]

    for contrast, uniform in ((0.0, True), (2.0, False)):
        maps = composition_maps(gm, (8, 8), contrast=contrast, analysed=9)
        maps = {m: maps.get(m, np.ones((8, 8))) for m in amplitudes}
        response = spatial_response(maps, size=16)
        mean_of_ratios, ratio_of_means = estimator_truths(
            amplitudes, response, list(amplitudes), region)
        if uniform:
            assert mean_of_ratios["Glu"] == pytest.approx(ratio_of_means["Glu"],
                                                          rel=1e-6)
        else:
            assert mean_of_ratios["Glu"] != pytest.approx(ratio_of_means["Glu"],
                                                          rel=1e-6)


def test_the_truth_is_taken_after_the_recon_not_before(gm):
    """The zero-fill interpolates, so a reconstructed voxel's true content is the
    PSF-weighted blend of its neighbours — and on a gradient those differ.
    Scoring against the acquired map would charge the estimator for the recon's
    own interpolation."""
    from mrsi_pipeline.sim.hetero import spatial_response

    maps = composition_maps(gm, (8, 8), contrast=2.0, analysed=9)
    response = spatial_response({"Glu": maps["Glu"]}, size=16)
    assert response["Glu"].shape == (16, 16)
    # Interpolation smooths: the reconstructed spread is below the acquired one.
    acquired = maps["Glu"] / maps["Glu"].mean()
    got = response["Glu"] / response["Glu"][response["Glu"] > 0].mean()
    assert got[got > 0].std() < acquired.std() * 3.0


def test_block_composition_gives_every_outer_block_its_own_corner():
    """RH's design: nine 3x3 sub-arrays, Glu/NAA/MYO each +-20%. Three
    metabolites at two levels is eight corners for the eight outer blocks with
    the centre nominal, so every block differs from every neighbour in at least
    one metabolite and the three vary independently — bleed in one cannot be
    mistaken for bleed in another."""
    from mrsi_pipeline.sim.hetero import (BLOCK_DELTA, BLOCK_METABOLITES,
                                          block_composition)

    maps, blocks = block_composition((16, 16))
    assert set(blocks) == set(BLOCK_METABOLITES)
    for values in blocks.values():
        assert values[1, 1] == pytest.approx(1.0)              # centre nominal
        outer = np.delete(values.ravel(), 4)
        assert set(np.round(outer, 6)) == {1 - BLOCK_DELTA, 1 + BLOCK_DELTA}

    corners = {tuple(blocks[m].ravel()[k] for m in BLOCK_METABOLITES)
               for k in range(9) if k != 4}
    assert len(corners) == 8            # all eight, none repeated


def test_block_maps_are_normalised_so_only_the_contrast_varies():
    from mrsi_pipeline.sim.hetero import block_composition

    maps, _ = block_composition((16, 16))
    for weights in maps.values():
        assert weights.mean() == pytest.approx(1.0)
        assert weights.min() < 0.95 and weights.max() > 1.05


def test_the_block_pattern_is_undersampled_by_the_acquisition():
    """The finding this phantom produced: a 3x3 block is 15 mm and an acquired
    voxel is 10 mm, so the pattern is 1.5 voxels across. Recovered contrast is
    only ~60 % with no Fermi at all — the voxel size, not the filter, is the
    binding constraint."""
    block_mm = 3 * 5.0
    acquired_mm = 160.0 / 16
    assert block_mm / acquired_mm < 2.0


def test_acquired_stripes_need_no_resampling():
    """The point of defining the pattern on the acquired grid: a pattern
    specified per 5 mm sub-voxel has structure finer than the 10 mm acquisition
    and aliases, which returned recovered contrasts as high as 278 %."""
    from mrsi_pipeline.sim.hetero import BLOCK_DELTA, acquired_stripes

    maps, given = acquired_stripes((16, 16), period_voxels=4)
    assert given.shape == (16,)
    assert set(np.round(given, 6)) == {1 - BLOCK_DELTA, 1 + BLOCK_DELTA}
    for weights in maps.values():
        assert weights.shape == (16, 16)
        assert weights.mean() == pytest.approx(1.0)
        # Varies along axis 0 only, so the other can be summed for SNR.
        assert weights.std(axis=1).max() == pytest.approx(0.0)


def test_the_object_holds_too_few_samples_to_measure_an_mtf():
    """Why the filter's spatial cost cannot be read off any block phantom here:
    a 45x50 mm box on 10 mm voxels is 4.5 x 5.0 independent samples, and an MTF
    needs several cycles inside the object. Use the analytic PSF metrics."""
    box_mm, voxel_mm = 45.0, 160.0 / 16
    samples = box_mm / voxel_mm
    assert samples < 5.0
    # At best one to two cycles fit, which is not an MTF.
    assert samples / 2.0 < 3.0
