"""Repairing sub-voxels whose residual water came back the wrong way up.

⚠️ The frequencies here are not decorative. ``_band_value`` maps
``ppm = 4.7 - hz/hzppm``, so water sits at **0 Hz** and NAA at **+345 Hz**
(2.0 ppm). An earlier version of this file put its "metabolite" at -300 Hz,
which is 7.05 ppm -- outside the 0.5-4.0 band the function integrates -- so
those tests were measuring noise and passing for no reason.
"""
import numpy as np

from mrsi_pipeline.recon.phase import (CLASSIFY_BAND_PPM, ON_AXIS_DEG,
                                       WaterPhaseRepair, repair_water_phase)

SW, HZPPM, PTS = 5000.0, 127.8, 1024
NAA_HZ = (4.7 - 2.0) * HZPPM          # +345 Hz
WATER_HZ = 0.0                        # 4.7 ppm by construction


#: ⚠️ TWO fixture traps, both of which made the CODE look broken:
#:
#: 1. Both lines must DECAY AWAY inside the 0.205 s acquisition. Giving the
#:    water T2 = 0.30 s truncated it, and a truncated line's sinc wings leak
#:    across the whole spectrum.
#: 2. Even untruncated, a LORENTZIAN water at 6x the metabolite amplitude puts
#:    enough tail under the 0.5-4.0 ppm band to dominate it -- so flipping the
#:    water flipped both bands and their relative phase hardly moved.
#:
#: Hence a GAUSSIAN water: at 345 Hz away it is 65 sigma out and contributes
#: nothing. Real residual water is neither, but the fixture only needs a clean
#: water line whose phase is the thing under test.
WATER_T, METAB_T2 = 0.03, 0.05


#: Residual water relative to the metabolites. ⚠️ 6.0 is HARSHER THAN REAL
#: DATA (testcsi50 s8 runs about 2.4) and it matters: even at NAA, 345 Hz from
#: water, a 6x water wing shifted the band enough to put a true inversion at
#: 148 deg instead of 180 -- inside the threshold, so the flip was missed. Real
#: inversions in that study measure 164-177 deg.
WATER_TO_METAB = 2.4


def _voxel(water_phase=0.0, water_amp=WATER_TO_METAB, metab_amp=1.0, seed=0):
    """One sub-voxel: a metabolite line plus residual water at a given phase."""
    rng = np.random.default_rng(seed)
    t = np.arange(PTS) / SW
    naa = metab_amp * np.exp(2j*np.pi*NAA_HZ*t) * np.exp(-t/METAB_T2)
    water = (water_amp * np.exp(1j*water_phase)
             * np.exp(2j*np.pi*WATER_HZ*t) * np.exp(-(t/WATER_T)**2))
    noise = 0.001*(rng.normal(size=PTS) + 1j*rng.normal(size=PTS))
    return naa + water + noise


def _grid(phases, **kw):
    return np.array([_voxel(water_phase=p, seed=i, **kw)
                     for i, p in enumerate(phases)])


def test_a_grid_that_agrees_is_returned_untouched():
    """🔑 The property that makes this safe to leave on by default.

    Not "almost unchanged" -- unchanged. Nine of the ten real series measured
    hit this path, so every existing study must produce the numbers it always
    produced.
    """
    g = _grid([0.0] * 12)
    out, info = repair_water_phase(g, g, sw=SW, hzppm=HZPPM)
    assert info.flipped.sum() == 0
    assert info.unrepairable.sum() == 0
    assert np.array_equal(out, g)


def test_an_inverted_sub_voxel_is_flipped():
    g = _grid([0.0]*10 + [np.pi])
    out, info = repair_water_phase(g, g, sw=SW, hzppm=HZPPM)
    assert info.flipped.sum() == 1 and info.flipped[-1]
    assert np.allclose(out[-1], -g[-1])
    assert np.array_equal(out[:-1], g[:-1])      # the rest are not touched


def test_a_voxel_on_the_null_is_flagged_not_repaired():
    """⚠️ Water part-way round is the suppression null, and NO phase operation
    recovers it: ECC already keyed on a reference that meant nothing."""
    g = _grid([0.0]*10 + [np.pi/2])
    out, info = repair_water_phase(g, g, sw=SW, hzppm=HZPPM)
    assert info.unrepairable[-1] and not info.flipped[-1]
    assert np.array_equal(out, g), "flagged, but the data is left alone"


def test_the_axis_is_measured_from_the_grid_not_assumed_to_be_zero():
    """🔑 Across ten real series the axis sat at +48 to +88 deg, never 0.

    Testing against zero flips healthy voxels -- which is how an earlier
    version damaged the ACC region of testcsi51_6.
    """
    offset = np.deg2rad(70.0)
    g = _grid([offset] * 12)
    out, info = repair_water_phase(g, g, sw=SW, hzppm=HZPPM)
    assert abs(np.degrees(info.axis) - 70.0) < ON_AXIS_DEG
    assert info.flipped.sum() == 0 and info.unrepairable.sum() == 0
    assert np.array_equal(out, g)


def test_an_inversion_is_found_even_on_a_rotated_axis():
    g = _grid([np.deg2rad(70.0)]*10 + [np.deg2rad(70.0) + np.pi])
    out, info = repair_water_phase(g, g, sw=SW, hzppm=HZPPM)
    assert info.flipped.sum() == 1 and info.flipped[-1]


def test_a_voxel_with_no_metabolites_is_never_judged():
    g = _grid([0.0]*10 + [np.pi])
    g[-1] = g[-1] * 1e-6                     # nothing to phase, only noise
    out, info = repair_water_phase(g, g, sw=SW, hzppm=HZPPM)
    assert info.weak[-1]
    assert not info.flipped[-1] and not info.unrepairable[-1]


def test_classification_uses_the_pre_ecc_grid():
    """ECC erases the water phase, so the repair must be told what it was."""
    g = _grid([0.0]*10 + [np.pi])
    post = g * np.exp(1j * 0.4)              # stands in for ECC's rotation
    out, info = repair_water_phase(post, g, sw=SW, hzppm=HZPPM)
    assert info.flipped[-1]
    assert np.allclose(out[-1], -post[-1]), "the flip lands on the fitted data"


def test_summary_names_both_populations():
    g = _grid([0.0]*8 + [np.pi, np.pi/2])
    _, info = repair_water_phase(g, g, sw=SW, hzppm=HZPPM)
    text = info.summary(len(g))
    assert "flipped" in text and "NOT repairable" in text
    assert isinstance(info, WaterPhaseRepair)
