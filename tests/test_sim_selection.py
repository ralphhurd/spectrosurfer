"""Chemical shift displacement in the phantom.

The load-bearing property is that a sub-millimetre shift survives being sampled
onto a 10 mm grid. A binary mask would quantise it to nothing and the simulation
would silently contain no displacement at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.selection import (
    DEFAULT_REFOCUS_BANDWIDTH_HZ,
    displacement_mm,
    metabolite_profiles,
    selection_profile,
)

HZPPM = 127.798625          # testcsi53's measured field
MATRIX = (16, 16)
FOV = (160.0, 160.0)
BOX = (45.0, 50.0)
PPM = {"NAA": 2.01, "Glu": 2.35, "Cre+PCr": 3.03, "MYO": 3.56}


def test_displacement_matches_the_hand_calculation():
    """NAA against Cre+PCr on the 50 mm axis at 12 kHz: 0.54 mm."""
    naa = displacement_mm(2.01, 50.0, hzppm=HZPPM)
    tcr = displacement_mm(3.03, 50.0, hzppm=HZPPM)
    assert naa - tcr == pytest.approx(-0.544, abs=0.005)
    assert abs(naa - tcr) / 5.0 == pytest.approx(0.109, abs=0.002)  # 11% of a sub-voxel

    glu = displacement_mm(2.35, 50.0, hzppm=HZPPM)
    assert glu - tcr == pytest.approx(-0.363, abs=0.005)


def test_relative_displacement_is_independent_of_the_transmit_frequency():
    """The absolute shift depends on the RF centre; a ratio's does not.

    That is why an unconfirmed transmit frequency does not invalidate the
    metabolite-to-metabolite numbers.
    """
    for centre in (4.7, 3.0, 2.5):
        naa = displacement_mm(2.01, 50.0, hzppm=HZPPM, rf_center_ppm=centre)
        tcr = displacement_mm(3.03, 50.0, hzppm=HZPPM, rf_center_ppm=centre)
        assert naa - tcr == pytest.approx(-0.544, abs=0.005)


def test_displacement_scales_inversely_with_bandwidth():
    """A corrected vendor bandwidth rescales every result linearly."""
    a = displacement_mm(2.01, 50.0, hzppm=HZPPM, bandwidth_hz=12000.0)
    b = displacement_mm(2.01, 50.0, hzppm=HZPPM, bandwidth_hz=6000.0)
    assert b == pytest.approx(2 * a)


def test_a_metabolite_at_the_transmit_frequency_does_not_move():
    assert displacement_mm(4.7, 50.0, hzppm=HZPPM) == pytest.approx(0.0)


def test_profile_is_partial_at_the_edge_and_full_inside():
    p = selection_profile(MATRIX, FOV, BOX)
    assert p.max() == pytest.approx(1.0)          # interior voxels fully inside
    assert p.min() == pytest.approx(0.0)          # corner voxels fully outside
    # A 45 x 50 mm box in a 160 mm FOV of 10 mm voxels covers 4.5 x 5 voxels,
    # so the edges must be fractional rather than a rounded whole number.
    assert np.any((p > 0.01) & (p < 0.99))
    # Total area is conserved: sum of fractions x voxel area == box area.
    voxel_area = (FOV[0] / MATRIX[0]) * (FOV[1] / MATRIX[1])
    assert p.sum() * voxel_area == pytest.approx(BOX[0] * BOX[1], rel=1e-9)


def test_a_sub_millimetre_shift_survives_the_10mm_grid():
    """The whole point. A binary mask would lose this entirely."""
    base = selection_profile(MATRIX, FOV, BOX)
    shifted = selection_profile(MATRIX, FOV, BOX, shift_mm=(0.0, -0.544))
    delta = shifted - base
    assert np.abs(delta).max() > 0.05          # visible, not quantised away

    # Total moved area: both y edges move by the shift, over the box's full
    # x extent. The profile is separable, so this is exactly
    # (box_x / voxel_x) * (2 * shift / voxel_y) — the 2 is the two edges.
    vx, vy = FOV[0] / MATRIX[0], FOV[1] / MATRIX[1]
    assert np.abs(delta).sum() == pytest.approx(
        (BOX[0] / vx) * (2 * 0.544 / vy), rel=0.02)
    # It moves the edges and leaves the interior alone — that is why the bias is
    # a fringe effect rather than a global scale error.
    assert np.abs(delta)[base > 0.99].max() == pytest.approx(0.0, abs=1e-12)


def test_profiles_displace_in_opposite_directions_either_side_of_the_transmit():
    """NAA and Glu one way, MYO the other — a signature no generic edge effect has."""
    profiles = metabolite_profiles(PPM, MATRIX, FOV, BOX, hzppm=HZPPM)
    ref = profiles["Cre+PCr"]

    def centroid(p):
        y = np.arange(p.shape[1])
        return float((p.sum(axis=0) * y).sum() / p.sum())

    assert centroid(profiles["NAA"]) < centroid(ref)   # lower ppm -> one way
    assert centroid(profiles["Glu"]) < centroid(ref)
    assert centroid(profiles["MYO"]) > centroid(ref)   # higher ppm -> the other


def test_the_bandwidth_default_is_the_refocusing_one():
    """In-plane is defined by refocusing; excitation applies to the 10 mm slice."""
    assert DEFAULT_REFOCUS_BANDWIDTH_HZ == 12000.0
