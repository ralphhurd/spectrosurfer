"""Out-of-volume water QC.

The failure this exists to catch — a focal shim pushing out-of-PRESS water clear
of the suppression stop-band, so a nearby channel is weighted by an artefact —
does not occur in either study to hand. The flagging logic is therefore tested
against synthetic inputs; the real data only confirms the check stays quiet when
it should.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mrsi_pipeline.recon.qc import (
    press_mask,
    water_band_energy,
    water_containment,
)

PFILE = Path(os.environ.get(
    "MRSI_TEST_PFILE",
    "/Users/ralphh/Desktop/mrsi_data/testcsi_test/32599_5_1_pfile.7/P88064.7",
))


# --- flagging ------------------------------------------------------------


def test_contained_water_is_not_flagged():
    inside = np.full(8, 100.0)
    outside = np.full(8, 10.0)
    result = water_containment(inside, outside)
    assert result.flagged == []
    assert result.median_ratio == pytest.approx(0.1)
    assert "all channels contained" in result.summary()


def test_channel_with_more_water_outside_than_inside_is_flagged():
    inside = np.full(8, 100.0)
    outside = np.full(8, 10.0)
    outside[5] = 150.0  # artefact-dominated channel
    result = water_containment(inside, outside)
    assert result.flagged == [5]
    assert result.worst == 5
    assert "FLAGGED" in result.summary()


def test_outlier_is_caught_well_before_parity():
    """The point of the outlier rule: one bad channel among many good ones.

    A ratio of 0.5 is nowhere near "more water outside than inside", but against
    a median of 0.1 it is the channel that will carry a wrong weight.
    """
    inside = np.full(16, 100.0)
    outside = np.full(16, 10.0)
    outside[3] = 50.0
    result = water_containment(inside, outside)
    assert 3 in result.flagged
    assert result.ratio[3] < result.ratio_limit  # not caught by the absolute test


def test_zero_signal_channel_does_not_divide_by_zero():
    inside = np.array([100.0, 0.0])
    outside = np.array([10.0, 10.0])
    result = water_containment(inside, outside)
    assert np.isfinite(result.ratio).all()
    assert result.ratio[1] == 0.0  # no in-volume signal -> ratio is not "bad"


# --- the PRESS mask ------------------------------------------------------


def test_press_mask_covers_the_excited_volume():
    """45x50 mm of a 160 mm FOV on a 16x16 grid is ~5x5 central voxels.

    ⚠️ This used to assert the mask was **flip-symmetric** (``mask ==
    mask[::-1]``), and that assumption is wrong. 🔑 k=0 IS sampled and an even
    number of phase encodes is **asymmetric about it** (RH), so the samples run
    ``-n/2 .. n/2-1``: index 0 exists and its mirror index 16 does not.
    Symmetry is about **index n/2**, not about the array. Demanding array-flip
    symmetry is what forced the old ``(n-1)/2`` centre and put the mask half a
    voxel low.
    """
    from mrsi_pipeline.imaging.pfile import MRSIGeometry

    geometry = object.__new__(MRSIGeometry)
    geometry.fov = (160.0, 160.0)
    geometry.press_size = np.array([45.0, 50.0, 10.0])

    mask = press_mask(geometry, (16, 16))
    assert mask.shape == (16, 16)
    assert 16 <= mask.sum() <= 42, mask.sum()
    # Centred on isocenter, and the corners are outside.
    assert mask[8, 8] and not mask[0, 0] and not mask[15, 15]
    # Symmetric about n/2 = 8: every included offset has its opposite, for the
    # offsets the grid can actually represent (+8 has no partner at -8).
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    assert (rows[0] + rows[-1]) / 2.0 == 8.0, rows
    assert (cols[0] + cols[-1]) / 2.0 == 8.0, cols


def test_press_mask_uses_the_acquired_voxel_not_the_recon_voxel():
    """Using fov/zerofill would shrink the mask by the interpolation factor."""
    from mrsi_pipeline.imaging.pfile import MRSIGeometry

    geometry = object.__new__(MRSIGeometry)
    geometry.fov = (160.0, 160.0)
    geometry.press_size = np.array([45.0, 50.0, 10.0])

    acquired = press_mask(geometry, (16, 16)).sum()
    interpolated = press_mask(geometry, (32, 32)).sum()
    # Same physical volume, so a 2x finer grid holds ~4x the voxels.
    assert interpolated > 3 * acquired


# --- against real data ---------------------------------------------------


@pytest.mark.skipif(not PFILE.exists(), reason="P-file not present")
def test_real_study_water_is_contained():
    """Neither study is focally shimmed, so the check should stay quiet."""
    from mrsi_pipeline.recon.recon import reconstruct

    result = reconstruct(PFILE, fermi=True)
    assert result.water is not None
    assert result.water.ratio.shape == (result.layout.n_coils,)
    assert result.water.flagged == [], result.water.summary()
    # Water belongs inside the excited volume by a wide margin.
    assert result.water.ratio.max() < 0.5


@pytest.mark.skipif(not PFILE.exists(), reason="P-file not present")
def test_water_band_energy_separates_inside_from_outside():
    from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
    from mrsi_pipeline.recon.pfile_data import read_layout, read_coil_kspace
    from mrsi_pipeline.recon.spatial import kspace_to_image

    layout = read_layout(PFILE)
    geometry = read_mrsi_geometry(PFILE)
    mask = press_mask(geometry, layout.matrix)
    image = kspace_to_image(read_coil_kspace(PFILE, 0, layout))

    inside, outside = water_band_energy(
        image, layout.spectral_width, 127.765093, mask)
    assert inside > outside, "water should be strongest inside the excited volume"
