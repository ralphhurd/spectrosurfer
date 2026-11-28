"""The recon's spatial transforms, and the forward model a simulation needs."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.recon import spatial



def test_image_to_acquired_kspace_inverts_kspace_to_image():
    """The forward model a simulation needs, and the test that was missing.

    `image_to_kspace` is a different step in the chain — it re-grids an already
    reconstructed image before the zerofill, paired with
    `kspace_to_image_inverse`. Using it as a forward model applies `fft` four
    times instead of cancelling: the object moved from (6,6) to (7,0) and picked
    up a factor of nx*ny. A **uniform** phantom cannot see that, since every
    voxel holds the same spectrum, so nothing downstream caught it.
    """
    rng = np.random.default_rng(0)
    image = (rng.normal(size=(16, 16, 8)) + 1j * rng.normal(size=(16, 16, 8)))

    kspace = spatial.image_to_acquired_kspace(image)
    assert spatial.kspace_to_image(kspace) == pytest.approx(image)

    # And the other direction, so neither convention can drift alone.
    ks = (rng.normal(size=(16, 16, 8)) + 1j * rng.normal(size=(16, 16, 8)))
    assert spatial.image_to_acquired_kspace(
        spatial.kspace_to_image(ks)) == pytest.approx(ks)


def test_a_point_object_lands_where_it_was_put():
    """The failure mode in plain terms: the object must not move."""
    image = np.zeros((16, 16, 4), dtype=complex)
    image[6, 9, :] = 1.0
    back = spatial.kspace_to_image(spatial.image_to_acquired_kspace(image))
    assert np.unravel_index(np.abs(back[:, :, 0]).argmax(), (16, 16)) == (6, 9)


def test_freq_dir_1_is_rotated_90_degrees_about_isocentre():
    """testcsi56 s16 (RH, 2026-11-28): a freq_dir 1 scan's image is rotated
    against the geometry: out[r, c] = image[(-c) mod n, r] about isocentre n/2,
    so a cell 3 rows down and 2 cols left moves to 2 rows up and 3 cols left.
    freq_dir 2 is untouched and the isocentre stays put."""
    n = 16
    image = np.zeros((n, n, 2), dtype=complex)
    image[8 + 3, 8 - 2] = 1.0                      # 3 rows down, 2 cols left
    image[8, 8] = 2.0                              # isocentre
    out = spatial.reorient_freq_dir(image, 1)
    assert out[8, 8, 0] == 2.0
    assert np.argwhere(np.abs(out[:, :, 0]) == 1.0).tolist() == [[8 - 2, 8 - 3]]
    assert out[8 - 2, 8 - 3, 0] == image[11, 6, 0]
    assert spatial.reorient_freq_dir(image, 2) is image
    # a permutation: four rotations return the original
    x = np.random.default_rng(1).normal(size=(n, n, 3))
    y = x
    for _ in range(4):
        y = spatial.reorient_freq_dir(y, 1)
    assert np.array_equal(y, x)
    with pytest.raises(ValueError):
        spatial.reorient_freq_dir(np.zeros((16, 14, 2)), 1)
