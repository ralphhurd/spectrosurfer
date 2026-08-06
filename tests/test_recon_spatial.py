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
