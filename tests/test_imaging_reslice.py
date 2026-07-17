"""Reslice/geometry math on synthetic volumes (no external data needed)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from mrsi_pipeline.imaging.dicom import Volume
from mrsi_pipeline.imaging.reslice import sample_plane


def _ramp_volume(shape=(20, 24, 16), spacing=2.0, origin=(-10.0, -12.0, -8.0)):
    # data[i,j,k] = i, so world x correlates with intensity through the affine.
    data = np.broadcast_to(
        np.arange(shape[0])[:, None, None], shape
    ).astype(np.float32).copy()
    aff = np.diag([spacing, spacing, spacing, 1.0])
    aff[:3, 3] = origin
    return Volume(data=data, affine=aff)


def test_world_to_voxel_roundtrip():
    vol = _ramp_volume()
    ijk = np.array([[3.0, 5.0, 7.0], [0.0, 0.0, 0.0], [10.0, 2.0, 4.0]])
    world = (np.c_[ijk, np.ones(len(ijk))] @ vol.affine.T)[:, :3]
    back = vol.world_to_voxel(world)
    assert np.allclose(back, ijk, atol=1e-6)


def test_sample_plane_axis_aligned_recovers_ramp():
    vol = _ramp_volume(spacing=2.0, origin=(-10.0, -12.0, -8.0))
    center = np.array([0.0, 0.0, 0.0])
    pl = sample_plane(vol, center, [1, 0, 0], [0, 1, 0], fov_u=16, fov_v=16, px_u=32, px_v=32)
    # Intensity == voxel i == (world_x - origin_x)/spacing; increases along +u (x).
    row = pl.image[pl.image.shape[0] // 2]
    assert row[-1] > row[0]  # ramp increases left->right
    # World x=0 -> i = (0 - (-10))/2 = 5 -> intensity ~5 at center column.
    assert pl.image[pl.image.shape[0] // 2, pl.image.shape[1] // 2] == pytest.approx(5.0, abs=0.3)


def test_sample_plane_locates_point_source():
    shape = (20, 24, 16)
    data = np.zeros(shape, np.float32)
    data[12, 6, 8] = 100.0
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = [-10.0, -12.0, -8.0]
    vol = Volume(data=data, affine=aff)
    world = (aff @ np.array([12, 6, 8, 1.0]))[:3]  # RAS of the bright voxel

    pl = sample_plane(vol, world, [1, 0, 0], [0, 1, 0], 8, 8, 32, 32, order=0)
    assert pl.image.max() == pytest.approx(100.0)
    # The 2mm source fills a block of pixels; its centroid sits at the plane
    # center (the point we centered on).
    bright = pl.image >= pl.image.max()
    bs, as_ = np.where(bright)
    assert as_.mean() == pytest.approx(15.5, abs=1.0)
    assert bs.mean() == pytest.approx(15.5, abs=1.0)


def test_plane_world_to_pixel():
    vol = _ramp_volume()
    center = np.array([1.0, 2.0, 3.0])
    pl = sample_plane(vol, center, [1, 0, 0], [0, 1, 0], 10, 10, 20, 20)
    # A point 3mm along u and -2mm along v from center.
    p = center + 3 * pl.u_dir - 2 * pl.v_dir
    uv = pl.world_to_pixel(p)
    assert uv == pytest.approx([3.0, -2.0], abs=1e-6)
