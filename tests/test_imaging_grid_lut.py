"""Grid/PRESS projection (synthetic geometry) and the phase LUT."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from mrsi_pipeline.imaging.grid import macro_polygons, press_polygon, subvoxel_polygons
from mrsi_pipeline.imaging.lut import map_hz_to_index, phase_cmap_norm
from mrsi_pipeline.imaging.pfile import MRSIGeometry
from mrsi_pipeline.imaging.reslice import Plane


def _axis_aligned_geom():
    return MRSIGeometry(
        center=np.zeros(3),
        row_dir=np.array([1.0, 0, 0]),
        col_dir=np.array([0, 1.0, 0]),
        normal=np.array([0, 0, 1.0]),
        fov=(160.0, 160.0),
        slice_thickness=10.0,
        matrix=(16, 16),
        zerofill=32,
        press_center=np.zeros(3),
        press_size=np.array([45.0, 50.0, 10.0]),
        psd="probe",
        revision=30.0,
    )


def _plane():
    return Plane(
        image=np.zeros((10, 10)),
        center=np.zeros(3),
        u_dir=np.array([1.0, 0, 0]),
        v_dir=np.array([0, 1.0, 0]),
        fov_u=160.0,
        fov_v=160.0,
    )


def test_subvoxel_and_macro_counts_and_sizes():
    g, pl = _axis_aligned_geom(), _plane()
    subs = subvoxel_polygons(g, pl, 9)
    assert len(subs) == 81
    # each sub-voxel is 5mm (160/32)
    side = np.ptp(subs[0].uv[:, 0])
    assert side == pytest.approx(5.0)

    macros = macro_polygons(g, pl, n=9, block=3)
    assert len(macros) == 9
    m0 = macros[0].uv
    assert np.ptp(m0[:, 0]) == pytest.approx(15.0)  # 3 * 5mm
    assert np.ptp(m0[:, 1]) == pytest.approx(15.0)
    # 9 distinct colors
    assert len({m.color for m in macros}) == 9


def test_analyzed_grid_and_press_extents():
    g, pl = _axis_aligned_geom(), _plane()
    subs = subvoxel_polygons(g, pl, 9)
    allu = np.concatenate([s.uv for s in subs])
    assert np.ptp(allu[:, 0]) == pytest.approx(45.0)  # 9 * 5mm
    press = press_polygon(g, pl)
    assert press.shape == (4, 2)
    assert np.ptp(press[:, 0]) == pytest.approx(45.0)
    assert np.ptp(press[:, 1]) == pytest.approx(50.0)


def test_phase_lut_boundaries():
    cmap, norm = phase_cmap_norm()
    assert cmap.N == 16
    assert map_hz_to_index(-219.0) == 0
    assert map_hz_to_index(219.0) == 15
    assert map_hz_to_index(0.0) == 8
    # out-of-range clamps
    assert map_hz_to_index(-500.0) == 0
    assert map_hz_to_index(500.0) == 15
    assert list(map_hz_to_index([-219, 0, 219])) == [0, 8, 15]
