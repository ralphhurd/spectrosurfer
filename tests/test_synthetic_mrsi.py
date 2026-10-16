"""Synthetic MRSI session pieces: fine-grid sampling, fractions, dates, PHI scan."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from mrsi_pipeline.synthetic import phi
from mrsi_pipeline.synthetic.labels import CLASSES, CORTICAL_GM, NON_BRAIN, WM
from mrsi_pipeline.synthetic.mrsi import SessionSpec, fine_points, ge_datetime, tissue_fractions


def _geom():
    return SimpleNamespace(matrix=(16, 16), fov=(160.0, 160.0), slice_thickness=10.0,
                           center=np.array([1.0, 2.0, 30.0]),
                           row_dir=np.array([1.0, 0.0, 0.0]), col_dir=np.array([0.0, 1.0, 0.0]),
                           normal=np.array([0.0, 0.0, 1.0]))


def test_fine_points_follow_the_measured_grid_convention():
    spec = SessionSpec(inplane_samples=1, slab_samples=1)
    pts = fine_points(_geom(), 4, spec)
    assert pts.shape == (64, 64, 1, 3)
    # axis 0 runs along col_dir, axis 1 along row_dir, DC at n/2, 2.5 mm cells
    np.testing.assert_allclose(pts[32, 32, 0], [1.0, 2.0, 30.0])
    np.testing.assert_allclose(pts[40, 18, 0], [1.0 + (18 - 32) * 2.5, 2.0 + 8 * 2.5, 30.0])


def test_tissue_fractions_sample_classes_and_call_outside_non_brain():
    classes = np.full((200, 200, 100), CLASSES.index(WM), np.int8)
    classes[:100] = CLASSES.index(CORTICAL_GM)                # x < 0 is grey
    affine = np.eye(4)
    affine[:3, 3] = (-100, -100, -20)                          # index 0 at x = -100 mm
    pts = fine_points(_geom(), 4, SessionSpec())
    fr = tissue_fractions(classes, affine, pts)
    assert set(fr) == set(CLASSES)
    total = sum(fr.values())
    np.testing.assert_allclose(total, 1.0)
    x = pts[..., 0].mean(axis=-1)
    assert fr[CORTICAL_GM][x < -5].min() == 1.0 and fr[WM][x > 5].min() == 1.0
    far = tissue_fractions(classes, affine, pts + np.array([0, 0, 500.0]))
    assert far[NON_BRAIN].min() == 1.0


def test_ge_datetime_counts_years_from_1900():
    assert ge_datetime("20260101", "093000") == {"rhr_rh_scan_date": "01/01/126",
                                                 "rhr_rh_scan_time": "09:30"}


def test_phi_scan_matches_numbers_only_whole(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"orientation -0.0099793261807258441 exam none SYNTHNAME")
    assert phi.scan([tmp_path], [b"25844"]) == []
    f.write_bytes(b"exam 25844 here")
    assert phi.scan([tmp_path], [b"25844"]) == [(f, b"25844")]
    f.write_bytes(b"xxDOE^JANExx")
    assert phi.scan([tmp_path], [b"DOE^JANE"]) == [(f, b"DOE^JANE")]
