"""P-file geometry parsing (gated on the reference P-file being present)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("spec2nii")

from mrsi_pipeline.imaging.pfile import read_mrsi_geometry

PFILE = Path(
    os.environ.get(
        "MRSI_TEST_PFILE",
        "/Users/ralphh/Desktop/mrsi_data/testcsi_test/32599_5_1_pfile.7/P88064.7",
    )
)

pytestmark = pytest.mark.skipif(not PFILE.exists(), reason=f"P-file not found: {PFILE}")


@pytest.fixture(scope="module")
def geom():
    return read_mrsi_geometry(PFILE)


def test_revision_and_psd(geom):
    assert geom.revision == pytest.approx(30.0, abs=0.01)
    assert geom.psd.lower().startswith("probe")


def test_center_and_fov(geom):
    assert geom.center == pytest.approx([23.55, 1.91, -14.23], abs=0.05)
    assert geom.fov[0] == pytest.approx(160.0, abs=0.1)
    assert geom.fov[1] == pytest.approx(160.0, abs=0.1)
    assert geom.voxel_size[0] == pytest.approx(5.0, abs=0.01)


def test_direction_cosines_orthonormal(geom):
    for v in (geom.row_dir, geom.col_dir, geom.normal):
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-4)
    assert geom.row_dir @ geom.col_dir == pytest.approx(0.0, abs=1e-4)
    # ACPC-oblique: normal is mostly superior with an anterior tilt.
    assert abs(geom.normal[2]) > 0.9
    assert abs(geom.normal[1]) > 0.1


def test_matrix_and_press(geom):
    assert geom.matrix == (16, 16)
    assert geom.zerofill == 32
    assert geom.press_size == pytest.approx([45.0, 50.0, 10.0])
    assert geom.press_center == pytest.approx(geom.center, abs=0.05)


def test_interp_factor_from_header(geom):
    # 32 recon / 16 acquired = 2.0; matches what a user would type by hand.
    assert geom.interp_factor == pytest.approx(2.0)


def test_interp_factor_geometric_mean_when_anisotropic():
    # factor**2 must equal the areal oversampling (zf/nx)*(zf/ny).
    from mrsi_pipeline.imaging.pfile import MRSIGeometry

    g = object.__new__(MRSIGeometry)  # only matrix/zerofill are read
    g.matrix, g.zerofill = (14, 16), 32
    assert g.interp_factor == pytest.approx(((32 / 14) * (32 / 16)) ** 0.5)


def test_analyzed_grid_matches_csv_indices(geom):
    idx = geom.analyzed_indices(9)
    assert len(idx) == 81
    assert idx[0] == (12, 12) and idx[-1] == (20, 20)  # == testcsi53 CSV Col/Row
    assert geom.center_index == 16


def test_grid_centered_on_cell_16_16(geom):
    # The center cell (16,16) sits exactly at the MRSI/PRESS center.
    assert np.allclose(geom.cell_center(16, 16), geom.center, atol=1e-6)


def test_cell_and_press_corners_in_plane(geom):
    # Every analyzed cell center lies in the center plane (normal offset ~ 0).
    for ix, iy in geom.analyzed_indices(9):
        d = (geom.cell_center(ix, iy) - geom.center) @ geom.normal
        assert abs(d) < 1e-6
    corners = geom.press_corners()
    assert corners.shape == (4, 3)
    # PRESS rectangle spans its full size along row/col.
    span_row = (corners[1] - corners[0]) @ geom.row_dir
    span_col = (corners[3] - corners[0]) @ geom.col_dir
    assert span_row == pytest.approx(45.0, abs=0.1)
    assert span_col == pytest.approx(50.0, abs=0.1)


# --- panel C collection ---------------------------------------------------

def test_find_panel_c_prefers_scan_id_over_a_lone_match(tmp_path):
    """A shared batch out-dir holds one panel C per study.

    Picking the wrong one would file another study's spectra as this study's
    figure, which is worse than filing none.
    """
    from mrsi_pipeline.imaging.render import find_panel_c

    assert find_panel_c(tmp_path) is None  # nothing there yet

    (tmp_path / "testcsi53_panelC_spectra.png").write_bytes(b"a")
    assert find_panel_c(tmp_path) == tmp_path / "testcsi53_panelC_spectra.png"
    assert find_panel_c(tmp_path, "testcsi53") == tmp_path / "testcsi53_panelC_spectra.png"
    assert find_panel_c(tmp_path, "testcsi25") is None  # named, absent -> not a fallback

    (tmp_path / "testcsi25_panelC_spectra.png").write_bytes(b"b")
    assert find_panel_c(tmp_path) is None  # ambiguous without a scan id
    assert find_panel_c(tmp_path, "testcsi25") == tmp_path / "testcsi25_panelC_spectra.png"
