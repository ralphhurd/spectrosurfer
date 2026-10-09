"""P-file geometry parsing (gated on the reference P-file being present)."""

from __future__ import annotations

import os
import types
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


def test_panel_c_is_found_in_the_figures_directory(tmp_path):
    """Where the recon writes it now — beside the other panels."""
    from mrsi_pipeline.imaging.render import figures_dir, find_panel_c

    figs = figures_dir(tmp_path, "32599", "testcsi53")
    assert figs == tmp_path / "32599_figures"
    figs.mkdir()
    # Legacy exam-named file is still found (studies fitted before the rename).
    (figs / "32599_panelC.png").write_bytes(b"")
    assert find_panel_c(tmp_path, "testcsi53", "32599") == figs / "32599_panelC.png"
    # But the scan-id name wins when both are present — so two same-exam series
    # in one out-dir keep their own panels.
    (figs / "testcsi53_panelC.png").write_bytes(b"")
    assert find_panel_c(tmp_path, "testcsi53", "32599") == figs / "testcsi53_panelC.png"


def test_figures_dir_falls_back_to_the_scan_id(tmp_path):
    """A study whose directories carry no exam number still gets one home."""
    from mrsi_pipeline.imaging.render import figures_dir

    assert figures_dir(tmp_path, None, "testcsi53") == tmp_path / "testcsi53_figures"
    assert figures_dir(tmp_path) == tmp_path / "figures"


def test_legacy_panel_c_is_still_found(tmp_path):
    """A study fitted before the move keeps working.

    Re-running the recon to relocate one PNG would cost an hour of LCModel, so
    the old root location stays readable — read, never written.
    """
    from mrsi_pipeline.imaging.render import find_panel_c

    (tmp_path / "testcsi53_panelC_spectra.png").write_bytes(b"")
    assert find_panel_c(tmp_path, "testcsi53", "32599") == \
        tmp_path / "testcsi53_panelC_spectra.png"


def test_recon_writes_panel_c_into_the_figures_directory(tmp_path, monkeypatch):
    """The recon files panel C with the other panels, not at the output root.

    A user who never opens the imaging page would otherwise find one panel loose
    at the root and the rest filed — which is how it behaved, and what this
    pins. The renderer is stubbed: what is under test is *where* it is told to
    write, not the plot.
    """
    import argparse

    from mrsi_pipeline.recon import cli
    from mrsi_pipeline.recon import spectra

    study = tmp_path / "study"
    (study / "32599_2_1.dicom").mkdir(parents=True)
    (study / "32599_5_1_pfile.7").mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()

    seen = {}

    def fake_render(fids, grid, out, **kwargs):
        seen["out"] = Path(out)
        Path(out).write_bytes(b"")

    monkeypatch.setattr(spectra, "render_spectral_grid", fake_render)

    args = argparse.Namespace(data_dir=study, fermi=False, ecc=False, ecc_zf=False,
                              ecc_extrapolation="linear", fermi_diameter=75.0,
                              fermi_transition=40.0)
    result = types.SimpleNamespace(
        layout=types.SimpleNamespace(spectral_width=2000.0))
    noise = types.SimpleNamespace(variance=1.0)
    cli._render_spectra(args, result, None, None, noise, out_root, "testcsi53", 127.765)

    # Filed in the exam's figures directory, but named by SCAN ID so two same-exam
    # MRSI series reconstructed into one out-dir do not overwrite each other.
    assert seen["out"] == out_root / "32599_figures" / "testcsi53_panelC.png"


def test_cell_16_16_is_the_prescription_centre():
    """The isocenter cell is (16,16), and it is geometry, not convention.

    ``center_index`` is ``zerofill // 2``, and ``cell_center`` is defined so
    that cell is exactly at ``geom.center`` — the prescription centre read from
    the P-file. Pinning it synthetically means the integration test is no longer
    the only thing standing between a numbering change and silently shifted
    labels, and unlike that test this needs no data on disk.
    """
    import numpy as np

    from mrsi_pipeline.imaging.pfile import MRSIGeometry

    geom = MRSIGeometry(
        center=np.array([23.5, 1.9, -14.2]), row_dir=np.array([-1.0, 0, 0]),
        col_dir=np.array([0.0, -0.972, -0.234]), normal=np.array([0, 0, 1.0]),
        fov=(160.0, 160.0), slice_thickness=10.0, matrix=(16, 16), zerofill=32,
        press_center=np.array([23.5, 1.9, -14.2]),
        press_size=np.array([45.0, 50.0, 10.0]), psd="PROBE-sL3", revision=30.0,
    )
    assert geom.center_index == 16
    assert np.allclose(geom.cell_center(16, 16), geom.center)
    # One cell away is one voxel away — no half-cell offset hiding in there.
    assert np.linalg.norm(geom.cell_center(17, 16) - geom.center) == \
        pytest.approx(geom.voxel_size[0])

    cols = sorted({ix for ix, _ in geom.analyzed_indices()})
    assert cols[0] == 12 and cols[-1] == 20, "9-wide grid must be 12..20"


def test_phase_map_is_chosen_by_resolution_not_series_number(tmp_path):
    """Two B0 maps are not equivalent: the coarse one is a shim input.

    testcsi53 carries `GE HOSpatch FOV28` at 128x128 / 3.29 mm (series 4) and
    `GE HOS FOV28` at 64x64 / 6.59 mm (series 10). The coarse map is the LATER
    series, so "latest wins" picks the wrong one — and the old code sorted names
    lexically, putting `_4_` after `_10_`, which contradicted its own docstring
    and only accidentally gave the right answer.
    """
    from mrsi_pipeline.imaging.discover import SeriesDir

    fine = SeriesDir(path=tmp_path / "32599_4_2.dicom",
                     description="GE HOSpatch FOV28", rows=128, slice_mm=3.29)
    coarse = SeriesDir(path=tmp_path / "32599_10_2.dicom",
                       description="GE HOS FOV28", rows=64, slice_mm=6.59)
    best = sorted([coarse, fine], key=lambda s: s.resolution_key, reverse=True)[0]
    assert best is fine, "the finer map must win despite the lower series number"

    # Equal resolution falls back to the later series, numerically.
    a = SeriesDir(path=tmp_path / "32599_4_2.dicom", description="x",
                  rows=128, slice_mm=3.29)
    b = SeriesDir(path=tmp_path / "32599_10_2.dicom", description="x",
                  rows=128, slice_mm=3.29)
    assert sorted([a, b], key=lambda s: s.resolution_key, reverse=True)[0] is b

    assert "128x128" in fine.label and "3.29 mm" in fine.label


def test_each_mrsi_gets_the_last_field_map_acquired_before_it(monkeypatch, tmp_path):
    # testcsi39's layout: shim iterations before each MRSI, a finer HOSpatch after.
    from datetime import datetime

    from mrsi_pipeline.imaging import discover
    from mrsi_pipeline.imaging.discover import SeriesDir, phase_before

    def m(name, hh, mi, ss, rows=64):
        return SeriesDir(tmp_path / f"25953_{name}.dicom", "GE HOS FOV28", rows=rows,
                         slice_mm=6.6, acquired=datetime(2022, 9, 23, hh, mi, ss))
    maps = [m("3_3", 16, 10, 13), m("5_3", 16, 21, 23), m("7_5", 16, 36, 10),
            m("7_6", 16, 37, 12), m("11_1", 16, 56, 17, rows=128)]
    times = {"P4": datetime(2022, 9, 23, 16, 12), "P8": datetime(2022, 9, 23, 16, 38),
             "early": datetime(2022, 9, 23, 15, 0), "same_minute": datetime(2022, 9, 23, 16, 37)}
    monkeypatch.setattr(discover, "pfile_acquired", lambda p: times.get(str(p)))
    assert phase_before(maps, "P4").path.name == "25953_3_3.dicom"
    assert phase_before(maps, "P8").path.name == "25953_7_6.dicom"     # not the finer 11_1
    # P-file times are to the minute: a map within that minute counts as before.
    assert phase_before(maps, "same_minute").path.name == "25953_7_6.dicom"
    # No map before the MRSI, or no time at all: the finest, as before.
    assert phase_before(maps, "early").path.name == "25953_11_1.dicom"
    assert phase_before(maps, "unknown").path.name == "25953_11_1.dicom"
