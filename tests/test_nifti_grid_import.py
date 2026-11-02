"""MRSI grid import from NIfTI-MRS (recon/nifti_grid.py and its dispatch)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("nibabel")
pytest.importorskip("nifti_mrs")

from mrsi_pipeline.grid.reconcile import GridSpec  # noqa: E402
from mrsi_pipeline.imaging.pfile import read_mrsi_geometry  # noqa: E402
from mrsi_pipeline.io import nifti_mrs as nm  # noqa: E402
from mrsi_pipeline.recon import nifti_grid as ng  # noqa: E402
from mrsi_pipeline.recon.pfile_data import read_layout  # noqa: E402
from mrsi_pipeline.recon.recon import reconstruct  # noqa: E402

DWELL, CF = 2e-4, 127.799117


def _oblique_geometry(zf=32):
    from mrsi_pipeline.imaging.pfile import MRSIGeometry
    th = np.radians(17.0)
    row = np.array([-1.0, 0.0, 0.0])
    col = np.array([0.0, -np.cos(th), -np.sin(th)])
    return MRSIGeometry(center=np.array([2.0, 30.0, 15.0]), row_dir=row, col_dir=col,
                        normal=np.cross(row, col), fov=(160.0, 160.0), slice_thickness=10.0,
                        matrix=(16, 16), zerofill=zf, press_center=np.array([2.0, 31.0, 15.0]),
                        press_size=np.array([78.0, 59.0, 10.0]), psd="slaser_cni", revision=30.0,
                        te_ms=30.0, tr_ms=2000.0, series_desc="MRSI Cortical sLASER 30 CHESS")


def _volume(zf=32, n=256):
    rng = np.random.default_rng(3)
    return rng.standard_normal((zf, zf, n)) + 1j * rng.standard_normal((zf, zf, n))


def test_our_export_round_trips_geometry_and_cells(tmp_path):
    g, vol = _oblique_geometry(), _volume()
    grid = GridSpec(col_min=12, col_max=20, row_min=11, row_max=21)
    p = nm.write_mrsi(tmp_path / "box", vol, g, dwell_s=DWELL, spectrometer_frequency_mhz=CF,
                      echo_time_s=0.03, repetition_time_s=2.0, grid=grid)
    g2 = read_mrsi_geometry(p)
    for f in ("center", "row_dir", "col_dir", "normal", "press_center", "press_size"):
        np.testing.assert_allclose(getattr(g2, f), getattr(g, f), atol=1e-5)
    assert (g2.zerofill, g2.matrix, g2.fov, g2.slice_thickness) == (32, (16, 16), (160.0, 160.0), 10.0)
    assert g2.te_ms == pytest.approx(30.0) and g2.psd == "slaser_cni"
    r = reconstruct(p, ecc_zf=object())          # ecc_zf ignored for our exports
    assert r.volume.shape == (32, 32, 256) and r.ecc_zf is None
    np.testing.assert_allclose(r.volume[11:22, 12:21], vol[11:22, 12:21], atol=1e-12)
    assert not r.volume[:11].any() and not r.volume[:, :12].any()
    np.testing.assert_allclose(r.voxel(16, 16), vol[16, 16], atol=1e-12)
    assert read_layout(p).points == 256 and read_layout(p).spectral_width == pytest.approx(1 / DWELL)


def _foreign(tmp_path, nx=12, ny=10, n=128, dyn=0, coil=0, nz=1):
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    rng = np.random.default_rng(1)
    shape = (nx, ny, nz, n) + ((coil,) if coil else ()) + ((dyn,) if dyn else ())
    data = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    a = np.array([[0, -6.0, 0, 30], [5.0, 0, 0, -20], [0, 0, 12.0, 8], [0, 0, 0, 1]])
    tags = (["DIM_COIL"] if coil else []) + (["DIM_DYN"] if dyn else [])
    tags += [None] * (3 - len(tags))
    img = gen_nifti_mrs(data, DWELL, CF, affine=a, dim_tags=tags, no_conj=False)
    p = tmp_path / "foreign.nii.gz"
    img.save(p)
    return p, data, a


def test_foreign_grid_geometry_follows_the_affine(tmp_path):
    p, data, a = _foreign(tmp_path)
    g = read_mrsi_geometry(p)
    assert g.zerofill == 12 and g.matrix == (12, 10) and g.interp_factor == pytest.approx(1.0)
    for col, row in ((0, 0), (6, 6), (11, 9), (3, 7)):
        np.testing.assert_allclose(g.cell_center(col, row), (a @ [col, row, 0, 1])[:3], atol=1e-9)
    assert g.slice_thickness == pytest.approx(12.0)
    r = reconstruct(p)
    np.testing.assert_allclose(r.voxel(4, 7), data[4, 7, 0], atol=1e-12)    # LCModel convention
    assert r.physical_grid().n_cols % 2 == 1 and r.physical_grid().n_rows % 2 == 1


def test_foreign_grid_dyn_is_averaged_and_ecc_applied(tmp_path):
    from mrsi_pipeline.recon.ecc import ECCSettings
    p, data, _ = _foreign(tmp_path, dyn=3)
    r = reconstruct(p)
    np.testing.assert_allclose(r.voxel(2, 3), data[2, 3, 0].mean(axis=-1), atol=1e-12)
    r2 = reconstruct(p, ecc_zf=ECCSettings(reference="smooth"))
    assert r2.ecc_zf is not None and not np.allclose(r2.volume, r2.volume_pre_ecc)


@pytest.mark.parametrize("kw, msg", [(dict(coil=4), "coil"), (dict(nz=3), "2D")])
def test_foreign_grid_refusals(tmp_path, kw, msg):
    p, _, _ = _foreign(tmp_path, **kw)
    with pytest.raises(ValueError, match=msg):
        reconstruct(p)


def test_single_voxel_is_sent_to_mrsi_svs(tmp_path):
    p = nm.write_svs(tmp_path / "v", np.ones(64, complex), dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    with pytest.raises(ValueError, match="mrsi-svs"):
        read_mrsi_geometry(p)


def test_exclude_coils_refused(tmp_path):
    p, _, _ = _foreign(tmp_path)
    with pytest.raises(ValueError, match="combined"):
        reconstruct(p, exclude_coils=[1])


def test_sidecar_acquired_matrix_sets_the_zero_fill_factor(tmp_path):
    p, _, _ = _foreign(tmp_path, nx=12, ny=12)
    ng.write_sidecar(p, acquired_matrix=(6, 6))
    g = read_mrsi_geometry(p)
    assert g.matrix == (6, 6) and g.interp_factor == pytest.approx(2.0)
    (tmp_path / "b").mkdir()
    p2, _, _ = _foreign(tmp_path / "b", nx=12, ny=10)
    ng.write_sidecar(p2, acquired_matrix=(6, 5))
    assert read_mrsi_geometry(p2).interp_factor == pytest.approx(2.0)     # per axis: 12/6, 10/5
    with pytest.raises(ValueError, match="within"):
        ng.write_sidecar(p2, acquired_matrix=(20, 5))


def test_sidecar_press_cells_select_an_off_centre_block(tmp_path):
    p, _, a = _foreign(tmp_path, nx=12, ny=10)
    ng.write_sidecar(p, press_cells=(1, 5, 2, 6))            # 5 x 5 cells, off centre
    g = read_mrsi_geometry(p)
    cells = g.analyzed_indices()
    assert sorted({c for c, _ in cells}) == [1, 2, 3, 4, 5]
    assert sorted({r for _, r in cells}) == [2, 3, 4, 5, 6]
    assert g.analysis_center == (3, 4)
    np.testing.assert_allclose(g.press_center, (a @ [3, 4, 0, 1])[:3])
    pg = reconstruct(p).physical_grid()
    assert (pg.col_min, pg.col_max, pg.row_min, pg.row_max) == (1, 5, 2, 6)


def test_sidecar_press_size_and_centre_and_refusals(tmp_path):
    p, _, a = _foreign(tmp_path, nx=12, ny=12)
    centre = (a @ [8, 3, 0, 1])[:3]
    ng.write_sidecar(p, press_size_mm=(15.0, 18.0, 12.0), press_center_ras=centre)   # 6 mm / 5 mm voxels
    g = read_mrsi_geometry(p)
    assert g.analysis_center == (8, 3) and g.analyzed_shape() == (3, 3)
    ng.write_sidecar(p, press_size_mm=(60.0, 50.0, 12.0))                            # 11 x 11 about (8, 3)
    with pytest.raises(ValueError, match="runs off"):
        read_mrsi_geometry(p)
    ng.write_sidecar(p, press_size_mm=(15.0, 18.0, 12.0), press_center_ras=(a @ [30, 3, 0, 1])[:3])
    with pytest.raises(ValueError, match="outside the grid"):
        read_mrsi_geometry(p)


def test_sidecar_refused_for_our_exports(tmp_path):
    g, vol = _oblique_geometry(), _volume()
    p = nm.write_mrsi(tmp_path / "ours", vol, g, dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    with pytest.raises(ValueError, match="its geometry is in the file"):
        ng.write_sidecar(p, acquired_matrix=(8, 8))


def test_pfile_geometry_keeps_the_grid_centre():
    g = _oblique_geometry()
    assert g.box_cell is None and g.analysis_center == (16, 16)
    cells = g.analyzed_indices()
    assert min(c for c, _ in cells) + max(c for c, _ in cells) == 32


def test_cli_writes_and_reports(tmp_path, capsys):
    from mrsi_pipeline.cli.nifti_geometry import main
    p, _, _ = _foreign(tmp_path, nx=12, ny=12)
    assert main([str(p), "--acquired-matrix", "6", "6", "--press-cells", "2", "8", "3", "9"]) == 0
    out = capsys.readouterr().out
    assert "zero-fill factor 2.000" in out and "analysed 7 x 7 cells: columns 2-8, rows 3-9" in out
    assert ng.sidecar_path(p).is_file()
