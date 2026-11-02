"""Single-voxel NIfTI-MRS writer/reader (io/nifti_mrs.py)."""
from __future__ import annotations

import json
import types

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
pytest.importorskip("nifti_mrs")

from mrs_core.lcmodel.raw import write_raw  # noqa: E402

from mrsi_pipeline.io import nifti_mrs as nm  # noqa: E402

DWELL, CF = 2e-4, 127.799117


def _fid(n=1024, seed=0):
    t = np.arange(n) * DWELL
    rng = np.random.default_rng(seed)
    # two decaying lines at distinct offsets (Hz), plus a little noise
    f = 1.0 * np.exp(2j * np.pi * -339.0 * t) + 0.5 * np.exp(2j * np.pi * 150.0 * t)
    return f * np.exp(-t / 0.08) + 1e-3 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def test_round_trip_single(tmp_path):
    fid = _fid()
    p = nm.write_svs(tmp_path / "one", fid, dwell_s=DWELL, spectrometer_frequency_mhz=CF,
                     echo_time_s=0.030, repetition_time_s=2.0,
                     user={"SpectroSurfer": ({"case": "test"}, "provenance")})
    assert p.name == "one.nii.gz"
    back, info = nm.read_svs(p)
    np.testing.assert_allclose(back, fid, rtol=0, atol=1e-12)
    assert info["dwell_s"] == pytest.approx(DWELL)
    assert info["spectrometer_frequency_mhz"] == pytest.approx(CF)
    assert info["nucleus"] == "1H" and info["echo_time_s"] == pytest.approx(0.030)
    assert info["hdr_ext"]["SpectroSurfer"]["case"] == "test"      # user key, with its Description


def test_round_trip_draws_dim_dyn(tmp_path):
    draws = np.stack([_fid(seed=k) for k in range(5)])
    p = nm.write_svs(tmp_path / "draws.nii.gz", draws, dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    img = nib.load(str(p))
    assert img.shape == (1, 1, 1, 1024, 5)
    back, info = nm.read_svs(p)
    np.testing.assert_allclose(back, draws, atol=1e-12)
    assert info["dim_tags"][0] == "DIM_DYN"


def test_valid_nifti_mrs(tmp_path):
    from nifti_mrs.nifti_mrs import NIFTI_MRS
    from nifti_mrs.validator import validate_nifti_mrs
    p = nm.write_svs(tmp_path / "v", _fid(), dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    validate_nifti_mrs(NIFTI_MRS(str(p)))               # the package's own loader + validator


def test_convention_naa_on_the_positive_side_as_spec2nii_vendor_files(tmp_path):
    """Stored data keep our FID as is: a line at +340 Hz (NAA in our convention) is at
    +340 Hz on disk, the side spec2nii's Siemens conversions put NAA on (and where
    Osprey's loader reads it as ~2.0 ppm)."""
    n = 2048
    t = np.arange(n) * DWELL
    fid = np.exp(2j * np.pi * 340.0 * t) * np.exp(-t / 0.1)
    p = nm.write_svs(tmp_path / "naa", fid, dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    stored = np.asarray(nib.load(str(p)).dataobj)[0, 0, 0]
    f = np.fft.fftshift(np.fft.fftfreq(n, DWELL))
    assert f[np.argmax(np.abs(np.fft.fftshift(np.fft.fft(stored))))] == pytest.approx(340.0, abs=3)
    np.testing.assert_allclose(stored, fid, atol=1e-12)


def test_spec2nii_raw_converter_is_the_conjugate(tmp_path):
    """spec2nii's LCModel .RAW converter conjugates, the opposite of its vendor
    converters for our data, so our files are its conjugate. Recorded, not copied."""
    other = pytest.importorskip("spec2nii.other_formats")
    fid = _fid()
    raw = write_raw(tmp_path / "x.RAW", fid, "x")
    args = types.SimpleNamespace(file=str(raw), bandwidth=1 / DWELL, imagingfreq=CF, nucleus="1H",
                                 affine=None, fileout="x_spec2nii")
    imgs, _ = other.lcm_raw(args)
    imgs[0].save(tmp_path / "x_spec2nii.nii.gz")
    ours = nm.write_svs(tmp_path / "x_ours", fid, dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    a = np.asarray(nib.load(str(tmp_path / "x_spec2nii.nii.gz")).dataobj)
    b = np.asarray(nib.load(str(ours)).dataobj)
    np.testing.assert_allclose(b, np.conj(a), rtol=0, atol=1e-5 * np.abs(a).max())
    ha = json.loads(nib.load(str(tmp_path / "x_spec2nii.nii.gz")).header.extensions[0].get_content())
    assert ha["SpectrometerFrequency"][0] == pytest.approx(CF)


SIEMENS_DICOM = (__import__("pathlib").Path.home() / "Desktop/MRS_data/Siemens piglet PRESS/"
                 "No-Surgery/svs_se_30_2/svs_se_30.dcm")


@pytest.mark.skipif(not SIEMENS_DICOM.is_file(), reason="Siemens SVS DICOM not on this machine")
def test_matches_spec2nii_siemens_dicom_conversion(tmp_path):
    """The reference: spec2nii's conversion of a real Siemens DICOM stores exactly the
    FID our Siemens reader gives (our convention), so ours and its agree on disk."""
    import shutil
    import subprocess
    import sys
    from mrsi_pipeline.svs.siemens import read_siemens_svs
    (tmp_path / "in").mkdir()
    shutil.copy(SIEMENS_DICOM, tmp_path / "in")
    exe = __import__("pathlib").Path(sys.executable).with_name("spec2nii")
    subprocess.run([str(exe), "dicom", "-o", str(tmp_path / "out"), "-f", "s", str(tmp_path / "in")],
                   check=True, capture_output=True)
    stored = np.asarray(nib.load(str(tmp_path / "out" / "s.nii.gz")).dataobj).reshape(-1)
    ours = read_siemens_svs(SIEMENS_DICOM).fid
    n = min(len(ours), len(stored))
    corr = abs(np.vdot(ours[:n], stored[:n])) / (np.linalg.norm(ours[:n]) * np.linalg.norm(stored[:n]))
    assert corr > 0.9999
    p = nm.write_svs(tmp_path / "ours", ours, dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    np.testing.assert_allclose(np.asarray(nib.load(str(p)).dataobj)[0, 0, 0], ours, atol=1e-12)


def test_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        nm.write_svs(tmp_path / "r", np.ones(16), dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    with pytest.raises(ValueError):
        nm.write_svs(tmp_path / "r", np.ones((2, 2, 16), complex), dwell_s=DWELL,
                     spectrometer_frequency_mhz=CF)


# ---- MRSI grid -------------------------------------------------------------------

def _oblique_geometry(zf=32):
    from mrsi_pipeline.imaging.pfile import MRSIGeometry
    th = np.radians(17.0)                      # AC-PC-like tilt about the RL axis
    row = np.array([-1.0, 0.0, 0.0])           # +column runs R -> L
    col = np.array([0.0, -np.cos(th), -np.sin(th)])
    normal = np.cross(row, col)
    return MRSIGeometry(center=np.array([2.0, 30.0, 15.0]), row_dir=row, col_dir=col, normal=normal,
                        fov=(160.0, 160.0), slice_thickness=10.0, matrix=(16, 16), zerofill=zf,
                        press_center=np.array([2.0, 31.0, 15.0]), press_size=np.array([78.0, 59.0, 10.0]),
                        psd="slaser_cni", revision=30.0, te_ms=30.0, tr_ms=2000.0,
                        series_desc="MRSI Cortical sLASER 30 CHESS")


def _volume(zf=32, n=256):
    rng = np.random.default_rng(3)
    return rng.standard_normal((zf, zf, n)) + 1j * rng.standard_normal((zf, zf, n))


def test_mrsi_affine_puts_each_voxel_at_its_cell_center():
    g = _oblique_geometry()
    a = nm.mrsi_affine(g)
    for col, row in ((16, 16), (12, 20), (0, 31), (25, 3)):
        np.testing.assert_allclose((a @ [col, row, 0, 1])[:3], g.cell_center(col, row), atol=1e-9)
    a2 = nm.mrsi_affine(g, col0=12, row0=11)
    np.testing.assert_allclose((a2 @ [4, 5, 0, 1])[:3], g.cell_center(16, 16), atol=1e-9)
    # third axis spans the slab
    assert np.linalg.norm(a[:3, 2]) == pytest.approx(10.0)


def test_mrsi_round_trip_and_layout(tmp_path):
    g, vol = _oblique_geometry(), _volume()
    p = nm.write_mrsi(tmp_path / "grid", vol, g, dwell_s=DWELL, spectrometer_frequency_mhz=CF,
                      echo_time_s=0.03, repetition_time_s=2.0)
    img = nib.load(str(p))
    assert img.shape == (32, 32, 1, 256)
    raw = np.asarray(img.dataobj)
    # NIfTI voxel (i=col, j=row) holds volume[row, col], unchanged on disk
    np.testing.assert_allclose(raw[20, 7, 0], vol[7, 20])
    back, aff, info = nm.read_mrsi(p)
    np.testing.assert_allclose(back, vol, atol=1e-12)
    np.testing.assert_allclose(aff, nm.mrsi_affine(g), atol=1e-4)     # sform stored as float32
    assert info["geometry"]["zerofill"] == 32 and info["geometry"]["first_cell_col_row"] == [0, 0]
    from nifti_mrs.nifti_mrs import NIFTI_MRS
    from nifti_mrs.validator import validate_nifti_mrs
    validate_nifti_mrs(NIFTI_MRS(str(p)))


def test_mrsi_crop_to_grid(tmp_path):
    from mrsi_pipeline.grid.reconcile import GridSpec
    g, vol = _oblique_geometry(), _volume()
    grid = GridSpec(col_min=12, col_max=20, row_min=11, row_max=21)
    p = nm.write_mrsi(tmp_path / "crop", vol, g, dwell_s=DWELL, spectrometer_frequency_mhz=CF, grid=grid)
    back, aff, info = nm.read_mrsi(p)
    assert back.shape == (11, 9, 256)
    np.testing.assert_allclose(back[0, 0], vol[11, 12], atol=1e-12)
    np.testing.assert_allclose((aff @ [0, 0, 0, 1])[:3], g.cell_center(12, 11), atol=1e-4)
    assert info["geometry"]["first_cell_col_row"] == [12, 11]


def test_manufacturer_recorded(tmp_path):
    """Osprey picks its coregistration route from Manufacturer; absent, it refuses ("NIFTI")."""
    g, vol = _oblique_geometry(), _volume()
    p = nm.write_mrsi(tmp_path / "grid", vol, g, dwell_s=DWELL, spectrometer_frequency_mhz=CF, manufacturer="GE")
    assert nm.read_mrsi(p)[2]["hdr_ext"]["Manufacturer"] == "GE"
    q = nm.write_svs(tmp_path / "v", np.ones(64, complex), dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    assert "Manufacturer" not in nm.read_svs(q)[1]["hdr_ext"]
    from nifti_mrs.nifti_mrs import NIFTI_MRS
    from nifti_mrs.validator import validate_nifti_mrs
    validate_nifti_mrs(NIFTI_MRS(str(p)))
