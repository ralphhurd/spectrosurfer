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


def test_matches_spec2nii_raw_conversion(tmp_path):
    """Same on-disk data as spec2nii's own LCModel .RAW converter."""
    other = pytest.importorskip("spec2nii.other_formats")
    fid = _fid()
    raw = write_raw(tmp_path / "x.RAW", fid, "x")
    args = types.SimpleNamespace(file=str(raw), bandwidth=1 / DWELL, imagingfreq=CF, nucleus="1H",
                                 affine=None, fileout="x_spec2nii")
    imgs, names = other.lcm_raw(args)
    imgs[0].save(tmp_path / "x_spec2nii.nii.gz")
    ours = nm.write_svs(tmp_path / "x_ours", fid, dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    a = np.asarray(nib.load(str(tmp_path / "x_spec2nii.nii.gz")).dataobj)
    b = np.asarray(nib.load(str(ours)).dataobj)
    assert a.shape == b.shape
    # spec2nii reads the E13.5 text back, so agreement is to the .RAW's 6 significant digits
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-5 * np.abs(a).max())
    ha = json.loads(nib.load(str(tmp_path / "x_spec2nii.nii.gz")).header.extensions[0].get_content())
    assert ha["SpectrometerFrequency"][0] == pytest.approx(CF)


def test_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        nm.write_svs(tmp_path / "r", np.ones(16), dwell_s=DWELL, spectrometer_frequency_mhz=CF)
    with pytest.raises(ValueError):
        nm.write_svs(tmp_path / "r", np.ones((2, 2, 16), complex), dwell_s=DWELL,
                     spectrometer_frequency_mhz=CF)
