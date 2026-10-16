"""The synthetic DICOM writer round-trips through SpectroSurfer's own reader."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pydicom")

from mrsi_pipeline.imaging.dicom import load_dicom_series  # noqa: E402
from mrsi_pipeline.synthetic.dicom import write_series  # noqa: E402


def _oblique_affine():
    a, b = np.radians(12.0), np.radians(-7.0)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    aff = np.eye(4)
    aff[:3, :3] = rz @ rx @ np.diag([1.0, 1.1, 1.2])
    aff[:3, 3] = [-90.0, 20.5, -40.25]
    return aff


def test_round_trip_affine_and_intensities(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.uniform(0, 1000, size=(12, 10, 6))
    aff = _oblique_affine()
    write_series(data, aff, tmp_path / "t1")
    vol = load_dicom_series(tmp_path / "t1")
    assert vol.data.shape == data.shape
    np.testing.assert_allclose(vol.affine, aff, atol=1e-4)
    np.testing.assert_allclose(vol.data, data, atol=1000 / 65535 * 0.6)


def test_no_subject_tags_and_reproducible(tmp_path):
    import pydicom

    data = np.ones((4, 4, 3))
    write_series(data, np.eye(4), tmp_path / "a")
    write_series(data, np.eye(4), tmp_path / "b")
    ds = pydicom.dcmread(tmp_path / "a" / "slice_0001.dcm")
    assert str(ds.PatientName).startswith("SYNTH") and ds.PatientID == "SYNTH"
    assert ds.SeriesDescription == "T1w 1mm"          # matches discovery's T1 rule
    a = sorted(p.read_bytes() for p in (tmp_path / "a").iterdir())
    b = sorted(p.read_bytes() for p in (tmp_path / "b").iterdir())
    assert a == b                                      # deterministic UIDs
