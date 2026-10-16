"""Write a 3D volume as a synthetic, PHI-free single-frame MR DICOM series.

The inverse of :func:`mrsi_pipeline.imaging.dicom.load_dicom_series`: slices
along the volume's third axis, ImagePositionPatient / ImageOrientationPatient /
PixelSpacing from the RAS affine (converted to DICOM's LPS), 16-bit pixels with
a rescale slope so the intensities round-trip. Identity tags are fixed synthetic
values and every UID is derived deterministically from the study and series, so
a rebuild is byte-reproducible and carries nothing from any subject.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"


def write_series(data: np.ndarray, affine: np.ndarray, out_dir: str | Path, *,
                 series_description: str = "T1w 1mm", series_number: int = 2,
                 study_key: str = "synthetic", patient: str = "SYNTH^PHANTOM",
                 study_date: str = "20260101", study_time: str = "090000") -> Path:
    """Write ``data[i, j, k]`` (affine: index -> RAS mm) to ``out_dir``, one file a slice."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.asarray(data, dtype=float)
    lps = _RAS_TO_LPS @ np.asarray(affine, float)
    ax_i, ax_j, ax_k, origin = lps[:3, 0], lps[:3, 1], lps[:3, 2], lps[:3, 3]
    dx, dy = float(np.linalg.norm(ax_i)), float(np.linalg.norm(ax_j))
    iop = [*map(float, ax_i / dx), *map(float, ax_j / dy)]
    lo, hi = float(data.min()), float(data.max())
    slope = (hi - lo) / 65535.0 if hi > lo else 1.0

    uid = lambda *parts: generate_uid(entropy_srcs=[study_key, *map(str, parts)])  # noqa: E731
    study_uid, series_uid = uid("study"), uid("series", series_number)
    frame_uid = uid("frame-of-reference")
    for k in range(data.shape[2]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MR_IMAGE_STORAGE
        meta.MediaStorageSOPInstanceUID = uid("instance", series_number, k)
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID, ds.SOPInstanceUID = MR_IMAGE_STORAGE, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.PatientName, ds.PatientID = patient, "SYNTH"
        ds.PatientBirthDate, ds.PatientSex = "", "O"
        ds.StudyDate = ds.SeriesDate = ds.AcquisitionDate = study_date
        ds.StudyTime = ds.SeriesTime = ds.AcquisitionTime = study_time
        ds.StudyID, ds.SeriesNumber, ds.InstanceNumber = "1", series_number, k + 1
        ds.Modality, ds.SeriesDescription = "MR", series_description
        ds.Manufacturer = "SpectroSurfer synthetic"
        ds.ImagePositionPatient = [float(x) for x in origin + k * ax_k]
        ds.ImageOrientationPatient = iop
        ds.PixelSpacing = [dy, dx]                      # [row spacing, column spacing]
        ds.SliceThickness = float(np.linalg.norm(ax_k))
        ds.Rows, ds.Columns = data.shape[1], data.shape[0]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = f"{slope:.10g}", f"{lo:.10g}"
        pix = np.round((data[:, :, k].T - lo) / slope).clip(0, 65535).astype("<u2")
        ds.PixelData = pix.tobytes()
        pydicom.dcmwrite(out_dir / f"slice_{k + 1:04d}.dcm", ds, enforce_file_format=True)
    return out_dir
