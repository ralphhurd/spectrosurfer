"""Load a DICOM series into a volume with a patient-space (RAS+) affine."""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass
class Volume:
    """A 3D image indexed ``data[i, j, k]`` with an affine to RAS+ millimetres.

    ``i`` = column (fastest pixel axis), ``j`` = row, ``k`` = slice.
    ``affine`` maps ``[i, j, k, 1]`` → ``[x(R), y(A), z(S), 1]`` in mm.
    """

    data: np.ndarray
    affine: np.ndarray

    def world_to_voxel(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, float)
        homog = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], axis=-1)
        return (homog @ np.linalg.inv(self.affine).T)[..., :3]


def _iter_dicom_files(path: Path):
    for f in sorted(glob.glob(str(path / "*"))):
        if f.endswith("DS_Store"):
            continue
        yield f


def load_dicom_series(path: str | Path, dedup=None) -> Volume:
    """Read a directory of single-slice DICOMs into a :class:`Volume` (RAS+).

    Some series store multiple components at each slice position (e.g. a GE B0
    field map + magnitude). Pass ``dedup`` — a function ``ds -> score`` — to pick
    one component per position (the max score wins). Without it, duplicate
    positions raise, since they would collapse the slice direction.
    """
    import pydicom

    path = Path(path)
    slices = []
    for f in _iter_dicom_files(path):
        try:
            ds = pydicom.dcmread(f, force=True)
        except Exception:
            continue
        if hasattr(ds, "ImagePositionPatient") and hasattr(ds, "PixelData"):
            slices.append(ds)
    if len(slices) < 2:
        raise ValueError(f"{path}: need >=2 positioned DICOM slices, found {len(slices)}")

    # Collapse multiple components sharing a slice position.
    groups: dict[tuple, list] = {}
    for ds in slices:
        key = tuple(round(float(x), 2) for x in ds.ImagePositionPatient)
        groups.setdefault(key, []).append(ds)
    if any(len(v) > 1 for v in groups.values()):
        if dedup is None:
            raise ValueError(
                f"{path}: multiple components per slice position "
                "(e.g. field-map + magnitude); pass dedup= to select one "
                "(see load_field_map)"
            )
        slices = [max(v, key=dedup) for v in groups.values()]
    else:
        slices = [v[0] for v in groups.values()]

    iop = np.array(slices[0].ImageOrientationPatient, float)
    row_cos, col_cos = iop[:3], iop[3:6]
    normal = np.cross(row_cos, col_cos)
    slices.sort(key=lambda d: float(np.dot(np.array(d.ImagePositionPatient, float), normal)))

    ipp0 = np.array(slices[0].ImagePositionPatient, float)
    slice_vec = np.array(slices[1].ImagePositionPatient, float) - ipp0
    ps = [float(x) for x in slices[0].PixelSpacing]  # [row spacing (dy), col spacing (dx)]

    # pixel_array is [rows, cols] = [j, i]; stack -> [j, i, k], then transpose to [i, j, k].
    stack = []
    for s in slices:
        arr = s.pixel_array.astype(np.float32)
        slope = float(getattr(s, "RescaleSlope", 1.0))
        inter = float(getattr(s, "RescaleIntercept", 0.0))
        stack.append(arr * slope + inter)
    data = np.transpose(np.stack(stack, axis=-1), (1, 0, 2))  # [i, j, k]

    aff = np.eye(4)
    aff[:3, 0] = row_cos * ps[1]  # per column index i (x)
    aff[:3, 1] = col_cos * ps[0]  # per row index j (y)
    aff[:3, 2] = slice_vec  # per slice index k (direction + spacing)
    aff[:3, 3] = ipp0
    aff = _LPS_TO_RAS @ aff  # LPS -> RAS

    return Volume(data=data, affine=aff)


def load_field_map(path: str | Path) -> Volume:
    """Load a GE B0 field map (Hz), selecting the signed component per position.

    The field map has negative values; the co-located magnitude does not, so the
    most-negative-minimum component is the field map.
    """
    return load_dicom_series(path, dedup=lambda ds: -float(ds.pixel_array.min()))

