"""Load a GE multi-echo GRE (the "FSPGR ME QSM" series) as complex echo volumes.

The CNI cortical protocol's ``efgre3dME`` series stores, for every echo and slice,
three images: magnitude, real and imaginary. They are told apart by the GE private
tag (0043,102f) -- 0 magnitude, 1 phase, 2 real, 3 imaginary -- not by anything
standard. testcsi25-40: 12 echoes (TE 2.92-36.97 ms), 256x256x116, 0.94x0.94x1.6 mm,
4,176 DICOMs in one Flywheel zip.

Each (echo, component) group is assembled with :func:`imaging.dicom._build_volume`,
so the affine and slice order are exactly those of every other series the pipeline
loads (RAS+, ``data[i, j, k]``).
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dicom import Volume, _build_volume

GE_IMAGE_TYPE = (0x0043, 0x102F)
_MAG, _PHASE, _REAL, _IMAG = 0, 1, 2, 3
#: Series descriptions that name a multi-echo GRE (checked case-insensitively).
_MEGRE_NAME = re.compile(r"(qsm|me[ _-]?gre|multi[ -]?echo|swan|\bme\b)", re.IGNORECASE)


@dataclass
class MegreSeries:
    """Echo volumes on one grid. ``cplx`` is None when no real/imag (or phase) exists."""

    mag: np.ndarray            # (i, j, k, echo) float32
    cplx: np.ndarray | None    # (i, j, k, echo) complex64
    te_ms: np.ndarray          # (echo,)
    affine: np.ndarray         # voxel -> RAS mm
    series_number: int = 0
    description: str = ""
    field_strength_t: float = 3.0

    @property
    def voxel_mm(self) -> np.ndarray:
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    def volume(self, data: np.ndarray) -> Volume:
        return Volume(data=data, affine=self.affine)


def _datasets(source: Path):
    """Every DICOM dataset in a directory or a .zip (Flywheel), pixels included."""
    import pydicom

    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            for m in zf.namelist():
                if m.endswith("/"):
                    continue
                try:
                    yield pydicom.dcmread(io.BytesIO(zf.read(m)), force=True)
                except Exception:  # noqa: BLE001 -- non-DICOM members
                    continue
    else:
        for f in sorted(Path(source).rglob("*")):
            if f.is_file() and not f.name.startswith("."):
                try:
                    yield pydicom.dcmread(str(f), force=True)
                except Exception:  # noqa: BLE001
                    continue


def load_megre(source: str | Path) -> MegreSeries:
    """Assemble a multi-echo GRE from a folder or a Flywheel ``*.dicom.zip``."""
    groups: dict[tuple[int, int], list] = {}
    tes: dict[int, float] = {}
    first = None
    for ds in _datasets(Path(source)):
        if not (hasattr(ds, "ImagePositionPatient") and hasattr(ds, "PixelData")):
            continue
        first = first or ds
        echo = int(getattr(ds, "EchoNumbers", 1) or 1)
        tag = ds.get(GE_IMAGE_TYPE)
        kind = int(tag.value) if tag is not None else _MAG
        groups.setdefault((echo, kind), []).append(ds)
        tes[echo] = float(ds.EchoTime)
    if first is None:
        raise ValueError(f"{source}: no positioned DICOM images")
    echoes = sorted(tes)
    mags, cplx, affine = [], [], None
    for e in echoes:
        if (e, _MAG) not in groups:
            raise ValueError(f"{source}: echo {e} has no magnitude images")
        vol = _build_volume(groups[(e, _MAG)])
        affine = vol.affine if affine is None else affine
        if not np.allclose(vol.affine, affine, atol=1e-3):
            raise ValueError(f"{source}: echo {e} is on a different grid")
        mags.append(vol.data)
        if (e, _REAL) in groups and (e, _IMAG) in groups:
            re_ = _build_volume(groups[(e, _REAL)]).data
            im_ = _build_volume(groups[(e, _IMAG)]).data
            cplx.append((re_ + 1j * im_).astype(np.complex64))
        elif (e, _PHASE) in groups:
            ph = _build_volume(groups[(e, _PHASE)]).data
            # GE phase images are scaled to +-pi*1000 (radians x 1000) or +-4096;
            # normalise whatever range is present onto +-pi.
            scale = np.pi / max(float(np.abs(ph).max()), 1e-9)
            cplx.append((vol.data * np.exp(1j * ph * scale)).astype(np.complex64))
    c = np.stack(cplx, axis=-1) if len(cplx) == len(echoes) else None
    if c is not None:
        c = unchop(c, np.stack(mags, axis=-1))
    return MegreSeries(
        mag=np.stack(mags, axis=-1).astype(np.float32), cplx=c,
        te_ms=np.array([tes[e] for e in echoes]), affine=affine,
        series_number=int(getattr(first, "SeriesNumber", 0) or 0),
        description=str(getattr(first, "SeriesDescription", "") or ""),
        field_strength_t=float(getattr(first, "MagneticFieldStrength", 3.0) or 3.0))


def unchop(cplx: np.ndarray, mag: np.ndarray) -> np.ndarray:
    """Undo GE's sign alternation between neighbouring voxels, axis by axis.

    ⚠️ The testcsi25-40 GRE reconstructs with every other SLICE sign-flipped:
    neighbouring slices differ by pi in phase (measured 3.11 rad on testcsi30, both
    in-plane axes ~0). Left in, every unwrapping and field fit fails. Detected from
    the first echo: an axis whose magnitude-weighted mean neighbour phase difference
    is beyond pi/2 has its odd indices negated.
    """
    first = cplx[..., 0]
    keep = mag[..., 0] > np.percentile(mag[..., 0], 60)
    out = cplx
    for ax in range(3):
        a = np.moveaxis(first, ax, 0)
        k = np.moveaxis(keep, ax, 0)
        both = k[1:] & k[:-1]
        if not both.any():
            continue
        if abs(np.angle(np.sum((a[1:] * np.conj(a[:-1]))[both]))) > np.pi / 2:
            sign = np.ones(cplx.shape[ax], np.float32)
            sign[1::2] = -1
            shape = [1] * cplx.ndim
            shape[ax] = -1
            out = out * sign.reshape(shape)
            first = out[..., 0]
    return out.astype(np.complex64)


def find_megre(study_dir: str | Path) -> Path | None:
    """The multi-echo GRE source in a study: a Flywheel acquisition zip, or a staged
    ``<exam>_<series>_<n>.dicom`` folder whose description names a multi-echo GRE."""
    import pydicom

    study_dir = Path(study_dir)
    # Flywheel layout: <subject>/<exam>/<acquisition label>/<exam>_<series>_<n>.dicom.zip
    for acq in sorted(p for p in study_dir.glob("**/*") if p.is_dir()):
        if _MEGRE_NAME.search(acq.name) and "HOS" not in acq.name:
            zips = sorted(acq.glob("*.dicom.zip"))
            if zips:
                return zips[0]
    # staged / canonical layout: read one header per *.dicom folder
    for d in sorted(study_dir.glob("*.dicom")):
        f = next((x for x in sorted(d.iterdir()) if x.is_file()), None)
        if f is None:
            continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:  # noqa: BLE001
            continue
        desc = str(getattr(ds, "SeriesDescription", "") or "")
        if _MEGRE_NAME.search(desc) and "HOS" not in desc and int(getattr(ds, "EchoNumbers", 1) or 1) > 1:
            return d
    return None


def save_nifti(path: Path, data: np.ndarray, affine: np.ndarray) -> Path:
    """Write a map with its RAS affine (nibabel), creating the folder."""
    import nibabel as nib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data, np.float32), affine), str(path))
    return path


def load_nifti_volume(path: Path) -> Volume:
    import nibabel as nib

    img = nib.load(str(path))
    return Volume(data=np.asarray(img.dataobj, np.float32), affine=np.asarray(img.affine))
