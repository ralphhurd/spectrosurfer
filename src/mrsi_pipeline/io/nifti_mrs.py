"""NIfTI-MRS for single-voxel spectra: write (and read back) LCModel-convention FIDs.

Why: Osprey-MRSI (and FSL-MRS) read NIfTI-MRS, and spec2nii cannot convert our GE
sLASER data (its GE data path lacks the probe-sl3 mapper; ``recon/pfile_data.py``),
so the files must come from SpectroSurfer itself
(docs/osprey-mrsi-benchmark-plan.md §3.1).

Convention: ``fid`` is what ``mrs_core.lcmodel.raw.write_raw`` takes (our LCModel
convention), and **NIfTI-MRS holds it as is**: no conjugation, either way.

Measured 2026-11-02:
- spec2nii's conversion of a real Siemens SVS DICOM stores exactly the FID our Siemens
  reader produces (``svs/siemens.py``): correlation 1.0000 as stored, 0.35 conjugated,
  NAA at +328 Hz in both.
- In the Siemens MRSI files Osprey-MRSI ships (spec2nii from RDA), NAA sits on the
  same positive side (+325 Hz).
- Osprey's loader (``io_loadspec_niimrs``) then places NAA at 2.0 ppm.

⚠️ spec2nii's *LCModel .RAW* converter (``spec2nii raw``) conjugates, the opposite of
its vendor converters for our data. Until 2026-11-02 these files copied that, and
Osprey read our NAA at 7.35 ppm (mirrored about 4.68).

Single voxel (regional sums, simulated draws): ``[1, 1, 1, n]``, or
``[1, 1, 1, n, n_dyn]`` with ``DIM_DYN`` for repeated draws or transients.

MRSI grid: the reconstructed zero-filled volume as ``[col, row, 1, n]`` with the
P-file geometry's affine (RAS mm). Voxel ``(i, j, 0)`` is recon cell ``(col, row) =
(i + col0, j + row0)``, whose centre is ``MRSIGeometry.cell_center(col, row)``; the
volume itself is stored ``volume[row, col]`` (``ReconResult.voxel``), hence the
transpose. The third axis is the slab (``slice_thickness`` along ``normal``).
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np

#: spec2nii's default single-voxel affine (10 m voxel, i.e. "no position").
NO_POSITION = np.diag([10000.0, 10000.0, 10000.0, 1.0])


def _hdr_ext(spectrometer_frequency_mhz: float, nucleus: str, echo_time_s, repetition_time_s,
             original_file, user: dict | None, sequence: str | None = None,
             manufacturer: str | None = None):
    from nifti_mrs.hdr_ext import Hdr_Ext

    from .. import __version__
    meta = Hdr_Ext(spectrometer_frequency_mhz, nucleus)
    if echo_time_s is not None:
        meta.set_standard_def("EchoTime", float(echo_time_s))
    if repetition_time_s is not None:
        meta.set_standard_def("RepetitionTime", float(repetition_time_s))
    if sequence:
        meta.set_standard_def("SequenceName", str(sequence))
    if manufacturer:
        # a standard key; Osprey picks its coregistration route from it
        meta.set_standard_def("Manufacturer", str(manufacturer))
    meta.set_standard_def("ConversionMethod", f"SpectroSurfer (mrsi_pipeline) {__version__}")
    meta.set_standard_def("ConversionTime", datetime.now().isoformat(sep="T", timespec="milliseconds"))
    if original_file:
        meta.set_standard_def("OriginalFile", [str(f) for f in np.atleast_1d(original_file)])
    for key, (value, doc) in (user or {}).items():
        meta.set_user_def(key, value, doc)
    return meta


def svs_image(fid, *, dwell_s: float, spectrometer_frequency_mhz: float, nucleus: str = "1H",
              echo_time_s: float | None = None, repetition_time_s: float | None = None,
              affine=None, dim_tag: str = "DIM_DYN", original_file=None,
              user: dict | None = None, sequence: str | None = None, manufacturer: str | None = None,
              nifti_version: int = 2):
    """A ``nifti_mrs.NIFTI_MRS`` image of one voxel.

    ``fid``: ``(n,)``, or ``(n_dyn, n)`` for repeated draws/transients (stored along
    the 5th dimension with ``dim_tag``). ``user``: extra header keys as
    ``{key: (value, description)}`` (NIfTI-MRS user-defined keys).
    """
    from nifti_mrs.create_nmrs import gen_nifti_mrs_hdr_ext

    fid = np.asarray(fid)
    if not np.iscomplexobj(fid):
        raise ValueError("fid must be complex")
    if fid.ndim == 1:
        data = fid.reshape(1, 1, 1, -1)
    elif fid.ndim == 2:
        data = fid.T.reshape(1, 1, 1, fid.shape[1], fid.shape[0])
    else:
        raise ValueError(f"fid must be (n,) or (n_dyn, n); got {fid.shape}")
    if not np.all(np.isfinite(data)):
        raise ValueError("fid contains NaN or Inf")
    meta = _hdr_ext(spectrometer_frequency_mhz, nucleus, echo_time_s, repetition_time_s,
                    original_file, user, sequence, manufacturer)
    if fid.ndim == 2:
        meta.set_dim_info(0, dim_tag)
    # no_conj=True stores ``data`` as given: NIfTI-MRS holds our FIDs unchanged.
    return gen_nifti_mrs_hdr_ext(data.astype(np.complex128), float(dwell_s), meta,
                                 affine=NO_POSITION if affine is None else np.asarray(affine, float),
                                 nifti_version=nifti_version, no_conj=True)


def write_svs(path, fid, **kw) -> Path:
    """Write one voxel to ``path`` (``.nii.gz``). Keywords as :func:`svs_image`."""
    path = Path(path)
    if not path.name.endswith((".nii", ".nii.gz")):
        path = path.with_name(path.name + ".nii.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    svs_image(fid, **kw).save(path)
    return path


def read_svs(path) -> tuple[np.ndarray, dict]:
    """``(fid, info)`` from a single-voxel NIfTI-MRS file, ``fid`` in the LCModel
    convention: ``(n,)``, or ``(n_dyn, n)`` when there is a 5th dimension. ``info``:
    dwell_s, spectrometer_frequency_mhz, nucleus, echo_time_s, dim_tags, hdr_ext."""
    import nibabel as nib

    img = nib.load(str(Path(path)))
    raw = np.asarray(img.dataobj)
    if raw.shape[:3] != (1, 1, 1):
        raise ValueError(f"{path}: not a single voxel (spatial shape {raw.shape[:3]})")
    if raw.ndim > 5:
        raise ValueError(f"{path}: more than one higher dimension is not handled yet")
    import json
    ext = next(e for e in img.header.extensions if e.get_code() == 44)
    hdr = json.loads(ext.get_content())
    fid = np.asarray(raw[0, 0, 0])                       # stored = our convention
    if fid.ndim == 2:
        fid = fid.T                                      # (n_dyn, n)
    return fid.astype(np.complex128), dict(
        dwell_s=float(img.header["pixdim"][4]),
        spectrometer_frequency_mhz=float(np.atleast_1d(hdr["SpectrometerFrequency"])[0]),
        nucleus=np.atleast_1d(hdr["ResonantNucleus"])[0], echo_time_s=hdr.get("EchoTime"),
        dim_tags=[hdr.get(f"dim_{i}") for i in (5, 6, 7)], hdr_ext=hdr)


# ---- MRSI grid ------------------------------------------------------------------

def mrsi_affine(geometry, col0: int = 0, row0: int = 0) -> np.ndarray:
    """4x4 voxel -> RAS (mm) for a ``[col, row, 1]`` grid whose first voxel is recon
    cell ``(col0, row0)`` (array indices, as ``ReconResult.voxel``)."""
    vx, vy = geometry.voxel_size
    ci = geometry.center_index
    a = np.eye(4)
    a[:3, 0] = np.asarray(geometry.row_dir, float) * vx
    a[:3, 1] = np.asarray(geometry.col_dir, float) * vy
    a[:3, 2] = np.asarray(geometry.normal, float) * geometry.slice_thickness
    a[:3, 3] = (np.asarray(geometry.center, float) + np.asarray(geometry.row_dir, float) * vx * (col0 - ci)
                + np.asarray(geometry.col_dir, float) * vy * (row0 - ci))
    return a


def _geometry_record(geometry, col0: int, row0: int, shape) -> dict:
    vec = lambda v: [round(float(x), 6) for x in np.asarray(v, float)]  # noqa: E731
    return dict(center_ras=vec(geometry.center), row_dir=vec(geometry.row_dir),
                col_dir=vec(geometry.col_dir), normal=vec(geometry.normal),
                fov_mm=[float(f) for f in geometry.fov], slice_thickness_mm=float(geometry.slice_thickness),
                acquired_matrix=[int(m) for m in geometry.matrix], zerofill=int(geometry.zerofill),
                center_index=int(geometry.center_index),
                press_center_ras=vec(geometry.press_center), press_size_mm=vec(geometry.press_size),
                first_cell_col_row=[int(col0), int(row0)], n_cols_rows=[int(shape[0]), int(shape[1])],
                series_desc=str(getattr(geometry, "series_desc", "")),
                voxel_index_convention="NIfTI voxel (i, j, 0) = recon cell (col, row) = "
                                       "(i + first_cell_col, j + first_cell_row)")


def mrsi_image(volume, geometry, *, dwell_s: float, spectrometer_frequency_mhz: float,
               nucleus: str = "1H", echo_time_s: float | None = None,
               repetition_time_s: float | None = None, grid=None, original_file=None,
               user: dict | None = None, manufacturer: str | None = None, nifti_version: int = 2):
    """A ``NIFTI_MRS`` image of an MRSI volume.

    ``volume``: ``(rows, cols, n)`` as ``ReconResult.volume`` (LCModel convention).
    ``grid``: a ``GridSpec`` (``col_min..col_max``, ``row_min..row_max``, array
    indices) to keep only those cells, e.g. ``ReconResult.physical_grid()``; None
    writes the whole zero-filled volume.
    """
    from nifti_mrs.create_nmrs import gen_nifti_mrs_hdr_ext

    vol = np.asarray(volume)
    if vol.ndim != 3 or not np.iscomplexobj(vol):
        raise ValueError(f"volume must be complex (rows, cols, n); got {vol.shape} {vol.dtype}")
    col0 = row0 = 0
    if grid is not None:
        col0, row0 = grid.col_min, grid.row_min
        vol = vol[grid.row_min:grid.row_max + 1, grid.col_min:grid.col_max + 1]
    data = np.ascontiguousarray(vol.transpose(1, 0, 2))[:, :, None, :]    # [col, row, 1, n]
    if not np.all(np.isfinite(data)):
        raise ValueError("volume contains NaN or Inf")
    rec = {"SpectroSurfer_geometry": (_geometry_record(geometry, col0, row0, data.shape),
                                      "P-file MRSI geometry and the voxel <-> recon cell mapping")}
    meta = _hdr_ext(spectrometer_frequency_mhz, nucleus, echo_time_s, repetition_time_s,
                    original_file, {**rec, **(user or {})}, getattr(geometry, "psd", None), manufacturer)
    return gen_nifti_mrs_hdr_ext(data.astype(np.complex128), float(dwell_s), meta,
                                 affine=mrsi_affine(geometry, col0, row0),
                                 nifti_version=nifti_version, no_conj=True)


def write_mrsi(path, volume, geometry, **kw) -> Path:
    """Write an MRSI volume to ``path`` (``.nii.gz``). Keywords as :func:`mrsi_image`."""
    path = Path(path)
    if not path.name.endswith((".nii", ".nii.gz")):
        path = path.with_name(path.name + ".nii.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    mrsi_image(volume, geometry, **kw).save(path)
    return path


def write_recon(path, result, *, crop: bool = False, user: dict | None = None,
                original_file=None, manufacturer: str | None = None) -> Path:
    """Write a ``ReconResult``: its volume, geometry, dwell, frequency and TE/TR.
    ``crop``: only the analysed PRESS-box cells (``physical_grid``). ``manufacturer``:
    the scanner vendor (``Manufacturer``), e.g. "GE" for a P-file."""
    g = result.geometry
    te = g.te_ms / 1000.0 if np.isfinite(g.te_ms) else None
    tr = g.tr_ms / 1000.0 if np.isfinite(g.tr_ms) else None
    recon = {"spatial": result.spatial, "fermi": bool(result.fermi),
             "ecc_zf": None if result.ecc_zf is None else str(result.ecc_zf.reference),
             "ecc_per_coil": result.ecc_per_coil is not None,
             "coils_used": result.coils_used}
    return write_mrsi(path, result.volume, g, dwell_s=1.0 / result.layout.spectral_width,
                      spectrometer_frequency_mhz=result.hzppm or result.layout.hzppm,
                      echo_time_s=te, repetition_time_s=tr,
                      grid=result.physical_grid() if crop else None, original_file=original_file,
                      manufacturer=manufacturer, user={"SpectroSurfer_recon": (recon, "SpectroSurfer recon settings"),
                            **(user or {})})


def read_mrsi(path) -> tuple[np.ndarray, np.ndarray, dict]:
    """``(volume, affine, info)``: ``volume`` as ``(rows, cols, n)`` in the LCModel
    convention (the layout ``ReconResult.volume`` uses), the file's affine, and
    ``info`` as :func:`read_svs` plus ``geometry`` (the SpectroSurfer record, if any)."""
    import json

    import nibabel as nib

    img = nib.load(str(Path(path)))
    raw = np.asarray(img.dataobj)
    if raw.ndim != 4 or raw.shape[2] != 1:
        raise ValueError(f"{path}: expected [cols, rows, 1, n], got {raw.shape}")
    ext = next(e for e in img.header.extensions if e.get_code() == 44)
    hdr = json.loads(ext.get_content())
    volume = np.asarray(raw[:, :, 0, :]).transpose(1, 0, 2).astype(np.complex128)
    geom = hdr.get("SpectroSurfer_geometry")
    if isinstance(geom, dict):
        geom = {k: v for k, v in geom.items() if k != "Description"}
    return volume, np.asarray(img.affine, float), dict(
        dwell_s=float(img.header["pixdim"][4]),
        spectrometer_frequency_mhz=float(np.atleast_1d(hdr["SpectrometerFrequency"])[0]),
        nucleus=np.atleast_1d(hdr["ResonantNucleus"])[0], echo_time_s=hdr.get("EchoTime"),
        geometry=geom, hdr_ext=hdr)


# ---- general loader (import path) ------------------------------------------------

#: Higher-dimension tags the import path understands (others are refused).
SUPPORTED_DIMS = ("DIM_COIL", "DIM_DYN")


class NiftiMRS:
    """Any NIfTI-MRS file, data in the LCModel convention.

    ``data``: ``(x, y, z, n, *higher)`` complex; ``dim_tags``: the tags of the
    higher dimensions present, in order; plus the header fields an import needs.
    """

    def __init__(self, path):
        import json

        import nibabel as nib

        self.path = Path(path)
        img = nib.load(str(self.path))
        intent = img.header.get_intent()[2] if hasattr(img.header, "get_intent") else ""
        exts = [e for e in img.header.extensions if e.get_code() == 44]
        if not exts:
            raise ValueError(f"{self.path.name}: no NIfTI-MRS header extension (intent {intent!r})")
        self.hdr = json.loads(exts[0].get_content())
        raw = np.asarray(img.dataobj)
        if not np.iscomplexobj(raw) or raw.ndim < 4:
            raise ValueError(f"{self.path.name}: not complex time-domain NIfTI-MRS ({raw.shape} {raw.dtype})")
        self.data = np.asarray(raw).astype(np.complex128)       # stored = our convention
        self.dim_tags = [self.hdr.get(f"dim_{i}", default) for i, default in
                         zip((5, 6, 7), ("DIM_COIL", "DIM_DYN", "DIM_INDIRECT_0"))][: raw.ndim - 4]
        self.affine = np.asarray(img.affine, float)
        self.dwell_s = float(img.header["pixdim"][4])
        self.spectrometer_frequency_mhz = float(np.atleast_1d(self.hdr["SpectrometerFrequency"])[0])
        self.nucleus = str(np.atleast_1d(self.hdr["ResonantNucleus"])[0])

    def _get(self, *keys, default=None):
        for k in keys:
            if k in self.hdr:
                return self.hdr[k]
        return default

    @property
    def spatial_shape(self) -> tuple[int, int, int]:
        return tuple(int(s) for s in self.data.shape[:3])

    @property
    def is_single_voxel(self) -> bool:
        return self.spatial_shape == (1, 1, 1)

    @property
    def spectral_width(self) -> float:
        return 1.0 / self.dwell_s

    @property
    def echo_time_s(self):
        return self._get("EchoTime")

    @property
    def repetition_time_s(self):
        return self._get("RepetitionTime")

    @property
    def sequence(self) -> str:
        """Sequence / protocol names joined, for basis matching and the record."""
        parts = [self._get(k) for k in ("SequenceName", "SequenceTrainName", "ProtocolName",
                                         "SeriesDescription", "PulseSequenceType")]
        return " ".join(str(p) for p in parts if p)

    @property
    def water_suppressed(self):
        """The header's WaterSuppressed flag, or None when it is not stated."""
        v = self._get("WaterSuppressed")
        return None if v is None else bool(v)

    def unsupported_dims(self) -> list[str]:
        return [t for t in self.dim_tags if t not in SUPPORTED_DIMS]

    def coil_frames(self) -> list[np.ndarray]:
        """Single voxel as ``[ (n_frames, n) per coil ]``: DIM_COIL splits channels,
        DIM_DYN gives frames; absent dimensions count as one."""
        if not self.is_single_voxel:
            raise ValueError(f"{self.path.name}: not a single voxel ({self.spatial_shape})")
        bad = self.unsupported_dims()
        if bad:
            raise ValueError(f"{self.path.name}: dimension(s) {bad} are not handled by the import "
                             f"(supported: {', '.join(SUPPORTED_DIMS)})")
        x = self.data[0, 0, 0]                                  # (n, *higher)
        tags = list(self.dim_tags)
        coil_ax = 1 + tags.index("DIM_COIL") if "DIM_COIL" in tags else None
        dyn_ax = 1 + tags.index("DIM_DYN") if "DIM_DYN" in tags else None
        if coil_ax is None:
            x = x[..., None] if dyn_ax is None else np.expand_dims(x, -1)
            coil_ax = x.ndim - 1
        if dyn_ax is None:
            x = np.expand_dims(x, -1)
            dyn_ax = x.ndim - 1
        x = np.moveaxis(x, (coil_ax, dyn_ax), (-2, -1))        # (n, coils, frames)
        return [np.ascontiguousarray(x[:, c, :].T) for c in range(x.shape[1])]


# ---- sidecar and basis choice (2026-11-02) ----------------------------------------
#
# A foreign NIfTI-MRS file may carry ``<stem>.geometry.json`` beside it
# (``mrsi-nifti-geometry``): the acquired matrix and PRESS box of a grid
# (recon/nifti_grid.py) and, for grids and single voxels alike, ``basis``: the LCModel
# basis made for its sequence and TE (a path, relative to the sidecar).


SIDECAR_SUFFIX = ".geometry.json"
#: The default basis (slaser_30ms_37c_no_mm_pol_Oct_22.basis): sequence and TE.
DEFAULT_BASIS_TE_S = 0.030
#: sLASER as headers name it: spec2nii / Siemens "slaser", "semi-LASER", GE psds
#: slaser_cni, probe-sl and PROBE-sL3.
DEFAULT_BASIS_SEQUENCE = re.compile(r"s[-_ ]?laser|semi[-_ ]?laser|probe[-_ ]?sl", re.I)
TE_TOLERANCE_S = 0.002


def sidecar_path(path) -> Path:
    path = Path(path)
    name = path.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    return path.with_name(name + SIDECAR_SUFFIX)


def read_sidecar(path) -> dict | None:
    import json
    p = sidecar_path(path)
    return json.loads(p.read_text()) if p.is_file() else None


def write_sidecar_basis(path, basis) -> Path:
    """Set (or update) the sidecar's ``basis``; relative when it sits beside the sidecar."""
    import json
    side = sidecar_path(path)
    b = Path(basis).expanduser().resolve()
    if not b.is_file():
        raise FileNotFoundError(f"basis {b} not found")
    rec = read_sidecar(path) or {}
    rec["basis"] = b.name if b.parent == side.parent.resolve() else str(b)
    side.write_text(json.dumps(rec, indent=1))
    return side


def sidecar_basis(path) -> Path | None:
    rec = read_sidecar(path) or {}
    b = rec.get("basis")
    if not b:
        return None
    p = Path(b).expanduser()
    return p if p.is_absolute() else sidecar_path(path).parent / p


def basis_mismatch(nmrs) -> str | None:
    """Why the default basis must not be used for ``nmrs`` (None if it may)."""
    te = nmrs.echo_time_s
    seq = nmrs.sequence
    if te is None:
        return "the header gives no EchoTime"
    if abs(float(te) - DEFAULT_BASIS_TE_S) > TE_TOLERANCE_S:
        return f"TE {float(te) * 1000:g} ms, the default basis is {DEFAULT_BASIS_TE_S * 1000:g} ms"
    if not seq:
        return "the header names no sequence"
    if not DEFAULT_BASIS_SEQUENCE.search(seq):
        return f"sequence {seq!r} is not sLASER, the default basis's"
    return None


class BasisMismatch(ValueError):
    """The default basis does not fit this file and no other basis was given."""


def resolve_basis(path, explicit=None, default=None) -> tuple[Path, str]:
    """``(basis, source)`` for a NIfTI-MRS file: ``explicit`` (--basis), else the sidecar's
    ``basis``, else ``default`` when the header's sequence and TE fit it. SpectroSurfer's
    own exports (``SpectroSurfer_geometry``) were fitted with our basis and are not
    checked. Raises :class:`BasisMismatch` otherwise."""
    if explicit:
        return Path(explicit).expanduser(), "--basis"
    side = sidecar_basis(path)
    if side is not None:
        if not side.is_file():
            raise FileNotFoundError(f"{sidecar_path(path).name}: basis {side} not found")
        return side, f"sidecar {sidecar_path(path).name}"
    n = NiftiMRS(path)
    if isinstance(n.hdr.get("SpectroSurfer_geometry"), dict):
        return Path(default), "default (SpectroSurfer export)"
    why = basis_mismatch(n)
    if why:
        raise BasisMismatch(
            f"{Path(path).name}: {why}. Set a basis for this file "
            f"(mrsi-nifti-geometry {Path(path).name} --basis FILE) or pass --basis.")
    return Path(default), "default"
