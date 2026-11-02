"""NIfTI-MRS for single-voxel spectra: write (and read back) LCModel-convention FIDs.

Why: Osprey-MRSI (and FSL-MRS) read NIfTI-MRS, and spec2nii cannot convert our GE
sLASER data (its GE data path lacks the probe-sl3 mapper; ``recon/pfile_data.py``),
so the files must come from SpectroSurfer itself
(docs/osprey-mrsi-benchmark-plan.md §3.1).

Convention: ``fid`` is what ``mrs_core.lcmodel.raw.write_raw`` takes, i.e. the
LCModel ``.RAW`` convention. On disk NIfTI-MRS holds its complex conjugate, exactly
what spec2nii's own LCModel ``.RAW`` converter (``spec2nii raw``) writes, so a file
from here and spec2nii's conversion of the same ``.RAW`` are interchangeable (tested).

This module is the single-voxel part: regional sums and simulated draws. One voxel,
``[1, 1, 1, n]``, or ``[1, 1, 1, n, n_dyn]`` with ``DIM_DYN`` for repeated draws or
transients. The MRSI grid writer (with the P-file affine) comes next.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

#: spec2nii's default single-voxel affine (10 m voxel, i.e. "no position").
NO_POSITION = np.diag([10000.0, 10000.0, 10000.0, 1.0])


def _hdr_ext(spectrometer_frequency_mhz: float, nucleus: str, echo_time_s, repetition_time_s,
             original_file, user: dict | None):
    from nifti_mrs.hdr_ext import Hdr_Ext

    from .. import __version__
    meta = Hdr_Ext(spectrometer_frequency_mhz, nucleus)
    if echo_time_s is not None:
        meta.set_standard_def("EchoTime", float(echo_time_s))
    if repetition_time_s is not None:
        meta.set_standard_def("RepetitionTime", float(repetition_time_s))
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
              user: dict | None = None, nifti_version: int = 2):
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
                    original_file, user)
    if fid.ndim == 2:
        meta.set_dim_info(0, dim_tag)
    # gen_nifti_mrs_hdr_ext(no_conj=False) stores the conjugate of ``data``: the LCModel
    # -> NIfTI-MRS flip spec2nii's raw converter applies.
    return gen_nifti_mrs_hdr_ext(data.astype(np.complex128), float(dwell_s), meta,
                                 affine=NO_POSITION if affine is None else np.asarray(affine, float),
                                 nifti_version=nifti_version, no_conj=False)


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
    fid = np.conj(raw[0, 0, 0])                          # NIfTI-MRS -> LCModel convention
    if fid.ndim == 2:
        fid = fid.T                                      # (n_dyn, n)
    return fid.astype(np.complex128), dict(
        dwell_s=float(img.header["pixdim"][4]),
        spectrometer_frequency_mhz=float(np.atleast_1d(hdr["SpectrometerFrequency"])[0]),
        nucleus=np.atleast_1d(hdr["ResonantNucleus"])[0], echo_time_s=hdr.get("EchoTime"),
        dim_tags=[hdr.get(f"dim_{i}") for i in (5, 6, 7)], hdr_ext=hdr)
