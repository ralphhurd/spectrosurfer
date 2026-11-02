"""Single voxels from NIfTI-MRS (spec2nii conversions, other tools' exports) (RH, 2026-11-01).

Decisions (docs/osprey-mrsi-benchmark-plan.md §3.2):

* **Our own processing.** A file that still carries ``DIM_COIL`` / ``DIM_DYN`` goes
  through the same steps as a GE voxel:
  * with a water-reference file: :func:`~mrsi_pipeline.svs.recon.reconstruct`, i.e.
    coil weights and coherent ECC from the acquired water, then pure water
    subtraction;
  * without one: :func:`~mrsi_pipeline.svs.recon.combine_without_reference`, i.e.
    per-frame ECC from the residual water, then average and t=0 combine.

  An already combined, averaged file is one coil with one frame.
* **Water reference** when given: ECC, coil weights, and water-scaled mM through
  the usual path. Without it, ratios to tCr only.
* **The basis must match.** The default basis is GE sLASER TE 30 ms. An imported
  voxel uses it only when its header says sLASER at TE 30 ms; otherwise
  ``--basis`` is required. A missing TE or sequence is a mismatch: we refuse to
  guess.

Geometry comes from the NIfTI affine: centre, voxel edge directions and sizes. A
spec2nii "no position" voxel (10 m edges, as from a ``.RAW`` conversion) has no
geometry, so no composition and no water scaling.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..imaging.pfile import MRSIGeometry
from ..io.nifti_mrs import NiftiMRS
from .recon import SVSResult, combine_without_reference, reconstruct

#: The default basis (slaser_30ms_37c_no_mm_pol_Oct_22.basis): sequence and TE.
DEFAULT_BASIS_TE_S = 0.030
DEFAULT_BASIS_SEQUENCE = re.compile(r"s[-_ ]?laser|semi[-_ ]?laser", re.I)
TE_TOLERANCE_S = 0.002
#: An affine edge longer than this (mm) means "no position" (spec2nii's 10 m voxel).
NO_POSITION_MM = 1000.0
#: File-name suffixes that mark a water reference beside its metabolite file.
WATER_SUFFIXES = ("_ref", "_wref", "_w", "_water", "_h2o", "_unsup")


def basis_mismatch(nmrs: NiftiMRS) -> str | None:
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


def geometry(nmrs: NiftiMRS) -> MRSIGeometry | None:
    """The voxel box (RAS mm) from the affine, or None for a "no position" voxel."""
    a = nmrs.affine
    edges = [np.linalg.norm(a[:3, k]) for k in range(3)]
    if max(edges) >= NO_POSITION_MM or min(edges) <= 0:
        return None
    dirs = [a[:3, k] / edges[k] for k in range(3)]
    center = a[:3, 3].copy()                     # voxel (0, 0, 0) centre = the box centre
    size = np.array(edges, float)
    te = nmrs.echo_time_s
    tr = nmrs.repetition_time_s
    return MRSIGeometry(
        center=center, row_dir=dirs[0], col_dir=dirs[1], normal=dirs[2],
        fov=(float(size[0]), float(size[1])), slice_thickness=float(size[2]), matrix=(1, 1),
        zerofill=1, press_center=center, press_size=size,
        psd=nmrs.sequence or "nifti_mrs", revision=0.0,
        te_ms=float(te) * 1000 if te is not None else float("nan"),
        tr_ms=float(tr) * 1000 if tr is not None else float("nan"),
        series_desc=str(nmrs._get("SeriesDescription", "ProtocolName", default="") or ""))


def reconstruct_nifti(path, water_path=None, *, ecc: bool = True, pws: bool = True,
                      align_freq: bool = False, target_residual: float | None = None
                      ) -> tuple[SVSResult, MRSIGeometry | None, NiftiMRS]:
    """``(result, geometry, metabolite file)`` for one NIfTI-MRS single voxel."""
    m = NiftiMRS(path)
    metab = m.coil_frames()
    n_frames = metab[0].shape[0]
    if water_path is None:
        fid, n_coils = combine_without_reference(metab, m.spectral_width, ecc=ecc)
        result = SVSResult(fid=fid, water=np.zeros(0, complex), n_coils=n_coils, n_water=0,
                           n_average=n_frames, spectral_width=m.spectral_width,
                           hzppm=m.spectrometer_frequency_mhz, ecc_applied=ecc, ecc_per_coil=ecc)
        return result, geometry(m), m
    w = NiftiMRS(water_path)
    water = w.coil_frames()
    if len(water) != len(metab):
        raise ValueError(f"{Path(water_path).name}: {len(water)} coils against {len(metab)} in "
                         f"{Path(path).name}; the reference must have the same channels")
    if water[0].shape[1] != metab[0].shape[1]:
        raise ValueError("water and metabolite FIDs differ in length")
    if abs(w.dwell_s - m.dwell_s) > 1e-12:
        raise ValueError("water and metabolite files differ in dwell time")
    kw = {} if target_residual is None else {"target_residual": target_residual}
    result = reconstruct(zip(water, metab), spectral_width=m.spectral_width,
                         hzppm=m.spectrometer_frequency_mhz, n_water=water[0].shape[0],
                         n_average=n_frames, ecc=ecc, pws=pws and ecc, align_freq=align_freq, **kw)
    return result, geometry(m), m


def _stem(p: Path) -> str:
    name = p.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return p.stem


def _is_water(n: NiftiMRS) -> bool:
    if n.water_suppressed is not None:
        return not n.water_suppressed
    return _stem(n.path).lower().endswith(WATER_SUFFIXES)


def series_id(stem: str) -> str:
    """A tidy id for output names: ``svs<id>`` (letters, digits, '_')."""
    return "nii_" + re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")


def discover_nifti_svs(data_dir) -> list[tuple[str, Path, Path | None]]:
    """``(id, metabolite file, water file or None)`` for every NIfTI-MRS single voxel
    under ``data_dir``. A water reference is paired by the header's WaterSuppressed
    flag or its name (``<stem><suffix>``, :data:`WATER_SUFFIXES`); MRSI grids and
    non-MRS NIfTI files are skipped."""
    found: list[NiftiMRS] = []
    for p in sorted(Path(data_dir).rglob("*.nii*")):
        if not p.name.endswith((".nii", ".nii.gz")):
            continue
        try:
            n = NiftiMRS(p)
        except Exception:
            continue                                     # anatomy, masks, not NIfTI-MRS
        if n.is_single_voxel:
            found.append(n)
    waters = [n for n in found if _is_water(n)]
    metabs = [n for n in found if not _is_water(n)]
    out = []
    for m in metabs:
        stem = _stem(m.path)
        match = [w for w in waters if w.path.parent == m.path.parent
                 and _stem(w.path).lower() in {stem.lower() + s for s in WATER_SUFFIXES}]
        if not match:
            # One metabolite and one reference in a folder belong together.
            here_w = [w for w in waters if w.path.parent == m.path.parent]
            here_m = [x for x in metabs if x.path.parent == m.path.parent]
            if len(here_w) == 1 and len(here_m) == 1:
                match = here_w
        out.append((series_id(stem), m.path, match[0].path if match else None))
    return out
