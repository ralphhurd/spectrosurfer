"""MRSI grids from NIfTI-MRS: geometry and an already-reconstructed volume (2026-11-02).

The import counterpart of ``io/nifti_mrs.write_mrsi``.
``imaging.pfile.read_mrsi_geometry`` and ``recon.recon.reconstruct`` hand a
``.nii`` / ``.nii.gz`` path here, so ``mrsi-recon --pfile grid.nii.gz`` (and
``mrsi-segment --pfile``) run the existing chain: per-voxel fits, region files,
regional fits and manifest.

**Two kinds of file:**

* **Our own export** (carries the ``SpectroSurfer_geometry`` record). The
  ``MRSIGeometry`` is rebuilt exactly: PRESS box, zero-fill, acquired matrix and
  cell numbering. A PRESS-box crop is placed back at its cells in a zero-filled
  volume, so sub-voxel labels are unchanged. No further processing is applied;
  the export was already recon'd with its own ECC, recorded in
  ``SpectroSurfer_recon``.
* **A foreign grid:**
  * The geometry comes from the affine: voxel edges and sizes, and a centre cell
    ``(n // 2, n // 2)`` on a square grid of side ``max(nx, ny)``.
  * The acquired matrix is not in NIfTI-MRS, so it is taken as the grid itself
    (interpolation factor 1, said in a note).
  * With no PRESS box, the analysed region is the largest centred odd block.
  * Our post-zero-fill ECC is applied when the caller passes one, as for our own
    recon ("our own processing", RH 2026-11-01).

**Limits:** 2D only (one slice). Coil-combined only: a ``DIM_COIL`` grid is refused.
``DIM_DYN`` repeats are averaged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ..imaging.pfile import MRSIGeometry


def is_nifti(path) -> bool:
    return str(path).endswith((".nii", ".nii.gz"))


def _load(path):
    from ..io.nifti_mrs import NiftiMRS
    n = NiftiMRS(path)
    if n.is_single_voxel:
        raise ValueError(f"{Path(path).name}: a single voxel; fit it with mrsi-svs")
    nx, ny, nz = n.spatial_shape
    if nz != 1:
        raise ValueError(f"{Path(path).name}: {nz} slices; only 2D (single-slice) grids are imported")
    return n


def _record(n) -> dict | None:
    g = n.hdr.get("SpectroSurfer_geometry")
    return {k: v for k, v in g.items() if k != "Description"} if isinstance(g, dict) else None


def _te_tr_ms(n):
    te, tr = n.echo_time_s, n.repetition_time_s
    return (float(te) * 1000 if te is not None else float("nan"),
            float(tr) * 1000 if tr is not None else float("nan"))


def geometry_from_nifti(path, zerofill: int | None = None) -> MRSIGeometry:
    """The ``MRSIGeometry`` of a NIfTI-MRS MRSI grid (see the module docstring)."""
    n = _load(path)
    te, tr = _te_tr_ms(n)
    psd = n.sequence or "nifti_mrs"
    rec = _record(n)
    if rec is not None:
        zf = int(rec["zerofill"])
        if zerofill is not None and int(zerofill) != zf:
            raise ValueError(f"{Path(path).name} was exported at zero-fill {zf}, not {zerofill}")
        arr = lambda k: np.asarray(rec[k], float)  # noqa: E731
        return MRSIGeometry(
            center=arr("center_ras"), row_dir=arr("row_dir"), col_dir=arr("col_dir"),
            normal=arr("normal"), fov=tuple(float(f) for f in rec["fov_mm"]),
            slice_thickness=float(rec["slice_thickness_mm"]),
            matrix=tuple(int(m) for m in rec["acquired_matrix"]), zerofill=zf,
            press_center=arr("press_center_ras"), press_size=arr("press_size_mm"),
            psd=psd, revision=0.0, te_ms=te, tr_ms=tr,
            series_desc=str(rec.get("series_desc", "")))
    nx, ny, _ = n.spatial_shape
    zf = max(nx, ny)
    if zerofill is not None and int(zerofill) != zf:
        raise ValueError(f"{Path(path).name} is a {nx}x{ny} grid; zero-fill {zerofill} does not apply")
    a = n.affine
    vx, vy, vz = (float(np.linalg.norm(a[:3, k])) for k in range(3))
    row, col, normal = (a[:3, k] / np.linalg.norm(a[:3, k]) for k in range(3))
    ci = zf // 2
    center = (a @ [ci, ci, 0, 1])[:3]
    # PRESS box unknown: the whole grid, so analyzed_shape() keeps the largest odd block.
    press = np.array([nx * vx, ny * vy, vz])
    press_center = (a @ [(nx - 1) / 2, (ny - 1) / 2, 0, 1])[:3]
    return MRSIGeometry(
        center=center, row_dir=row, col_dir=col, normal=normal, fov=(vx * zf, vy * zf),
        slice_thickness=vz, matrix=(nx, ny), zerofill=zf, press_center=press_center,
        press_size=press, psd=psd, revision=0.0, te_ms=te, tr_ms=tr,
        series_desc=str(n._get("SeriesDescription", "ProtocolName", default="") or ""))


def layout_from_nifti(path):
    """A ``PfileLayout`` stand-in for a NIfTI-MRS grid (one combined channel)."""
    from .pfile_data import PfileLayout
    n = _load(path)
    geom = geometry_from_nifti(path)
    return PfileLayout(offset=0, n_coils=1, frames_per_coil=1, points=int(n.data.shape[3]),
                       matrix=tuple(int(m) for m in geom.matrix), spectral_width=n.spectral_width,
                       hzppm=n.spectrometer_frequency_mhz)


def reconstruct_nifti_grid(path, *, zerofill: int | None = None, ecc_zf=None, **_ignored):
    """A ``ReconResult`` for a NIfTI-MRS grid. ``ecc_zf`` (our post-zero-fill ECC) is
    applied to foreign grids only; our own exports already carry theirs."""
    from .ecc import apply_ecc
    from .pfile_data import PfileLayout
    from .recon import ReconResult

    path = Path(path)
    n = _load(path)
    tags = n.dim_tags
    if "DIM_COIL" in tags:
        raise ValueError(f"{path.name}: has a coil dimension; MRSI grids must be coil-combined "
                         f"(the combination needs k-space, which a NIfTI grid does not hold)")
    bad = n.unsupported_dims()
    if bad:
        raise ValueError(f"{path.name}: dimension(s) {bad} are not handled by the import")
    geom = geometry_from_nifti(path, zerofill)
    data = n.data[:, :, 0]                                  # (nx, ny, n, *higher) = (col, row, ...)
    if "DIM_DYN" in tags:
        data = data.mean(axis=3 + tags.index("DIM_DYN"))   # (col, row, n, dyn) -> mean over dyn
    grid = np.ascontiguousarray(np.asarray(data).transpose(1, 0, 2))   # (row, col, n)
    zf = geom.zerofill
    rec = _record(n)
    volume = np.zeros((zf, zf, grid.shape[2]), dtype=np.complex128)
    if rec is not None:
        c0, r0 = (int(v) for v in rec["first_cell_col_row"])
    else:
        c0 = r0 = 0
    volume[r0:r0 + grid.shape[0], c0:c0 + grid.shape[1]] = grid
    sw = n.spectral_width
    pre = volume
    if ecc_zf is not None and rec is None:
        volume = apply_ecc(volume, sw, ecc_zf)
        print(f"# {path.name}: foreign grid, our post-zero-fill ECC applied "
              f"({ecc_zf.reference})", file=sys.stderr)
    elif rec is not None:
        print(f"# {path.name}: SpectroSurfer export, used as recon'd (its own ECC); "
              f"recon options do not apply", file=sys.stderr)
        ecc_zf = None
    if rec is None:
        print(f"# {path.name}: foreign {grid.shape[1]}x{grid.shape[0]} grid; acquired matrix not "
              f"in NIfTI-MRS, so taken as the grid (zero-fill factor 1); no PRESS box, so the "
              f"analysed region is the largest centred odd block", file=sys.stderr)
    layout = PfileLayout(offset=0, n_coils=1, frames_per_coil=1, points=int(grid.shape[2]),
                         matrix=tuple(int(m) for m in geom.matrix), spectral_width=sw,
                         hzppm=n.spectrometer_frequency_mhz)
    return ReconResult(volume=volume, volume_pre_ecc=pre, geometry=geom, layout=layout,
                       fermi=False, fermi_legacy=False, ecc_zf=ecc_zf,
                       hzppm=n.spectrometer_frequency_mhz, spatial="nifti_mrs")
