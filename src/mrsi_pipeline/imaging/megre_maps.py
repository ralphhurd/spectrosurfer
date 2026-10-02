"""Build and cache a study's multi-echo GRE maps: R2*, T2*, QSM, SWI.

``<out>/<study>_megre/``: r2star, t2star (ms), qsm (ppb, lateral-ventricle CSF = 0),
swi, swi_minip and the masks, as NIfTI on the GRE grid, plus ``megre_info.json``.
The FastSurfer labels and brain mask of the study (``<study>_seg``) are resampled
onto the GRE grid by their scanner-RAS affines -- same session, no registration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import __version__
from .megre import MegreSeries, find_megre, load_megre, save_nifti
from .qsm import PHASE_SIGN, qsm
from .relaxometry import noise_floor, r2star, t2star_ms
from .swi import echo_for_swi, minip, swi

LATERAL_VENTRICLES = (4, 43)
MINIP_SLAB_MM = 8.0


def resample_to(src, affine: np.ndarray, shape) -> np.ndarray:
    """Nearest-neighbour resample of a label/mask Volume onto another grid."""
    from scipy import ndimage
    ijk = np.indices(shape).reshape(3, -1)
    world = (affine @ np.vstack([ijk, np.ones(ijk.shape[1])]))[:3]
    vox = np.linalg.inv(src.affine) @ np.vstack([world, np.ones(world.shape[1])])
    return ndimage.map_coordinates(np.asarray(src.data), vox[:3], order=0, cval=0).reshape(shape)


def _segmentation(out_root: Path, study: str):
    from ..segmentation.fastsurfer import SEG_RELPATH
    from ..segmentation.project import load_label_volume
    mri = Path(out_root) / f"{study}_seg" / study / SEG_RELPATH.parent
    lab, msk = mri / SEG_RELPATH.name, mri / "mask.mgz"
    return (load_label_volume(lab) if lab.is_file() else None,
            load_label_volume(msk) if msk.is_file() else None)


def build_maps(series: MegreSeries, out_root: Path, study: str) -> dict:
    """Compute and write every map; returns the info dict."""
    out = Path(out_root) / f"{study}_megre"
    shape = series.mag.shape[:3]
    labels, mask_vol = _segmentation(out_root, study)
    floor = noise_floor(series.mag)
    brain = series.mag[..., 0] > floor
    if mask_vol is not None:
        brain &= resample_to(mask_vol, series.affine, shape) > 0
    ref = None
    if labels is not None:
        lab = resample_to(labels, series.affine, shape)
        ref = np.isin(lab, LATERAL_VENTRICLES)
    r2s = r2star(series.mag, series.te_ms, brain, floor)
    info = {"pipeline_version": __version__, "series_number": series.series_number,
            "description": series.description, "te_ms": [round(float(t), 3) for t in series.te_ms],
            "voxel_mm": [round(float(v), 4) for v in series.voxel_mm],
            "field_strength_t": series.field_strength_t, "phase_sign": PHASE_SIGN,
            "brain_mask": "FastSurfer mask.mgz & magnitude" if mask_vol is not None else "magnitude only",
            "qsm_reference": "lateral ventricles" if ref is not None and ref.any() else "none (no labels)"}
    save_nifti(out / "r2star.nii.gz", r2s, series.affine)
    save_nifti(out / "t2star.nii.gz", t2star_ms(r2s), series.affine)
    save_nifti(out / "brain_mask.nii.gz", brain.astype(np.float32), series.affine)
    if series.cplx is not None:
        chi, local, total, qmask, offset = qsm(series.cplx, series.mag, series.te_ms,
                                               series.affine, brain, series.field_strength_t,
                                               ref_mask=ref)
        e = echo_for_swi(series.te_ms)
        sw = swi(series.cplx[..., e], series.mag[..., e])
        slab = max(1, int(round(MINIP_SLAB_MM / float(series.voxel_mm[2]))))
        save_nifti(out / "qsm.nii.gz", chi, series.affine)
        save_nifti(out / "local_field_hz.nii.gz", local, series.affine)
        save_nifti(out / "qsm_mask.nii.gz", qmask.astype(np.float32), series.affine)
        save_nifti(out / "swi.nii.gz", sw, series.affine)
        save_nifti(out / "swi_minip.nii.gz", minip(sw, slab), series.affine)
        info.update(qsm_reference_offset_ppb=round(offset, 2), swi_echo_ms=float(series.te_ms[e]),
                    minip_slab_slices=slab)
    (out / "megre_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def ensure_maps(study_dir: Path, out_root: Path, study: str, force: bool = False) -> dict | None:
    """Maps for a study, computing them once. None when the study has no ME-GRE."""
    info_path = Path(out_root) / f"{study}_megre" / "megre_info.json"
    if info_path.is_file() and not force:
        return json.loads(info_path.read_text())
    src = find_megre(study_dir)
    if src is None:
        return None
    return build_maps(load_megre(src), out_root, study)
