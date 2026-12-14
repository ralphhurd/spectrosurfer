"""A hand-drawn tumor ROI that overrides the FastSurfer labels (RH, 2026-12-14).

FastSurfer was trained on healthy brains. Inside a tumor its labels are guesses, so
the study can carry a manually drawn ROI with three sub-labels -- enhancing,
necrotic, edema -- that **replaces** whatever FastSurfer said in those voxels.

* **One place.** :func:`apply_tumor_roi` resamples the ROI into the label volume's
  grid (nearest neighbor, by world coordinates) and overwrites those voxels with
  :data:`TUMOR_LABELS`. Each sample point still carries exactly one label, so
  gm + wm + csf + tumor still partition every sub-voxel. Every analysis and figure
  site loads labels through :func:`effective_labels`, so they stay in step.
* **The FastSurfer volume is never modified.** The ROI is a separate file,
  ``<out>/<scan>_seg/tumor_roi.nii.gz`` (``scan`` = the base, series-less id, like
  ``reference.json``), a uint8 mask **in the drawing series' own voxel grid**, so
  what was drawn is never interpolated. Mask values follow BraTS 2023:
  1 = necrotic, 2 = edema, 3 = enhancing.
* **Sidecar** ``tumor_roi.json``: the series the mask was drawn on (folder,
  description, UIDs), the mask values, timestamps, the tool version, and the water
  content assumed for each tumor class (editable; see :data:`DEFAULT_TUMOR_WATER`).
* No file = exactly the previous behavior.

The label ids sit above the FreeSurfer LUT, the same trick as
``project.SULCAL_CSF_LABEL`` (99999).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..imaging.dicom import Volume

ROI_FILE = "tumor_roi.nii.gz"
ROI_SIDECAR = "tumor_roi.json"

#: Tumor class token -> label id written into the label volume.
TUMOR_LABELS: dict[str, int] = {
    "tumor_enh": 90001,
    "tumor_nec": 90002,
    "tumor_edema": 90003,
}
#: Mask value (BraTS 2023 numbering) -> tumor class token.
MASK_VALUES: dict[int, str] = {1: "tumor_nec", 2: "tumor_edema", 3: "tumor_enh"}
TOKEN_MASK_VALUE: dict[str, int] = {v: k for k, v in MASK_VALUES.items()}
#: Display names, in the order the editor lists them.
CLASS_NAMES: dict[str, str] = {
    "tumor_enh": "Enhancing",
    "tumor_nec": "Necrotic",
    "tumor_edema": "Edema",
}
#: RGB in 0-1, used by panel E and the editor (not FreeSurfer colors: none exist).
TUMOR_COLORS: dict[int, tuple[float, float, float]] = {
    TUMOR_LABELS["tumor_enh"]: (0.95, 0.10, 0.10),
    TUMOR_LABELS["tumor_nec"]: (1.00, 0.55, 0.00),
    TUMOR_LABELS["tumor_edema"]: (0.25, 0.85, 0.25),
}
#: All tumor tokens a projection can write, including the union ``tumor``.
TUMOR_TOKENS = ("tumor", *TUMOR_LABELS)

#: Visible-water content (fraction of pure water) assumed for each tumor class in
#: the single-voxel water scaling. ⚠️ ASSUMPTIONS, not measurements: tumor and
#: edema hold more water than white matter (0.65), necrosis more still, but the
#: values vary between tumors. Set per study in the editor; they are recorded in
#: the sidecar and reported with the results.
DEFAULT_TUMOR_WATER: dict[str, float] = {
    "tumor_enh": 0.80,
    "tumor_nec": 0.90,
    "tumor_edema": 0.80,
}

#: Common BraTS label values -> class: 2017-2022 used 4 for enhancing, 2023 uses 3.
BRATS_MAPPING: dict[int, str] = {1: "tumor_nec", 2: "tumor_edema", 3: "tumor_enh",
                                 4: "tumor_enh"}


def is_tumor_token(token: str) -> bool:
    return token in TUMOR_TOKENS


def tumor_label_sets() -> dict[str, frozenset[int]]:
    """Projection tokens for the tumor classes plus their union ``tumor``."""
    sets = {tok: frozenset({lab}) for tok, lab in TUMOR_LABELS.items()}
    sets["tumor"] = frozenset(TUMOR_LABELS.values())
    return sets


def _base_ids(scan_id: str) -> list[str]:
    out = [scan_id]
    base = re.sub(r"_\d+$", "", scan_id)
    if base != scan_id:
        out.append(base)
    return out


def roi_dir(out_root: str | Path, scan_id: str) -> Path:
    return Path(out_root) / f"{scan_id}_seg"


@dataclass
class TumorROI:
    """A loaded ROI: the mask in its drawing grid plus the sidecar."""

    mask: Volume
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def water(self) -> dict[str, float]:
        w = dict(DEFAULT_TUMOR_WATER)
        for k, v in (self.meta.get("water_density") or {}).items():
            if k in w:
                try:
                    w[k] = float(v)
                except (TypeError, ValueError):
                    pass
        return w

    def volumes_ml(self) -> dict[str, float]:
        return mask_volumes_ml(self.mask)


def mask_volumes_ml(mask: Volume) -> dict[str, float]:
    """mL per tumor class (keyed by token)."""
    vox_ml = abs(float(np.linalg.det(np.asarray(mask.affine)[:3, :3]))) / 1000.0
    data = np.asarray(mask.data)
    return {MASK_VALUES[v]: float((data == v).sum()) * vox_ml for v in MASK_VALUES}


def find_roi(out_root: str | Path | None, scan_id: str | None) -> Path | None:
    """``tumor_roi.nii.gz`` for this study (the id as given, then the base id)."""
    if not out_root or not scan_id:
        return None
    for sid in _base_ids(scan_id):
        p = roi_dir(out_root, sid) / ROI_FILE
        if p.is_file():
            return p
    return None


def read_roi(out_root: str | Path | None, scan_id: str | None) -> TumorROI | None:
    path = find_roi(out_root, scan_id)
    if path is None:
        return None
    return read_roi_file(path)


def read_roi_file(path: str | Path) -> TumorROI:
    import nibabel as nib

    path = Path(path)
    img = nib.load(str(path))
    mask = Volume(data=np.asarray(img.dataobj).astype(np.uint8), affine=np.asarray(img.affine))
    meta: dict = {}
    side = path.parent / ROI_SIDECAR
    if side.is_file():
        try:
            meta = json.loads(side.read_text())
        except (OSError, ValueError):
            meta = {}
    return TumorROI(mask=mask, meta=meta, path=path)


def write_roi(out_root: str | Path, scan_id: str, mask: Volume, *, reference=None,
              water: dict[str, float] | None = None, source: str = "drawn") -> Path:
    """Write the mask + sidecar under ``<out>/<scan>_seg/``; an empty mask removes both.

    ``reference`` is the :class:`~mrsi_pipeline.imaging.reference.ReferenceChoice`
    (or None for the T1) the mask was drawn on.
    """
    import nibabel as nib

    from .. import __version__

    d = roi_dir(out_root, scan_id)
    path, side = d / ROI_FILE, d / ROI_SIDECAR
    data = np.asarray(mask.data).astype(np.uint8)
    if not data.any():
        remove_roi(out_root, scan_id)
        return path
    d.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(data, np.asarray(mask.affine, float))
    img.set_qform(np.asarray(mask.affine, float), code=1)
    img.set_sform(np.asarray(mask.affine, float), code=1)
    nib.save(img, str(path))
    prev = {}
    if side.is_file():
        try:
            prev = json.loads(side.read_text())
        except (OSError, ValueError):
            prev = {}
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    ref = None
    if reference is not None:
        ref = {k: getattr(reference, k, "") for k in
               ("folder", "description", "series_uid", "frame_uid")}
    meta = {
        "drawn_on": ref or {"folder": "", "description": "T1 (default)"},
        "mask_values": {str(k): v for k, v in MASK_VALUES.items()},
        "label_ids": dict(TUMOR_LABELS),
        "water_density": {**DEFAULT_TUMOR_WATER, **(water or {})},
        "water_density_note": "assumed visible-water fraction per tumor class "
                              "(single-voxel water scaling); not measured",
        "volumes_ml": {k: round(v, 3) for k, v in mask_volumes_ml(
            Volume(data=data, affine=mask.affine)).items()},
        "source": source,
        "created": prev.get("created", now),
        "modified": now,
        "tool_version": __version__,
    }
    side.write_text(json.dumps(meta, indent=1) + "\n")
    return path


def remove_roi(out_root: str | Path, scan_id: str) -> None:
    d = roi_dir(out_root, scan_id)
    for name in (ROI_FILE, ROI_SIDECAR):
        p = d / name
        if p.is_file():
            p.unlink()


def apply_tumor_roi(labels: Volume, roi: Volume) -> tuple[Volume, int]:
    """Overwrite the label voxels the ROI covers with the tumor ids; return (volume, n).

    The ROI is resampled into the label grid by nearest neighbor in world
    coordinates, only within the bounding box of its painted voxels (a 256^3
    label volume is not swept whole). The input is not modified.
    """
    rdata = np.asarray(roi.data)
    painted = np.argwhere(rdata > 0)
    lab = np.asarray(labels.data)
    if painted.size == 0:
        return labels, 0
    # Bounding box of the painted voxels' corners, in label voxel space.
    lo, hi = painted.min(0) - 0.5, painted.max(0) + 0.5
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])])
    world = corners @ np.asarray(roi.affine)[:3, :3].T + np.asarray(roi.affine)[:3, 3]
    lvox = labels.world_to_voxel(world)
    shape = np.array(lab.shape)
    a = np.clip(np.floor(lvox.min(0)).astype(int) - 1, 0, shape - 1)
    b = np.clip(np.ceil(lvox.max(0)).astype(int) + 1, 0, shape - 1)
    if np.any(b < a):
        return labels, 0
    ii, jj, kk = np.meshgrid(*(np.arange(a[d], b[d] + 1) for d in range(3)), indexing="ij")
    idx = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1)
    pts = idx @ np.asarray(labels.affine)[:3, :3].T + np.asarray(labels.affine)[:3, 3]
    rv = np.rint(roi.world_to_voxel(pts)).astype(int)
    inside = np.all((rv >= 0) & (rv < np.array(rdata.shape)), axis=1)
    vals = np.zeros(len(idx), dtype=np.int32)
    vals[inside] = rdata[rv[inside, 0], rv[inside, 1], rv[inside, 2]]
    hit = vals > 0
    out = lab.astype(np.int32, copy=True)
    ids = np.zeros(len(vals), dtype=np.int32)
    for v, tok in MASK_VALUES.items():
        ids[vals == v] = TUMOR_LABELS[tok]
    hit &= ids > 0
    t = idx[hit]
    out[t[:, 0], t[:, 1], t[:, 2]] = ids[hit]
    return Volume(data=out, affine=labels.affine), int(hit.sum())


def effective_labels(labels: Volume, out_root, scan_id, *, log=None) -> tuple[Volume, TumorROI | None]:
    """``labels`` with the study's tumor ROI applied, if it has one.

    ``log`` (e.g. ``print`` to stderr) is told whether a ROI was applied.
    """
    try:
        roi = read_roi(out_root, scan_id)
    except Exception as exc:  # unreadable file: say so, never silently ignore
        if log:
            log(f"# tumor ROI unreadable, NOT applied: {type(exc).__name__}: {exc}")
        return labels, None
    if roi is None:
        return labels, None
    out, n = apply_tumor_roi(labels, roi.mask)
    if log:
        vols = ", ".join(f"{CLASS_NAMES[k].lower()} {v:.1f} mL"
                         for k, v in roi.volumes_ml().items() if v > 0)
        log(f"# tumor ROI applied ({roi.path}): {n} label voxels overridden ({vols})")
    return out, roi


def import_mask(path: str | Path, target: Volume, mapping: dict[int, str]) -> Volume:
    """Read a NIfTI label mask (ITK-SNAP, 3D Slicer, BraTS) into ``target``'s grid.

    ``mapping`` sends each source value to a tumor token (values not in it are
    dropped). A mask in another grid is resampled once, nearest neighbor, by world
    coordinates; one in the same grid is copied exactly.
    """
    import nibabel as nib

    img = nib.load(str(path))
    src = np.rint(np.asarray(img.dataobj)).astype(np.int32)
    if src.ndim == 4 and src.shape[3] == 1:
        src = src[..., 0]
    if src.ndim != 3:
        raise ValueError(f"{Path(path).name}: expected a 3D mask, got shape {src.shape}")
    coded = np.zeros(src.shape, dtype=np.uint8)
    for v, tok in mapping.items():
        if tok in TOKEN_MASK_VALUE:
            coded[src == int(v)] = TOKEN_MASK_VALUE[tok]
    return resample_mask(Volume(data=coded, affine=np.asarray(img.affine)), target)


def same_grid(a: Volume, b: Volume) -> bool:
    return (np.asarray(a.data).shape[:3] == np.asarray(b.data).shape[:3]
            and np.allclose(a.affine, b.affine, atol=1e-3))


def resample_mask(mask: Volume, target: Volume) -> Volume:
    """``mask`` in ``target``'s grid: an exact copy if the grids match, else nearest
    neighbor by world coordinates (once -- the editor then works in that grid)."""
    coded = np.asarray(mask.data).astype(np.uint8)
    shape = np.asarray(target.data).shape[:3]
    if same_grid(mask, target):
        return Volume(data=coded.copy(), affine=np.asarray(target.affine))
    idx = np.indices(shape).reshape(3, -1).T
    pts = idx @ np.asarray(target.affine)[:3, :3].T + np.asarray(target.affine)[:3, 3]
    rv = np.rint(mask.world_to_voxel(pts)).astype(int)
    inside = np.all((rv >= 0) & (rv < np.array(coded.shape)), axis=1)
    out = np.zeros(len(idx), dtype=np.uint8)
    out[inside] = coded[rv[inside, 0], rv[inside, 1], rv[inside, 2]]
    return Volume(data=out.reshape(shape), affine=np.asarray(target.affine))


def mask_values_in(path: str | Path) -> list[int]:
    """The distinct nonzero values of a NIfTI mask (for the import mapping dialog)."""
    import nibabel as nib

    data = np.rint(np.asarray(nib.load(str(path)).dataobj)).astype(np.int64)
    return [int(v) for v in np.unique(data) if v != 0]
