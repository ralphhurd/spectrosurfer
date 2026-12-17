"""Hand-drawn ROIs that override the FastSurfer labels (RH, 2026-12-14).

FastSurfer was trained on healthy brains, and some regions of interest (a lesion,
edema, a patch of cortex) are not in its atlas at all. A study can therefore carry
up to :data:`N_SLOTS` manually drawn ROIs, each named by the user, that **replace**
whatever FastSurfer said in their voxels.

* **Regions.** Slot ``n`` named ``lesion`` becomes the projection token
  ``roi_lesion``: its own percentages file, its own regional (sum-then-fit) LCModel
  fit, its own rows in every table -- found downstream by filename like any token.
* **One place.** :func:`apply_roi` resamples the ROI into the label volume's grid
  (nearest neighbor, by world coordinates) and overwrites those voxels with
  :data:`SLOT_LABELS`. Each sample point still carries one label, so gm + wm + csf +
  the ROIs still partition every sub-voxel. Analysis and figure sites load labels
  through :func:`effective_labels`, so they stay in step.
* **The FastSurfer volume is never modified.** The ROI is a separate file,
  ``<out>/<scan>_seg/manual_roi.nii.gz`` (``scan`` = the base, series-less id, like
  ``reference.json``): a uint8 mask of slot numbers (1..3) **in the drawing series'
  own voxel grid**, so what was drawn is never interpolated.
* **Sidecar** ``manual_roi.json``: the slot names, the series the mask was drawn on
  (folder, description, UIDs), per-slot water content, volumes, timestamps and the
  tool version.
* **Water content** (single-voxel water scaling) is per slot and **unset (0) by
  default** (RH): an unset slot's voxels keep the water of the FastSurfer tissue
  underneath. Only a slot given a value is counted as its own water class.
* No file = exactly the previous behavior.

Label ids sit above the FreeSurfer LUT, the same trick as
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

ROI_FILE = "manual_roi.nii.gz"
ROI_SIDECAR = "manual_roi.json"
N_SLOTS = 3
#: Slot number (the mask value) -> label id written into the label volume.
SLOT_LABELS: dict[int, int] = {1: 90001, 2: 90002, 3: 90003}
DEFAULT_NAMES: dict[int, str] = {1: "roi1", 2: "roi2", 3: "roi3"}
#: RGB in 0-1 per slot, used by panel E and the editor.
SLOT_COLORS: dict[int, tuple[float, float, float]] = {
    1: (0.95, 0.10, 0.10),
    2: (0.15, 0.45, 1.00),
    3: (0.25, 0.85, 0.25),
}
LABEL_COLORS: dict[int, tuple[float, float, float]] = {
    SLOT_LABELS[s]: c for s, c in SLOT_COLORS.items()}
TOKEN_PREFIX = "roi_"
#: BraTS label values -> slot, with the names the import dialog can apply
#: (2017-22 used 4 for enhancing, 2023 uses 3).
BRATS_SLOTS: dict[int, int] = {1: 1, 2: 2, 3: 3, 4: 3}
BRATS_NAMES: dict[int, str] = {1: "necrotic", 2: "edema", 3: "enhancing"}

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,23}$")


def clean_name(text: str) -> str:
    """A region name as typed -> a token-safe name (lowercase, a-z 0-9 _)."""
    s = re.sub(r"[^a-z0-9_]+", "_", str(text).strip().lower()).strip("_")
    return s[:24]


def valid_name(name: str) -> bool:
    return bool(_NAME_RE.match(name or ""))


def is_roi_token(token: str) -> bool:
    return str(token).startswith(TOKEN_PREFIX)


def _base_ids(scan_id: str) -> list[str]:
    """The id as given, then without its ``_<series>`` suffix, then without a second
    one: two acquisitions of one series are ``<base>_<series>_<n>`` (``troy_..._8_1``),
    and the ROI lives under the study's ``<base>_seg``. First existing file wins."""
    out = [scan_id]
    for _ in range(2):
        base = re.sub(r"_\d+$", "", out[-1])
        if base == out[-1]:
            break
        out.append(base)
    return out


def roi_dir(out_root: str | Path, scan_id: str) -> Path:
    return Path(out_root) / f"{scan_id}_seg"


def mask_volumes_ml(mask: Volume) -> dict[int, float]:
    """mL per slot."""
    vox_ml = abs(float(np.linalg.det(np.asarray(mask.affine)[:3, :3]))) / 1000.0
    data = np.asarray(mask.data)
    return {s: float((data == s).sum()) * vox_ml for s in SLOT_LABELS}


@dataclass
class ManualROI:
    """A loaded ROI: the mask (slot numbers) in its drawing grid plus the sidecar."""

    mask: Volume
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def names(self) -> dict[int, str]:
        out = dict(DEFAULT_NAMES)
        for k, v in (self.meta.get("names") or {}).items():
            try:
                s = int(k)
            except (TypeError, ValueError):
                continue
            if s in out and valid_name(str(v)):
                out[s] = str(v)
        return out

    @property
    def water(self) -> dict[int, float]:
        """Slot -> water content; 0 (or absent) = unset."""
        out = {s: 0.0 for s in SLOT_LABELS}
        for k, v in (self.meta.get("water_density") or {}).items():
            try:
                s, val = int(k), float(v or 0.0)
            except (TypeError, ValueError):
                continue
            if s in out:
                out[s] = val
        return out

    def used_slots(self) -> list[int]:
        data = np.asarray(self.mask.data)
        return [s for s in SLOT_LABELS if (data == s).any()]

    def tokens(self) -> dict[int, str]:
        """Slot -> projection token, for the slots that hold any voxels."""
        names = self.names
        return {s: TOKEN_PREFIX + names[s] for s in self.used_slots()}

    def label_sets(self) -> dict[str, frozenset[int]]:
        return {tok: frozenset({SLOT_LABELS[s]}) for s, tok in self.tokens().items()}

    def water_by_token(self) -> dict[str, float]:
        """Token -> water content, for the slots that have a value set."""
        w = self.water
        return {tok: w[s] for s, tok in self.tokens().items() if w[s] > 0}

    def volumes_ml(self) -> dict[int, float]:
        return mask_volumes_ml(self.mask)

    def describe(self) -> str:
        names, vols = self.names, self.volumes_ml()
        return ", ".join(f"{names[s]} {vols[s]:.1f} mL" for s in SLOT_LABELS if vols[s] > 0)


def find_roi(out_root: str | Path | None, scan_id: str | None) -> Path | None:
    """``manual_roi.nii.gz`` for this study (the id as given, then the base id)."""
    if not out_root or not scan_id:
        return None
    for sid in _base_ids(scan_id):
        p = roi_dir(out_root, sid) / ROI_FILE
        if p.is_file():
            return p
    return None


def read_roi(out_root: str | Path | None, scan_id: str | None) -> ManualROI | None:
    path = find_roi(out_root, scan_id)
    return None if path is None else read_roi_file(path)


def read_roi_file(path: str | Path) -> ManualROI:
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
    return ManualROI(mask=mask, meta=meta, path=path)


def write_roi(out_root: str | Path, scan_id: str, mask: Volume, *,
              names: dict[int, str] | None = None, water: dict[int, float] | None = None,
              reference=None, source: str = "drawn") -> Path:
    """Write the mask + sidecar under ``<out>/<scan>_seg/``; an empty mask removes both.

    ``names`` must be valid and distinct for every slot that holds voxels
    (:class:`ValueError` otherwise). ``reference`` is the
    :class:`~mrsi_pipeline.imaging.reference.ReferenceChoice` drawn on (None = T1).
    """
    import nibabel as nib

    from .. import __version__

    d = roi_dir(out_root, scan_id)
    path, side = d / ROI_FILE, d / ROI_SIDECAR
    data = np.asarray(mask.data).astype(np.uint8)
    if not data.any():
        remove_roi(out_root, scan_id)
        return path
    names = {**DEFAULT_NAMES, **(names or {})}
    used = [s for s in SLOT_LABELS if (data == s).any()]
    bad = [names[s] for s in used if not valid_name(names[s])]
    if bad:
        raise ValueError(f"invalid ROI name(s) {bad}: use a-z, 0-9 and _ (start with a "
                         "letter or digit, at most 24 characters)")
    if len({names[s] for s in used}) != len(used):
        raise ValueError("two drawn ROIs have the same name")
    d.mkdir(parents=True, exist_ok=True)
    aff = np.asarray(mask.affine, float)
    img = nib.Nifti1Image(data, aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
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
    vols = mask_volumes_ml(Volume(data=data, affine=aff))
    meta = {
        "names": {str(s): names[s] for s in SLOT_LABELS},
        "tokens": {str(s): TOKEN_PREFIX + names[s] for s in used},
        "drawn_on": ref or {"folder": "", "description": "T1 (default)"},
        "label_ids": {str(s): SLOT_LABELS[s] for s in SLOT_LABELS},
        "water_density": {str(s): float((water or {}).get(s, 0.0) or 0.0) for s in SLOT_LABELS},
        "water_density_note": "visible-water fraction per ROI for the single-voxel water "
                              "scaling; 0 = unset (the FastSurfer tissue underneath is used)",
        "volumes_ml": {str(s): round(vols[s], 3) for s in SLOT_LABELS},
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


def apply_roi(labels: Volume, roi: Volume, slots=None) -> tuple[Volume, int]:
    """Overwrite the label voxels the ROI covers with the slot ids; return (volume, n).

    ``slots`` limits it to some slots (None = all). The ROI is resampled into the
    label grid by nearest neighbor in world coordinates, only within the bounding
    box of its painted voxels. The input is not modified.
    """
    rdata = np.asarray(roi.data)
    if slots is not None:
        rdata = np.where(np.isin(rdata, list(slots)), rdata, 0)
    painted = np.argwhere(rdata > 0)
    lab = np.asarray(labels.data)
    if painted.size == 0:
        return labels, 0
    lo, hi = painted.min(0) - 0.5, painted.max(0) + 0.5
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])])
    world = corners @ np.asarray(roi.affine)[:3, :3].T + np.asarray(roi.affine)[:3, 3]
    lvox = labels.world_to_voxel(world)
    shape = np.array(lab.shape)
    a = np.clip(np.floor(lvox.min(0)).astype(int) - 1, 0, shape - 1)
    b = np.clip(np.ceil(lvox.max(0)).astype(int) + 1, 0, shape - 1)
    ii, jj, kk = np.meshgrid(*(np.arange(a[d], b[d] + 1) for d in range(3)), indexing="ij")
    idx = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1)
    pts = idx @ np.asarray(labels.affine)[:3, :3].T + np.asarray(labels.affine)[:3, 3]
    rv = np.rint(roi.world_to_voxel(pts)).astype(int)
    inside = np.all((rv >= 0) & (rv < np.array(rdata.shape)), axis=1)
    vals = np.zeros(len(idx), dtype=np.int32)
    vals[inside] = rdata[rv[inside, 0], rv[inside, 1], rv[inside, 2]]
    ids = np.zeros(len(vals), dtype=np.int32)
    for s, lab_id in SLOT_LABELS.items():
        ids[vals == s] = lab_id
    hit = ids > 0
    out = lab.astype(np.int32, copy=True)
    t = idx[hit]
    out[t[:, 0], t[:, 1], t[:, 2]] = ids[hit]
    return Volume(data=out, affine=labels.affine), int(hit.sum())


def effective_labels(labels: Volume, out_root, scan_id, *, log=None
                     ) -> tuple[Volume, ManualROI | None]:
    """``labels`` with the study's manual ROI applied, if it has one."""
    try:
        roi = read_roi(out_root, scan_id)
    except Exception as exc:  # unreadable file: say so, never silently ignore
        if log:
            log(f"# manual ROI unreadable, NOT applied: {type(exc).__name__}: {exc}")
        return labels, None
    if roi is None:
        return labels, None
    out, n = apply_roi(labels, roi.mask)
    if log:
        log(f"# manual ROI applied ({roi.path}): {n} label voxels overridden "
            f"({roi.describe()})")
    return out, roi


def water_labels(labels: Volume, roi: ManualROI | None) -> Volume:
    """The labels the WATER SCALING uses: only the slots with a water content set are
    applied; unset slots keep the FastSurfer tissue (and its water) underneath."""
    if roi is None:
        return labels
    slots = [s for s, w in roi.water.items() if w > 0]
    return apply_roi(labels, roi.mask, slots)[0] if slots else labels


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


def same_grid(a: Volume, b: Volume) -> bool:
    return (np.asarray(a.data).shape[:3] == np.asarray(b.data).shape[:3]
            and np.allclose(a.affine, b.affine, atol=1e-3))


def import_mask(path: str | Path, target: Volume, mapping: dict[int, int]) -> Volume:
    """Read a NIfTI label mask (ITK-SNAP, 3D Slicer, BraTS) into ``target``'s grid.

    ``mapping`` sends each source value to a slot (values not in it are dropped).
    """
    import nibabel as nib

    img = nib.load(str(path))
    src = np.rint(np.asarray(img.dataobj)).astype(np.int32)
    if src.ndim == 4 and src.shape[3] == 1:
        src = src[..., 0]
    if src.ndim != 3:
        raise ValueError(f"{Path(path).name}: expected a 3D mask, got shape {src.shape}")
    coded = np.zeros(src.shape, dtype=np.uint8)
    for v, slot in mapping.items():
        if slot in SLOT_LABELS:
            coded[src == int(v)] = slot
    return resample_mask(Volume(data=coded, affine=np.asarray(img.affine)), target)


def mask_values_in(path: str | Path) -> list[int]:
    """The distinct nonzero values of a NIfTI mask (for the import mapping dialog)."""
    import nibabel as nib

    data = np.rint(np.asarray(nib.load(str(path)).dataobj)).astype(np.int64)
    return [int(v) for v in np.unique(data) if v != 0]
