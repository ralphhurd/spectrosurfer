"""R2*/T2*, QSM and SWI inside each SVS box, MRSI sub-voxel and MRSI region.

Maps come from :mod:`mrsi_pipeline.imaging.megre_maps` (``<study>_megre/``). They are
sampled trilinearly on the SAME lattice as the tissue composition
(:func:`segmentation.project.box_offsets`, 1 mm), so a box's R2* and its GM fraction
describe exactly the same points.

* SVS voxel: median/SD per map, plus cpb-mrs's SWI dark-spot measure.
* MRSI sub-voxel: the same, on each cell's lattice.
* MRSI region: the regional fit's own sub-voxel weights
  (``<scan>_regions/<scan>_<region>_weights.csv``) -> weighted mean of the sub-voxel
  medians and a pooled SD.

Per-voxel results are kept in ``<study>_megre_svs.csv`` and
``<scan>_megre_subvoxels.csv``, so the table columns can be re-merged later
(mrsi-refresh) without the raw data. Columns are merged idempotently, on
``structure``, the way :func:`quant.anchor.anchor_scan` merges its own.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..segmentation.project import box_offsets
from .dicom import Volume
from .swi import dark_spots

SAMPLE_MM = 1.0
#: Map file stem -> (column prefix, unit suffix) in the tables.
MAPS = {"r2star": ("r2s", ""), "t2star": ("t2s", "_ms"), "qsm": ("qsm", "_ppb")}
SVS_COLUMNS = ("r2s_median", "r2s_sd", "t2s_median_ms", "qsm_median_ppb", "qsm_sd_ppb",
               "swi_dark_fraction", "swi_dark_volume_mm3", "swi_largest_cluster_mm3",
               "swi_n_clusters")
REGION_COLUMNS = ("r2s_median", "r2s_sd", "t2s_median_ms", "qsm_median_ppb", "qsm_sd_ppb",
                  "swi_dark_fraction")


def megre_dir(out_root: Path, study: str) -> Path:
    return Path(out_root) / f"{study}_megre"


def load_maps(out_root: Path, study: str) -> dict[str, Volume] | None:
    """The study's maps (r2star, t2star, qsm, swi), or None when not computed."""
    from .megre import load_nifti_volume
    d = megre_dir(out_root, study)
    if not (d / "r2star.nii.gz").is_file():
        return None
    return {k: load_nifti_volume(d / f"{k}.nii.gz")
            for k in ("r2star", "t2star", "qsm", "swi") if (d / f"{k}.nii.gz").is_file()}


def sample_values_at(vol: Volume, center, offsets: np.ndarray) -> np.ndarray:
    """Trilinear values at ``center + offsets``; NaN outside the volume or the map."""
    from scipy.ndimage import map_coordinates
    ijk = vol.world_to_voxel(np.asarray(center, float) + offsets)
    valid = np.isfinite(vol.data).astype(np.float32)
    vals = map_coordinates(np.nan_to_num(vol.data, nan=0.0), ijk.T, order=1, cval=0.0)
    w = map_coordinates(valid, ijk.T, order=1, cval=0.0)
    out = np.where(w > 0.5, vals / np.where(w > 0, w, 1), np.nan)
    return out


def _lattice_shape(size, sample_mm=SAMPLE_MM):
    return tuple(int(round(e / sample_mm)) for e in size)


def box_metrics(maps: dict[str, Volume], center, row_dir, col_dir, normal, size) -> dict:
    """Median/SD per map and the SWI dark-spot measure for one box."""
    size = tuple(float(v) for v in size)
    offs = box_offsets(np.asarray(row_dir), np.asarray(col_dir), np.asarray(normal), size,
                       SAMPLE_MM)
    out = {}
    for key, (prefix, unit) in MAPS.items():
        if key not in maps:
            continue
        v = sample_values_at(maps[key], center, offs)
        ok = v[np.isfinite(v)]
        out[f"{prefix}_median{unit}"] = float(np.median(ok)) if ok.size else math.nan
        if key != "t2star":
            out[f"{prefix}_sd{unit}"] = float(np.std(ok)) if ok.size > 1 else math.nan
    if "swi" in maps:
        out.update(dark_spots(sample_values_at(maps["swi"], center, offs),
                              _lattice_shape(size), SAMPLE_MM))
    return out


def svs_metrics(maps, geometries: dict) -> pd.DataFrame:
    """One row per single voxel: ``structure`` = svs<series>."""
    rows = []
    for series, g in geometries.items():
        r = {"structure": f"svs{series}"}
        r.update(box_metrics(maps, g.press_center, g.row_dir, g.col_dir, g.normal,
                             g.press_size))
        rows.append(r)
    return pd.DataFrame(rows)


def subvoxel_metrics(maps, geom) -> pd.DataFrame:
    """One row per analysed MRSI sub-voxel, ``mask_value`` 1.. in grid order."""
    vx, vy = geom.voxel_size
    rows = []
    for mv, (ix, iy) in enumerate(geom.analyzed_indices(), start=1):
        r = {"mask_value": mv}
        r.update(box_metrics(maps, geom.cell_center(ix, iy), geom.row_dir, geom.col_dir,
                             geom.normal, (vx, vy, geom.slice_thickness)))
        r.pop("swi_dark_volume_mm3", None)
        r.pop("swi_largest_cluster_mm3", None)
        r.pop("swi_n_clusters", None)
        rows.append(r)
    return pd.DataFrame(rows)


def region_metrics(sub: pd.DataFrame, regions_dir: Path, scan_id: str) -> pd.DataFrame:
    """Weighted pooling of sub-voxel values with each regional fit's own weights."""
    rows = []
    s = sub.set_index("mask_value")
    for wf in sorted(Path(regions_dir).glob(f"{scan_id}_*_weights.csv")):
        region = wf.name[len(scan_id) + 1:-len("_weights.csv")]
        w = pd.read_csv(wf)
        w = w[w["included"].astype(str) == "True"] if "included" in w else w
        w = w[w["mask_value"].isin(s.index)]
        if w.empty:
            continue
        r = {"structure": region}
        for col in REGION_COLUMNS:
            if col not in s:
                continue
            vals = s.loc[w["mask_value"], col].to_numpy(float)
            wt = w["weight"].to_numpy(float)
            ok = np.isfinite(vals) & (wt > 0)
            if not ok.any():
                r[col] = math.nan
                continue
            if col.startswith(("r2s_sd", "qsm_sd")):
                med_col = col.replace("_sd", "_median")
                med = s.loc[w["mask_value"], med_col].to_numpy(float)
                ok &= np.isfinite(med)
                m = np.average(med[ok], weights=wt[ok])
                r[col] = float(np.sqrt(np.average(vals[ok] ** 2 + (med[ok] - m) ** 2,
                                                  weights=wt[ok])))
            else:
                r[col] = float(np.average(vals[ok], weights=wt[ok]))
        rows.append(r)
    return pd.DataFrame(rows)


def _merge(path: Path, values: pd.DataFrame, columns) -> None:
    """Drop ``columns`` from the table and merge ``values`` in on ``structure``."""
    if not path.is_file():
        return
    t = pd.read_csv(path)
    t = t.drop(columns=[c for c in columns if c in t])
    if values is not None and not values.empty:
        keep = ["structure"] + [c for c in columns if c in values]
        v = values[keep].copy()
        for c in keep[1:]:
            v[c] = v[c].astype(float).round(3)
        t = t.merge(v, on="structure", how="left")
    from ..analysis.gates import quality_last
    quality_last(t).to_csv(path, index=False)


def merge_svs(out_root: Path, study: str) -> bool:
    """Merge ``<study>_megre_svs.csv`` into ``<study>_svs_results.csv``."""
    src = Path(out_root) / f"{study}_megre_svs.csv"
    vals = pd.read_csv(src) if src.is_file() else None
    _merge(Path(out_root) / f"{study}_svs_results.csv", vals, SVS_COLUMNS)
    return vals is not None


def merge_scan(out_root: Path, scan_id: str) -> bool:
    """Pool ``<scan>_megre_subvoxels.csv`` over each region and merge into the tables."""
    out_root = Path(out_root)
    src = out_root / f"{scan_id}_megre_subvoxels.csv"
    regs = None
    if src.is_file():
        regs = region_metrics(pd.read_csv(src), out_root / f"{scan_id}_regions", scan_id)
    for name in (f"{scan_id}_regional_results.csv", f"{scan_id}_regional_results_all.csv"):
        _merge(out_root / name, regs, REGION_COLUMNS)
    return regs is not None


# --- hooks: re-measure after mrsi-svs / mrsi-recon rewrite their tables ------------

def update_svs(out_root: Path, study: str, geometries: dict) -> str | None:
    """If the study's maps exist, measure these single voxels and merge the columns."""
    maps = load_maps(out_root, study)
    if maps is None or not geometries:
        return None
    df = svs_metrics(maps, geometries)
    df.round(3).to_csv(Path(out_root) / f"{study}_megre_svs.csv", index=False)
    merge_svs(out_root, study)
    return f"{study}: R2*/QSM/SWI measured in {len(df)} single voxels"


def update_scan(out_root: Path, scan_id: str, geom) -> str | None:
    """If the study's maps exist, measure this MRSI scan's sub-voxels and merge."""
    from ..quant.anchor import study_of
    study = study_of(scan_id, out_root)
    maps = load_maps(out_root, study) or load_maps(out_root, scan_id)
    if maps is None:
        return None
    sub = subvoxel_metrics(maps, geom)
    sub.round(3).to_csv(Path(out_root) / f"{scan_id}_megre_subvoxels.csv", index=False)
    merge_scan(out_root, scan_id)
    return f"{scan_id}: R2*/QSM/SWI measured in {len(sub)} sub-voxels"
