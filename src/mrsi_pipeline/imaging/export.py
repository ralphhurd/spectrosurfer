"""ImageJ/Fiji-editable exports: raster planes (TIFF) + grid/PRESS overlays (ROIs).

Separates the *data* (full-range rasters you can window freely, plus vector
overlays) from the styled figure PNGs. Rasters are written with row 0 = top so
they display upright in ImageJ; overlay coordinates use the same pixel frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .grid import CellPolygon
from .reslice import Plane


def _uv_to_pixel(plane: Plane, uv_mm: np.ndarray) -> np.ndarray:
    """In-plane (u,v) mm → pixel (x, y) of an upright (row0=top) raster of this plane."""
    px_v, px_u = plane.image.shape
    u = np.asarray(uv_mm, float)[..., 0]
    v = np.asarray(uv_mm, float)[..., 1]
    x = (u + plane.fov_u / 2) / plane.fov_u * px_u
    y = (plane.fov_v / 2 - v) / plane.fov_v * px_v  # flip: +v is up
    return np.stack([x, y], axis=-1)


def save_plane_tiff(plane: Plane, path: str | Path, kind: str = "t1") -> Path:
    """Write a reformatted plane as TIFF (upright). ``t1`` → uint16, ``phase`` → float32."""
    import tifffile

    path = Path(path)
    img = np.flipud(plane.image)  # row0 = top
    if kind == "t1":
        arr = np.clip(np.nan_to_num(img), 0, 65535).astype(np.uint16)
    elif kind == "phase":
        arr = img.astype(np.float32)  # Hz preserved; ImageJ applies its own LUT
    else:
        raise ValueError(f"kind must be 't1' or 'phase', got {kind!r}")
    tifffile.imwrite(path, arr)
    return path


def save_rois(polys: list[CellPolygon], plane: Plane, path: str | Path) -> Path:
    """Write grid/PRESS polygons as an ImageJ ``RoiSet.zip`` in the plane's pixel frame."""
    from roifile import ImagejRoi, roiwrite

    path = Path(path)
    if path.exists():
        path.unlink()  # roiwrite appends; start clean
    rois = []
    for p in polys:
        pix = _uv_to_pixel(plane, p.uv).astype(np.float32)
        roi = ImagejRoi.frompoints(pix)
        roi.name = p.label
        rois.append(roi)
    roiwrite(str(path), rois)
    return path


def save_polygons_json(polys: list[CellPolygon], plane: Plane, path: str | Path) -> Path:
    """Emit the same overlays as JSON (mm + pixel coords) for non-ImageJ use."""
    path = Path(path)
    out = []
    for p in polys:
        out.append({
            "label": p.label,
            "color": p.color,
            "uv_mm": np.asarray(p.uv, float).tolist(),
            "pixel_xy": _uv_to_pixel(plane, p.uv).tolist(),
        })
    path.write_text(json.dumps(out, indent=2))
    return path
