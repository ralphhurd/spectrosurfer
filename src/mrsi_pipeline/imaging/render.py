"""Shared orchestration for the Figure-2 panels (used by the CLI and the GUI)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .dicom import Volume
from .figures import render_panel_A, render_panel_B, render_panel_D
from .pfile import MRSIGeometry
from .phase_stats import phase_stats


@dataclass
class RenderOptions:
    fov_oblique: float = 100.0
    fov_ortho: float = 200.0
    px: int = 400
    t1_window: float | None = None
    t1_level: float | None = None
    t1_clip: tuple[float, float] | None = None
    phase_range: float = 219.0
    mask_frac: float = 0.08
    show_subvoxels: bool = True
    show_macro: bool = True
    #: Second view in panels A/B: "axial" (native) or "oblique" (the MRSI plane).
    ab_plane: str = "axial"
    show_macro: bool = True


@dataclass
class FigureResult:
    figA: object
    infoA: dict
    figD: object
    infoD: dict
    figB: object | None = None
    infoB: dict | None = None
    stats: object | None = None  # pandas DataFrame


def generate_figures(geom: MRSIGeometry, t1: Volume, phase: Volume | None = None,
                     magnitude: Volume | None = None, opts: RenderOptions | None = None
                     ) -> FigureResult:
    """Render panels A and D always, plus B and phase stats when a phase map is given."""
    opts = opts or RenderOptions()
    wl = dict(window=opts.t1_window, level=opts.t1_level, clip=opts.t1_clip)

    figA, infoA = render_panel_A(t1, geom, fov=opts.fov_ortho, px=opts.px,
                                 ab_plane=opts.ab_plane, **wl)
    figD, infoD = render_panel_D(t1, geom, fov=opts.fov_oblique, px=opts.px,
                                 show_subvoxels=opts.show_subvoxels,
                                 show_macro=opts.show_macro, **wl)
    res = FigureResult(figA=figA, infoA=infoA, figD=figD, infoD=infoD)

    if phase is not None:
        res.figB, res.infoB = render_panel_B(
            t1, phase, geom, magnitude=magnitude, mask_frac=opts.mask_frac,
            phase_range=opts.phase_range, fov=opts.fov_ortho, px=opts.px,
            t1_window=opts.t1_window, t1_level=opts.t1_level, t1_clip=opts.t1_clip,
            ab_plane=opts.ab_plane,
        )
        res.stats = phase_stats(geom, phase, include_subvoxels=opts.show_subvoxels,
                                magnitude=magnitude, mask_frac=opts.mask_frac)
    return res


def save_all(result: FigureResult, out_dir: str | Path, geom: MRSIGeometry, *,
             export_editable: bool = False, show_subvoxels: bool = True,
             dpi: int = 150) -> list[Path]:
    """Write the panel PNGs, phase-stats CSV, and (optionally) editable exports."""
    from .export import save_plane_tiff, save_polygons_json, save_rois
    from .grid import CellPolygon, macro_polygons, press_polygon, subvoxel_polygons

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    result.figA.savefig(out / "panelA.png", dpi=dpi)
    result.figD.savefig(out / "panelD.png", dpi=dpi)
    written += [out / "panelA.png", out / "panelD.png"]
    if result.figB is not None:
        result.figB.savefig(out / "panelB.png", dpi=dpi)
        written.append(out / "panelB.png")
    if result.stats is not None:
        result.stats.to_csv(out / "phase_stats.csv", index=False)
        written.append(out / "phase_stats.csv")

    if export_editable:
        edit = out / "editable"
        edit.mkdir(parents=True, exist_ok=True)
        obl = result.infoD["oblique"]
        save_plane_tiff(obl, edit / "D_oblique_t1.tif", "t1")
        d_polys = macro_polygons(geom, obl, 9, 3)
        if show_subvoxels:
            d_polys = subvoxel_polygons(geom, obl) + d_polys
        pc = press_polygon(geom, obl)
        d_polys.append(CellPolygon(label="press", uv=pc, color="yellow"))
        save_rois(d_polys, obl, edit / "D_grid_RoiSet.zip")
        save_polygons_json(d_polys, obl, edit / "D_grid.json")
        kind = result.infoA.get("second_kind", "axial")
        save_plane_tiff(result.infoA["sagittal"], edit / "A_sagittal_t1.tif", "t1")
        save_plane_tiff(result.infoA["second"], edit / f"A_{kind}_t1.tif", "t1")
        if result.infoB is not None:
            save_plane_tiff(result.infoB["sagittal"], edit / "B_sagittal_phase.tif", "phase")
            save_plane_tiff(result.infoB["second"], edit / f"B_{kind}_phase.tif", "phase")
        written.append(edit)
    return written
