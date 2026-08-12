"""Shared orchestration for the Figure-2 panels (used by the CLI and the GUI)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .dicom import Volume
from .figures import render_panel_A, render_panel_B, render_panel_D, render_panel_E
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
    #: Second view in panels A/B: "oblique" (the MRSI plane, default) or "axial".
    ab_plane: str = "oblique"
    #: Panel E's field of view (mm). Tighter than D's -- it is a zoom on the
    #: subcortical structures, not a whole-slice view.
    fov_seg: float = 90.0
    #: Blend weight of the label colours over the T1 in panel E.
    seg_alpha: float = 0.45


@dataclass
class FigureResult:
    figA: object
    infoA: dict
    figD: object
    infoD: dict
    figB: object | None = None
    infoB: dict | None = None
    figE: object | None = None
    infoE: dict | None = None
    stats: object | None = None  # pandas DataFrame


def generate_figures(geom: MRSIGeometry, t1: Volume, phase: Volume | None = None,
                     magnitude: Volume | None = None, opts: RenderOptions | None = None,
                     labels: Volume | None = None) -> FigureResult:
    """Render panels A and D always; B and phase stats with a phase map, E with labels.

    ``labels`` is a segmentation volume. Panel E is the check that the anatomy
    the tissue fractions count is where the spectra are sampled, so it is only
    meaningful once a study has been segmented — hence optional, like B.
    """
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
    if labels is not None:
        res.figE, res.infoE = render_panel_E(
            t1, labels, geom, fov=opts.fov_seg, px=opts.px,
            alpha=opts.seg_alpha, show_subvoxels=opts.show_subvoxels)
    return res


def find_panel_c(out_dir: str | Path, scan_id: str | None = None) -> Path | None:
    """Locate a recon-produced panel C in ``out_dir``, if one is there.

    The recon writes ``<scan_id>_panelC_spectra.png`` at the root of its output
    directory, because it is produced long before (and independently of) the
    imaging panels. This finds it so ``save_all`` can file it with A/B/D.

    Matching is by ``scan_id`` when one is known — an out-dir shared by a batch
    holds one panel C per study, and picking the wrong one would put another
    study's spectra in this study's figure set. Without a ``scan_id`` a single
    unambiguous match is accepted and anything else returns ``None``.
    """
    out_dir = Path(out_dir)
    if scan_id:
        named = out_dir / f"{scan_id}_panelC_spectra.png"
        return named if named.is_file() else None
    found = sorted(out_dir.glob("*_panelC_spectra.png"))
    return found[0] if len(found) == 1 else None


def save_all(result: FigureResult, out_dir: str | Path, geom: MRSIGeometry, *,
             export_editable: bool = False, show_subvoxels: bool = True,
             dpi: int = 150, exam: str | None = None,
             panel_c: str | Path | None = None) -> list[Path]:
    """Write the panel PNGs, phase-stats CSV, and (optionally) editable exports.

    Everything goes into an output subdirectory of ``out_dir`` (``<exam>_figures``,
    or ``figures`` when no exam is known), with the ImageJ-editable rasters/ROIs in
    an ``editable`` subdirectory of that::

        out_dir/32599_figures/32599_panelA.png
        out_dir/32599_figures/editable/32599_D_mrsi_t1.tif

    ``exam`` also prefixes every written filename.

    ``panel_c`` is the recon's spectral array, copied in as ``<exam>_panelC.png``
    so that all four of Figure 2's panels sit in one directory. It is **copied,
    not moved**: the recon owns that file, runs without this tool, and may be
    re-run on its own. Nothing is rendered here — panel C needs FIDs, which the
    imaging path never loads.
    """
    from .export import save_plane_tiff, save_polygons_json, save_rois
    from .grid import CellPolygon, macro_polygons, press_polygon, subvoxel_polygons

    out = Path(out_dir) / (f"{exam}_figures" if exam else "figures")
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    pre = f"{exam}_" if exam else ""  # e.g. "32599_panelA.png"

    result.figA.savefig(out / f"{pre}panelA.png", dpi=dpi)
    result.figD.savefig(out / f"{pre}panelD.png", dpi=dpi)
    written += [out / f"{pre}panelA.png", out / f"{pre}panelD.png"]
    if result.figB is not None:
        result.figB.savefig(out / f"{pre}panelB.png", dpi=dpi)
        written.append(out / f"{pre}panelB.png")
    if result.figE is not None:
        result.figE.savefig(out / f"{pre}panelE.png", dpi=dpi)
        written.append(out / f"{pre}panelE.png")
    if result.stats is not None:
        result.stats.to_csv(out / f"{pre}phase_stats.csv", index=False)
        written.append(out / f"{pre}phase_stats.csv")
    if panel_c is not None:
        import shutil
        src = Path(panel_c)
        dest = out / f"{pre}panelC.png"
        if src.resolve() != dest.resolve():
            shutil.copyfile(src, dest)
        written.append(dest)

    if export_editable:
        edit = out / "editable"
        edit.mkdir(parents=True, exist_ok=True)
        obl = result.infoD["oblique"]
        save_plane_tiff(obl, edit / f"{pre}D_mrsi_t1.tif", "t1")
        d_polys = macro_polygons(geom, obl, 9, 3)
        if show_subvoxels:
            d_polys = subvoxel_polygons(geom, obl) + d_polys
        pc = press_polygon(geom, obl)
        d_polys.append(CellPolygon(label="press", uv=pc, color="yellow"))
        save_rois(d_polys, obl, edit / f"{pre}D_grid_RoiSet.zip")
        save_polygons_json(d_polys, obl, edit / f"{pre}D_grid.json")
        # Name the second view "mrsi" rather than "oblique" — the prescribed plane
        # is not tilted for orthogonal acquisitions.
        kind = result.infoA.get("second_kind", "axial")
        tag = "mrsi" if kind == "oblique" else kind
        save_plane_tiff(result.infoA["sagittal"], edit / f"{pre}A_sagittal_t1.tif", "t1")
        save_plane_tiff(result.infoA["second"], edit / f"{pre}A_{tag}_t1.tif", "t1")
        if result.infoB is not None:
            save_plane_tiff(result.infoB["sagittal"], edit / f"{pre}B_sagittal_phase.tif", "phase")
            save_plane_tiff(result.infoB["second"], edit / f"{pre}B_{tag}_phase.tif", "phase")
        written.append(edit)
    return written
