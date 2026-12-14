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
    #: The colour-coded 3x3 macro boxes in panel D: off by default, as in the imaging tab
    #: (RH, 2026-10-05; CLI and recon panels too since 2026-12-02). ``mrsi-figures --macro``.
    show_macro: bool = False
    #: Second view in panels A/B: "oblique" (the MRSI plane, default) or "axial".
    ab_plane: str = "oblique"
    #: Panel E's minimum field of view (mm). Tighter than D's -- it is a zoom on
    #: the subcortical structures -- but grown automatically so the PRESS box and
    #: grid always fit (a large oblique box would otherwise run off the panel).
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
            alpha=opts.seg_alpha, show_subvoxels=opts.show_subvoxels, clip=opts.t1_clip)
    return res


def figures_dir(out_root: str | Path, exam: str | None = None,
                scan_id: str | None = None) -> Path:
    """The one directory a study's figure panels belong in.

    ``<out-root>/<exam>_figures``, falling back to the scan id and then to a
    bare ``figures``. Shared by the recon and the imaging path deliberately: the
    recon draws panel C from the FIDs long before the imaging panels exist, and
    if the two computed this name separately a study would end up with its
    panels split across two directories named after the same scan.
    """
    tag = exam or scan_id
    return Path(out_root) / (f"{tag}_figures" if tag else "figures")


#: What the recon called panel C before it was filed with the other panels.
#: Still read, never written — studies processed before that change have it.
LEGACY_PANEL_C = "_panelC_spectra.png"


def find_panel_c(out_dir: str | Path, scan_id: str | None = None,
                 exam: str | None = None) -> Path | None:
    """Locate a recon-produced panel C for this study, if one exists.

    Panel C is produced by the recon, long before (and independently of) the
    imaging panels, because it needs the FIDs rather than the images. This finds
    it so ``save_all`` can file it with A/B/D/E.

    Looked for in the figures directory first, then at the output root under the
    legacy name — a study fitted before panel C was filed with the other panels
    still has it there, and re-running the recon to relocate one PNG would cost
    an hour of LCModel.

    Matching is by ``scan_id`` when one is known — an out-dir shared by a batch
    holds one panel C per study, and picking the wrong one would put another
    study's spectra in this study's figure set. Without a ``scan_id`` a single
    unambiguous match is accepted and anything else returns ``None``.
    """
    out_dir = Path(out_dir)
    figs = figures_dir(out_dir, exam, scan_id)
    if scan_id or exam:
        # Prefer the scan-id name the recon now writes (unique per run, so two
        # same-exam series do not collide); fall back to the legacy exam name for
        # studies fitted before this change, then the root legacy name.
        for candidate in (figs / f"{scan_id}_panelC.png" if scan_id else None,
                          figs / f"{exam}_panelC.png" if exam else None,
                          out_dir / f"{scan_id}{LEGACY_PANEL_C}" if scan_id else None):
            if candidate is not None and candidate.is_file():
                return candidate
        return None
    found = sorted(figs.glob("*_panelC.png")) or \
        sorted(out_dir.glob(f"*{LEGACY_PANEL_C}"))
    return found[0] if len(found) == 1 else None


def find_panel_ce(out_dir: str | Path, scan_id: str | None = None,
                  exam: str | None = None) -> Path | None:
    """Locate a panel CE (spectra over the segmentation) for this study.

    Written by the recon, next to its panel C and named by scan id, whenever the
    study has been segmented; ``mrsi-figures`` writes the same name. Matching is
    by ``scan_id`` when known; otherwise a single unambiguous match is accepted.
    """
    figs = figures_dir(out_dir, exam, scan_id)
    if scan_id:
        cand = figs / f"{scan_id}_panelCE.png"
        return cand if cand.is_file() else None
    found = sorted(figs.glob("*_panelCE.png"))
    return found[0] if len(found) == 1 else None


def render_panel_ce(t1: Volume, labels: Volume, geom: MRSIGeometry, fids, grid, *,
                    sw: float, hzppm: float, noise_sd=None, fov: float = 90.0,
                    title: str | None = None, clip=None):
    """**Panel CE** from FIDs: each analysed sub-voxel's spectrum in its grid cell,
    over the segmentation, on the MRSI plane.

    One implementation for the recon (its own processed FIDs, so CE shows exactly
    what was fitted), ``mrsi-figures`` and the GUI's Figures tab. ``fids`` are in
    ``grid`` raster order (columns the inner loop), as ``ReconResult.fids``.
    """
    import numpy as np

    from ..recon.spectra import _positions, spectral_grid
    from .figures import render_spectra_on_seg

    if noise_sd is None:
        from ..recon.neff import spatial_noise
        noise_sd = np.sqrt(spatial_noise(fids, sw).variance)
    ppm, spectra = spectral_grid(fids, sw=sw, hzppm=hzppm, noise_sd=noise_sd)
    fig, _ = render_spectra_on_seg(t1, labels, geom, _positions(grid), ppm, spectra,
                                   fov=fov, title=title, clip=clip)
    return fig


def save_all(result: FigureResult, out_dir: str | Path, geom: MRSIGeometry, *,
             export_editable: bool = False, show_subvoxels: bool = True,
             dpi: int = 150, exam: str | None = None,
             panel_c: str | Path | None = None,
             panel_ce: object | None = None,
             scan_id: str | None = None) -> list[Path]:
    """Write the panel PNGs, phase-stats CSV, and (optionally) editable exports.

    Everything goes into an output subdirectory of ``out_dir`` (``<exam>_figures``,
    or ``figures`` when no exam is known), with the ImageJ-editable rasters/ROIs in
    an ``editable`` subdirectory of that::

        out_dir/32599_figures/32599_panelA.png
        out_dir/32599_figures/editable/32599_D_mrsi_t1.tif

    ``exam`` also prefixes every written filename -- unless ``scan_id`` is given,
    which then does (``testcsi30_8_panelA.png``). A study holds several MRSI
    series and panels A/B/D/E are drawn from ONE prescription, so exam-named
    panels from a second series overwrote the first; scan-named ones sit beside
    the recon's ``<scan>_panelC.png`` / ``_panelCE.png``.

    ``panel_c`` is the recon's spectral array, copied in as ``<exam>_panelC.png``
    so that all four of Figure 2's panels sit in one directory. It is **copied,
    not moved**: the recon owns that file, runs without this tool, and may be
    re-run on its own. Nothing is rendered here — panel C needs FIDs, which the
    imaging path never loads.

    ``panel_ce`` is panel CE: either a path to the recon's PNG (copied, like
    panel C) or a matplotlib figure rendered live (saved), as ``<exam>_panelCE.png``.
    """
    from .export import save_plane_tiff, save_polygons_json, save_rois
    from .grid import CellPolygon, macro_polygons, press_polygon, subvoxel_polygons

    out = figures_dir(out_dir, exam, scan_id)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    tag = scan_id or exam
    pre = f"{tag}_" if tag else ""  # e.g. "testcsi30_8_panelA.png", "32599_panelA.png"

    result.figA.savefig(out / f"{pre}panelA.png", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    result.figD.savefig(out / f"{pre}panelD.png", dpi=dpi)
    written += [out / f"{pre}panelA.png", out / f"{pre}panelD.png"]
    if result.figB is not None:
        result.figB.savefig(out / f"{pre}panelB.png", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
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
    if panel_ce is not None:
        dest = out / f"{pre}panelCE.png"
        if isinstance(panel_ce, (str, Path)):
            import shutil
            if Path(panel_ce).resolve() != dest.resolve():
                shutil.copyfile(panel_ce, dest)
        else:
            panel_ce.savefig(dest, dpi=dpi)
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
