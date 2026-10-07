"""``mrsi-megre`` — R2*/T2*, QSM and SWI from the study's multi-echo GRE, measured in
every single-voxel box and MRSI region, with figures.

    uv run --extra imaging mrsi-megre --data-dir ~/Desktop/MRS_data/cni/spectrowips/testcsi30 \\
        --out-dir ~/Desktop/GUI_output

Computes the maps once (``<study>_megre/``, NIfTI; ``--force`` recomputes), then
writes ``<study>_megre_svs.csv`` and ``<scan>_megre_subvoxels.csv``, merges the
columns into ``<study>_svs_results.csv`` and the regional tables, and draws
``<exam>_figures/<exam>_svs<N>_megre.png`` and ``<scan>_megre.png`` (the same
layout, with the MRSI grid).
A study without a multi-echo GRE (testcsi41-53) is reported and skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mrsi-megre", description=__doc__.split("\n\n")[0])
    p.add_argument("--data-dir", type=Path, required=True,
                   help="The study (Flywheel download, scanner export or standard layout).")
    p.add_argument("--out-dir", type=Path, default=Path.home() / "Desktop" / "GUI_output",
                   help="The output root shared with mrsi-recon/mrsi-svs.")
    p.add_argument("--scan-id", default=None, help="Study scan id (default: detected).")
    p.add_argument("--force", action="store_true", help="Recompute the maps even if cached.")
    p.add_argument("--no-figures", action="store_true", help="Skip the figures.")
    return p


def _svs_geometries(staged: Path) -> dict:
    from .pfile import read_mrsi_geometry
    from ..svs.cli import discover_svs
    out = {}
    for ident, pfile in discover_svs(staged):
        try:
            out[ident] = read_mrsi_geometry(pfile)
        except Exception as exc:  # noqa: BLE001
            print(f"# svs{ident}: no geometry ({exc})", file=sys.stderr)
    return out


def _mrsi_scans(staged: Path, out_root: Path, study: str) -> dict:
    """scan id -> geometry, for the MRSI scans that have regional tables."""
    from .pfile import read_mrsi_geometry
    from ..io.sources import manifest_zerofill, staged_mrsi_pfiles
    pairs = staged_mrsi_pfiles(staged)
    out = {}
    for ident, pfile in pairs:
        for scan in (f"{study}_{ident}",) + ((study,) if len(pairs) == 1 else ()):
            if (out_root / f"{scan}_regional_results.csv").is_file():
                # The fit's own grid: the regions were built on it.
                out[scan] = read_mrsi_geometry(pfile, manifest_zerofill(out_root, scan))
                break
    return out


def _t1(staged: Path):
    from .dicom import load_dicom_series
    from .discover import detect_exam, discover_exam_inputs
    exam = detect_exam(staged)
    found = discover_exam_inputs(staged, exam) if exam else None
    return exam, (load_dicom_series(found.t1) if found is not None and found.t1 else None)


def run(args) -> int:
    from ..io.config import detect_scan_id
    from ..io.sources import resolve_data_dir
    from .inbox import load_maps, merge_scan, merge_svs, subvoxel_metrics, svs_metrics
    from .megre_maps import ensure_maps

    out_root = args.out_dir.expanduser()
    study_src, staged, sid = resolve_data_dir(args.data_dir, args.scan_id)
    study = args.scan_id or sid or detect_scan_id(staged) or staged.name
    info = ensure_maps(args.data_dir.expanduser(), out_root, study, force=args.force)
    if info is None:
        info = ensure_maps(staged, out_root, study, force=args.force)
    if info is None:
        print(f"{study}: no multi-echo GRE in this study; nothing to do", file=sys.stderr)
        return 0
    print(f"# {study}: maps in {out_root / (study + '_megre')} "
          f"(QSM reference: {info.get('qsm_reference')})", file=sys.stderr)
    maps = load_maps(out_root, study)

    svs_geoms = _svs_geometries(staged)
    if svs_geoms:
        df = svs_metrics(maps, svs_geoms)
        df.round(3).to_csv(out_root / f"{study}_megre_svs.csv", index=False)
        merge_svs(out_root, study)
        print(f"# {len(df)} single voxels measured", file=sys.stderr)
    scans = _mrsi_scans(staged, out_root, study)
    for scan, geom in scans.items():
        sub = subvoxel_metrics(maps, geom)
        sub.round(3).to_csv(out_root / f"{scan}_megre_subvoxels.csv", index=False)
        merge_scan(out_root, scan)
        print(f"# {scan}: {len(sub)} sub-voxels measured, regional columns merged",
              file=sys.stderr)

    if not args.no_figures:
        _figures(out_root, staged, study, maps, svs_geoms, scans)
    return 0


def _figures(out_root, staged, study, maps, svs_geoms, scans) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from .inbox import SAMPLE_MM, sample_values_at
        from .megre import load_nifti_volume
        from .megre_fig import render_mrsi_megre, render_svs_megre
        from .render import figures_dir
        from ..segmentation.project import box_offsets

        exam, t1 = _t1(staged)
        figs = figures_dir(out_root, exam, study)
        figs.mkdir(parents=True, exist_ok=True)
        prefix = exam or study
        d = out_root / f"{study}_megre"
        if (d / "swi_minip.nii.gz").is_file():
            maps = {**maps, "swi_minip": load_nifti_volume(d / "swi_minip.nii.gz")}
        fov = 3.0 * max(float(max(g.press_size)) for g in svs_geoms.values()) if svs_geoms else None
        def dark_threshold(g):
            """cpb-mrs SWI dark-spot threshold from the box's own SWI values."""
            if "swi" not in maps:
                return None
            v = sample_values_at(maps["swi"], g.press_center, box_offsets(
                np.asarray(g.row_dir), np.asarray(g.col_dir), np.asarray(g.normal),
                tuple(float(s) for s in g.press_size), SAMPLE_MM))
            v = v[np.isfinite(v)]
            if not v.size:
                return None
            med = np.median(v)
            return med - 2.5 * 1.4826 * np.median(np.abs(v - med))

        for ident, g in svs_geoms.items():
            fig = render_svs_megre(maps, t1, g, f"{study} svs{ident} — {g.series_desc}",
                                   fov=fov, swi_threshold=dark_threshold(g))
            path = figs / f"{prefix}_svs{ident}_megre.png"
            fig.savefig(path, dpi=130)
            plt.close(fig)
            print(f"wrote {path}", file=sys.stderr)
        # An MRSI scan in the single-voxel layout, with its grid (RH, 2026-10-05:
        # replaces <scan>_megre_grid.png and <scan>_swi_grid.png).
        for scan, g in scans.items():
            fig = render_mrsi_megre(maps, t1, g, f"{scan} — {g.series_desc}")
            path = figs / f"{scan}_megre.png"
            fig.savefig(path, dpi=130)
            plt.close(fig)
            print(f"wrote {path}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 -- the measurements are the deliverable
        print(f"# megre figures skipped: {type(exc).__name__}: {exc}", file=sys.stderr)


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
