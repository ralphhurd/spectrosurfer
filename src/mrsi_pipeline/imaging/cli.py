"""`mrsi-figures`: render AC/DC proposal Figure-2 panels A, B, D from raw inputs.

Inputs are limited to the isotropic T1 (DICOM), one HOS phase map (DICOM), and
the GE P-file — all MRSI geometry is derived from the P-file header.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mrsi-figures",
        description="Render Figure-2 panels A/B/D and per-voxel phase stats.",
    )
    p.add_argument("--pfile", required=True, type=Path, help="GE P-file (geometry).")
    p.add_argument("--t1", required=True, type=Path, help="T1 DICOM series directory.")
    p.add_argument("--phase", type=Path, help="HOS phase-map DICOM series (for B + stats).")
    p.add_argument("--out-dir", required=True, type=Path)

    p.add_argument("--fov-oblique", type=float, default=100.0, help="Panel D FOV (mm).")
    p.add_argument("--fov-ortho", type=float, default=200.0, help="Panels A/B FOV (mm).")
    p.add_argument("--px", type=int, default=400)

    g = p.add_argument_group("grayscale window/level")
    g.add_argument("--t1-window", type=float)
    g.add_argument("--t1-level", type=float)
    g.add_argument("--t1-clip", type=float, nargs=2, metavar=("LO", "HI"),
                   help="Percentiles for the T1 window, e.g. 1 99.")
    p.add_argument("--phase-range", type=float, default=219.0, help="±Hz for the LUT.")
    p.add_argument("--mask-frac", type=float, default=0.08,
                   help="Brain-mask threshold as a fraction of the magnitude's 95th "
                   "percentile (masks out-of-brain phase). 0 disables.")

    p.add_argument("--no-subvoxels", action="store_true", help="Hide the 81 sub-voxel outlines in D.")
    p.add_argument("--export-editable", action="store_true",
                   help="Also write TIFF planes + ImageJ RoiSet.zip + JSON overlays.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")

    from .dicom import load_b0map, load_dicom_series
    from .export import save_plane_tiff, save_polygons_json, save_rois
    from .figures import render_panel_A, render_panel_B, render_panel_D
    from .grid import CellPolygon, macro_polygons, press_polygon, subvoxel_polygons
    from .pfile import read_mrsi_geometry
    from .phase_stats import phase_stats

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    edit = out / "editable"

    geom = read_mrsi_geometry(args.pfile)
    t1 = load_dicom_series(args.t1)
    phase, magnitude = load_b0map(args.phase) if args.phase else (None, None)
    if args.mask_frac <= 0:
        magnitude = None
    wl = dict(window=args.t1_window, level=args.t1_level,
              clip=tuple(args.t1_clip) if args.t1_clip else None)

    # Panel A
    figA, infoA = render_panel_A(t1, geom, fov=args.fov_ortho, px=args.px, **wl)
    figA.savefig(out / "panelA.png", dpi=150, bbox_inches="tight")
    print(f"wrote {out/'panelA.png'}", file=sys.stderr)

    # Panel D
    figD, infoD = render_panel_D(t1, geom, fov=args.fov_oblique, px=args.px,
                                 show_subvoxels=not args.no_subvoxels, **wl)
    figD.savefig(out / "panelD.png", dpi=150, bbox_inches="tight")
    print(f"wrote {out/'panelD.png'}", file=sys.stderr)

    # Panel B + phase stats (need the phase map)
    infoB = None
    if phase is not None:
        figB, infoB = render_panel_B(t1, phase, geom, magnitude=magnitude,
                                     mask_frac=args.mask_frac, phase_range=args.phase_range,
                                     fov=args.fov_ortho, px=args.px,
                                     t1_window=args.t1_window, t1_level=args.t1_level,
                                     t1_clip=tuple(args.t1_clip) if args.t1_clip else None)
        figB.savefig(out / "panelB.png", dpi=150, bbox_inches="tight")
        stats = phase_stats(geom, phase, include_subvoxels=not args.no_subvoxels,
                            magnitude=magnitude, mask_frac=args.mask_frac)
        stats.to_csv(out / "phase_stats.csv", index=False)
        print(f"wrote {out/'panelB.png'} and {out/'phase_stats.csv'}", file=sys.stderr)
    else:
        print("no --phase given: skipping panel B and phase_stats.csv", file=sys.stderr)

    if args.export_editable:
        edit.mkdir(parents=True, exist_ok=True)
        obl = infoD["oblique"]
        save_plane_tiff(obl, edit / "D_oblique_t1.tif", "t1")
        d_polys = macro_polygons(geom, obl, 9, 3)
        if not args.no_subvoxels:
            d_polys = subvoxel_polygons(geom, obl, 9) + d_polys
        pc = press_polygon(geom, obl)
        d_polys.append(CellPolygon(label="press", uv=pc, color="yellow"))
        save_rois(d_polys, obl, edit / "D_grid_RoiSet.zip")
        save_polygons_json(d_polys, obl, edit / "D_grid.json")

        save_plane_tiff(infoA["sagittal"], edit / "A_sagittal_t1.tif", "t1")
        save_plane_tiff(infoA["axial"], edit / "A_axial_t1.tif", "t1")
        if infoB is not None:
            save_plane_tiff(infoB["sagittal"], edit / "B_sagittal_phase.tif", "phase")
            save_plane_tiff(infoB["axial"], edit / "B_axial_phase.tif", "phase")
        print(f"wrote editable exports to {edit}", file=sys.stderr)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
