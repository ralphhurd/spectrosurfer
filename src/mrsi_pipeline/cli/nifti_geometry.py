"""``mrsi-nifti-geometry`` — the acquired matrix and PRESS box of a foreign NIfTI-MRS grid.

NIfTI-MRS records the reconstructed grid and its orientation, but not the
acquired k-space matrix (so not the zero-fill factor that sets ``N_independent``)
and not the PRESS box (so not which cells to analyse). This writes them to the
grid's sidecar, ``<stem>.geometry.json``, which every SpectroSurfer tool then
reads (``recon/nifti_grid.py``). The NIfTI file itself is not modified.

    mrsi-nifti-geometry grid.nii.gz --acquired-matrix 16 16 --press-cells 4 11 5 12
    mrsi-nifti-geometry grid.nii.gz --press-size 80 60 10 --press-center 0 20 15
    mrsi-nifti-geometry grid.nii.gz            # just show what will be used
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mrsi-nifti-geometry", description=__doc__.split("\n")[0])
    p.add_argument("nifti", type=Path, help="a foreign NIfTI-MRS MRSI grid (.nii / .nii.gz)")
    p.add_argument("--acquired-matrix", type=int, nargs=2, metavar=("NX", "NY"),
                   help="k-space matrix before zero-filling (columns, rows)")
    box = p.add_mutually_exclusive_group()
    box.add_argument("--press-cells", type=int, nargs=4, metavar=("COL0", "COL1", "ROW0", "ROW1"),
                     help="PRESS box as inclusive voxel-index ranges of the file (0-based)")
    box.add_argument("--press-size", type=float, nargs=3, metavar=("ROW_MM", "COL_MM", "NORMAL_MM"),
                     help="PRESS box size (mm) along the grid's column, row and slice axes")
    p.add_argument("--press-center", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="PRESS box centre, RAS mm (with --press-size; default: the grid centre)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from ..imaging.pfile import read_mrsi_geometry
    from ..recon.nifti_grid import read_sidecar, sidecar_path, write_sidecar
    if args.press_center is not None and args.press_cells is not None:
        print("error: --press-center goes with --press-size, not --press-cells", file=sys.stderr)
        return 2
    try:
        if any(v is not None for v in (args.acquired_matrix, args.press_cells, args.press_size,
                                       args.press_center)):
            out = write_sidecar(args.nifti, acquired_matrix=args.acquired_matrix,
                                press_size_mm=args.press_size, press_center_ras=args.press_center,
                                press_cells=args.press_cells)
            print(f"wrote {out}", file=sys.stderr)
        g = read_mrsi_geometry(args.nifti)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    side = read_sidecar(args.nifti)
    cells = g.analyzed_indices()
    cols = sorted({c for c, _ in cells})
    rows = sorted({r for _, r in cells})
    print(f"{args.nifti.name}: grid {g.grid_shape or (g.zerofill, g.zerofill)}, voxel "
          f"{g.voxel_size[0]:.2f} x {g.voxel_size[1]:.2f} x {g.slice_thickness:.2f} mm")
    print(f"  acquired matrix {g.matrix[0]}x{g.matrix[1]} -> zero-fill factor {g.interp_factor:.3f}"
          + ("" if side and "acquired_matrix" in side else "  (assumed: not set)"))
    print(f"  PRESS {g.press_size[0]:.1f} x {g.press_size[1]:.1f} x {g.press_size[2]:.1f} mm at "
          f"{', '.join(f'{v:.1f}' for v in g.press_center)}"
          + ("" if side and "press_size_mm" in side else "  (assumed: whole grid)"))
    print(f"  analysed {len(cols)} x {len(rows)} cells: columns {cols[0]}-{cols[-1]}, "
          f"rows {rows[0]}-{rows[-1]} (centred on cell {g.analysis_center})")
    print(f"  sidecar: {sidecar_path(args.nifti) if side else 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
