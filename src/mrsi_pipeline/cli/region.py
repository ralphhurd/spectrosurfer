"""``mrsi-region``: define a hand-picked region for the pipeline to treat as anatomy.

Custom regions need no new machinery — anything matching
``<scan>_percentages_<name>.txt`` is discovered and reported under its token, and
the ``center3x3``/``UR3x3`` blocks already in use are exactly this. What that
format costs is a row per sub-voxel, which is tedious to write by hand and easy
to get subtly wrong.

So this writes the file for you, from whichever way you happen to be thinking
about the region::

    mrsi-region --data-dir STUDY --name mypick --cols 16-17 --rows 16-17
    mrsi-region --data-dir STUDY --name mypick --voxels 16,16 17,16
    mrsi-region --data-dir STUDY --name mypick --mask-values 31,32,40,41

Col/Row are the labels the study CSV and the spectral grid display use, so a
region can be picked straight off a plot. Weights default to 1.0 — a selection,
not a tissue fraction — but ``--weight`` accepts a partial volume.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

#: Tokens the pipeline reserves for tissue classes and the subcortical union.
from ..io.config import RESERVED_TOKENS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mrsi-region",
        description="Write a hand-picked region file the pipeline treats as anatomy.",
    )
    p.add_argument("--data-dir", required=True, type=Path,
                   help="Study directory; the file is written here.")
    p.add_argument("--name", required=True,
                   help="Region token, e.g. 'mypick'. Becomes the label in results.")
    p.add_argument("--scan-id", help="Auto-detected from the study when omitted.")

    pick = p.add_argument_group("what to include (choose one)")
    pick.add_argument("--cols", help="Column range as LO-HI, e.g. 16-17.")
    pick.add_argument("--rows", help="Row range as LO-HI, e.g. 16-17.")
    pick.add_argument("--voxels", nargs="+", metavar="COL,ROW",
                      help="Explicit voxels, e.g. --voxels 16,16 17,16")
    pick.add_argument("--mask-values", help="Comma-separated mask_values, 1-based.")

    p.add_argument("--weight", type=float, default=1.0,
                   help="Weight for each selected sub-voxel (default 1.0).")
    p.add_argument("--force", action="store_true",
                   help="Overwrite an existing region file of the same name.")
    return p


def _range(text: str) -> range:
    lo, _, hi = text.partition("-")
    if not hi:
        lo = hi = text
    return range(int(lo), int(hi) + 1)


def _grid_for(data_dir: Path, scan_id: str):
    """The study's grid, from its CSV if there is one, else from the P-file."""
    from ..grid.reconcile import GridSpec, derive_grid
    from ..io.config import discover_pfile, looks_like_lcmodel_csv
    from ..io.lcmodel_csv import parse_lcmodel_csv

    for candidate in sorted(data_dir.glob("*.csv")):
        if looks_like_lcmodel_csv(candidate):
            return derive_grid(parse_lcmodel_csv(candidate).coords)

    pfile = discover_pfile(data_dir)
    if pfile is None:
        raise SystemExit(
            f"error: need an LCModel CSV or a P-file in {data_dir} to know the grid"
        )
    from ..imaging.pfile import read_mrsi_geometry

    geometry = read_mrsi_geometry(pfile)
    n_cols, n_rows = geometry.analyzed_shape()
    centre = geometry.center_index
    return GridSpec(
        col_min=centre - n_cols // 2, col_max=centre + n_cols // 2,
        row_min=centre - n_rows // 2, row_max=centre + n_rows // 2,
    )


def selected_mask_values(args, grid) -> list[int]:
    """Resolve whichever selection form was given into mask_values."""
    if args.mask_values:
        return sorted({int(v) for v in args.mask_values.split(",") if v.strip()})

    pairs: list[tuple[int, int]] = []
    if args.voxels:
        for item in args.voxels:
            col, _, row = item.partition(",")
            pairs.append((int(col), int(row)))
    elif args.cols or args.rows:
        cols = _range(args.cols) if args.cols else range(grid.col_min, grid.col_max + 1)
        rows = _range(args.rows) if args.rows else range(grid.row_min, grid.row_max + 1)
        pairs = [(c, r) for r in rows for c in cols]
    else:
        raise SystemExit(
            "error: choose --cols/--rows, --voxels or --mask-values"
        )

    outside = [(c, r) for c, r in pairs
               if not (grid.col_min <= c <= grid.col_max
                       and grid.row_min <= r <= grid.row_max)]
    if outside:
        raise SystemExit(
            f"error: {outside[:4]} lie outside the grid "
            f"(Col {grid.col_min}-{grid.col_max}, Row {grid.row_min}-{grid.row_max})"
        )
    return sorted({grid.mask_value(c, r) for c, r in pairs})


def write_region(
    path: Path, mask_values: list[int], n_subvoxels: int, weight: float = 1.0
) -> Path:
    """Write the dense ``mask_value tissue%`` form the parser expects.

    Dense rather than sparse: the full-grid file is what
    ``validate_segmentation_extent`` checks against, and a short file would be
    rejected rather than silently zero-filled.
    """
    chosen = set(mask_values)
    lines = ["mask_value tissue%"]
    lines += [f"{mv} {weight if mv in chosen else 0.0:.6f}"
              for mv in range(1, n_subvoxels + 1)]
    path.write_text("\n".join(lines) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    from ..io.config import detect_scan_id

    args = build_parser().parse_args(argv)
    data_dir = args.data_dir.expanduser()

    name = args.name.strip()
    if name in RESERVED_TOKENS:
        print(f"error: '{name}' is reserved ({sorted(RESERVED_TOKENS)} are tissue "
              f"classes, not ROIs); pick another name", file=sys.stderr)
        return 1

    scan_id = args.scan_id or detect_scan_id(data_dir)
    if not scan_id:
        print(f"error: could not detect a scan id in {data_dir}; pass --scan-id",
              file=sys.stderr)
        return 1

    grid = _grid_for(data_dir, scan_id)
    mask_values = selected_mask_values(args, grid)
    if not mask_values:
        print("error: the selection is empty", file=sys.stderr)
        return 1

    out = data_dir / f"{scan_id}_percentages_{name}.txt"
    if out.exists() and not args.force:
        print(f"error: {out.name} already exists; pass --force to overwrite",
              file=sys.stderr)
        return 1

    write_region(out, mask_values, grid.n_subvoxels, args.weight)
    coords = [(c, r) for r in range(grid.row_min, grid.row_max + 1)
              for c in range(grid.col_min, grid.col_max + 1)
              if grid.mask_value(c, r) in set(mask_values)]
    print(f"wrote {out}", file=sys.stderr)
    print(f"# region '{name}': {len(mask_values)} sub-voxels, weight {args.weight:g}")
    print(f"# mask_values {mask_values}")
    print(f"# Col,Row {coords}")
    print(f"# it will be fitted and plotted by the next mrsi-recon run")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
