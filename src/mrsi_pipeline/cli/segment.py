"""``mrsi-segment``: FreeSurfer labels + P-file geometry -> percentages files.

Produces the ``<scan>_percentages_<token>.txt`` files that ``mrsi-pipeline``
consumes, so a study can be analysed without waiting on another site's
projection::

    mrsi-segment --data-dir ~/Desktop/mrsi_data/testcsi_test \\
                 --labels ~/freesurfer/testcsi53/mri/aparc+aseg.mgz

⚠️ This does **not** run FreeSurfer. It needs a labelled volume that already
exists — from the other site, or from a local FastSurfer/recon-all run. See
``docs/segmentation-local.md``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mrsi-segment",
        description="Project a FreeSurfer segmentation onto the MRSI grid.",
    )
    p.add_argument("--labels", required=True, type=Path,
                   help="Labelled volume (aparc+aseg.mgz, aseg.mgz, or NIfTI). "
                        "Insula needs a parcellation; aseg alone has only the "
                        "five subcortical structures.")
    p.add_argument("--data-dir", type=Path,
                   help="Study directory; the P-file and scan id are found in it.")
    p.add_argument("--pfile", type=Path, help="P-file (geometry). Overrides discovery.")
    p.add_argument("--scan-id", help="Auto-detected from --data-dir when omitted.")
    p.add_argument("--out-dir", type=Path,
                   help="Where to write. Defaults to --data-dir, i.e. beside the "
                        "study's other inputs, which is where the pipeline looks.")
    p.add_argument("--tokens", nargs="+",
                   help="Which tokens to write (default: all known).")
    p.add_argument("--sample-mm", type=float, default=1.0,
                   help="Lattice spacing. 1.0 reproduces the received files' "
                        "250 samples per 5x5x10 mm sub-voxel; finer costs time "
                        "and changes the quantisation.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from ..imaging.pfile import read_mrsi_geometry
    from ..io.config import detect_scan_id, discover_pfile
    from ..segmentation.project import load_label_volume, project_study

    pfile = args.pfile
    if pfile is None:
        if not args.data_dir:
            raise SystemExit("error: give --pfile, or --data-dir to discover one")
        pfile = discover_pfile(args.data_dir)
        if pfile is None:
            raise SystemExit(f"error: no P-file found under {args.data_dir}")

    scan_id = args.scan_id or (detect_scan_id(args.data_dir) if args.data_dir else None)
    if not scan_id:
        raise SystemExit("error: could not detect a scan id; pass --scan-id")

    out_dir = args.out_dir or args.data_dir
    if out_dir is None:
        raise SystemExit("error: give --out-dir (or --data-dir)")

    if not args.labels.is_file():
        raise SystemExit(f"error: label volume not found: {args.labels}")

    geom = read_mrsi_geometry(pfile)
    labels = load_label_volume(args.labels)
    n_cols, n_rows = geom.analyzed_shape()
    vx, vy = geom.voxel_size
    n = int(round(vx / args.sample_mm)) * int(round(vy / args.sample_mm)) \
        * int(round(geom.slice_thickness / args.sample_mm))
    print(f"# grid {n_cols}x{n_rows} = {n_cols * n_rows} sub-voxels of "
          f"{vx:.2f} x {vy:.2f} x {geom.slice_thickness:.2f} mm, "
          f"{n} samples each (1/{n} quantisation)", file=sys.stderr)

    written = project_study(labels, geom, out_dir, scan_id,
                            tokens=args.tokens, sample_mm=args.sample_mm)
    for token, path in written.items():
        print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
