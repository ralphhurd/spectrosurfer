"""``mrsi-segment``: FreeSurfer labels + P-file geometry -> percentages files.

Produces the ``<scan>_percentages_<token>.txt`` files that ``mrsi-pipeline``
consumes, so a study can be analysed without waiting on another site's
projection::

    mrsi-segment --data-dir ~/Desktop/mrsi_data/testcsi_test \\
                 --labels ~/freesurfer/testcsi53/mri/aparc+aseg.mgz

**With no ``--labels`` it segments the T1 itself**, so a study needs only its
T1, phase map and P-file::

    mrsi-segment --data-dir ~/Desktop/mrsi_data/testcsi_test --out-dir ~/Desktop/out

That runs FastSurfer's segmentation module (~2 min on CPU, no FreeSurfer
licence) and caches the labelled volume, so a second run only re-projects. Pass
``--labels`` to project a volume you already have instead. See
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
    p.add_argument("--labels", type=Path,
                   help="Labelled volume (aparc+aseg.mgz, aseg.mgz, or NIfTI). "
                        "Insula needs a parcellation; aseg alone has only the "
                        "five subcortical structures. Omit to segment the T1 "
                        "here with FastSurfer.")
    p.add_argument("--data-dir", type=Path,
                   help="Study directory; the P-file and scan id are found in it.")
    p.add_argument("--pfile", type=Path, help="P-file (geometry). Overrides discovery.")
    p.add_argument("--scan-id", help="Auto-detected from --data-dir when omitted.")
    p.add_argument("--out-dir", type=Path,
                   help="Where to write. Defaults to --data-dir, i.e. beside the "
                        "study's other inputs, which is where the pipeline looks.")
    p.add_argument("--tokens", nargs="+",
                   help="Which tokens to write (default: all known).")
    seg = p.add_argument_group("segmenting the T1 (when --labels is omitted)")
    seg.add_argument("--t1", type=Path, help="T1 DICOM series. Discovered from "
                                             "--data-dir when omitted.")
    seg.add_argument("--fastsurfer", type=Path,
                     help="FastSurfer checkout. Defaults to $FASTSURFER_HOME, "
                          "else ~/Desktop/FastSurfer. Not vendored, exactly as "
                          "the LCModel binary is not.")
    seg.add_argument("--device", default="cpu",
                     help="cpu (default) or cuda. ⚠️ Metal/mps is NOT a "
                          "supported FastSurfer device.")
    seg.add_argument("--threads", type=int, default=0, help="0 = FastSurfer's default.")
    seg.add_argument("--resegment", action="store_true",
                     help="Re-run even if a labelled volume is already cached.")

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

    label_path = args.labels
    if label_path is None:
        # No volume given: segment the T1 here, which is what makes a study
        # self-contained. Cached, so a re-run only re-projects.
        from ..imaging.discover import detect_exam, discover_exam_inputs
        from ..segmentation.fastsurfer import FastSurferError, segment

        t1 = args.t1
        if t1 is None:
            exam = detect_exam(args.data_dir) if args.data_dir else None
            found = discover_exam_inputs(args.data_dir, exam) if exam else None
            t1 = found.t1 if found else None
        if t1 is None:
            raise SystemExit(
                "error: no T1 found; give --t1, or --labels to project a volume "
                "you already have"
            )
        try:
            result = segment(t1, out_dir, scan_id, home=args.fastsurfer,
                             device=args.device, threads=args.threads,
                             reuse=not args.resegment,
                             progress=lambda m: print(f"# {m}", file=sys.stderr))
        except FastSurferError as exc:
            raise SystemExit(f"error: {exc}")
        label_path = result.labels
        print(f"# labels: {label_path}"
              f"{' (reused)' if result.reused else ''}", file=sys.stderr)
    elif not label_path.is_file():
        raise SystemExit(f"error: label volume not found: {label_path}")

    geom = read_mrsi_geometry(pfile)
    labels = load_label_volume(label_path)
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
