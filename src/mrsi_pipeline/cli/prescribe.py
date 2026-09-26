"""``mrsi-prescribe``: where to put the 10 mm MRSI slab to maximise the ACC.

Run at the console once the session's T1 has been pulled to the laptop::

    mrsi-prescribe --t1 ~/Desktop/incoming/T1w_1mm --out-dir ~/Desktop/rx

It segments the T1 (FastSurfer, ~3 min on CPU; cached, so a re-run is instant),
applies the ACC slab rule (:mod:`mrsi_pipeline.segmentation.prescribe`) and writes
``<scan>_prescription.png`` -- the midline sagittal T1 with the slab drawn on, to
copy onto the sagittal localizer -- plus ``<scan>_prescription.json`` with the
numbers. ``--labels`` skips segmentation for a volume you already have. See
``docs/prescribe.md``.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

from .help_format import NoHyphenBreak


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        formatter_class=NoHyphenBreak, prog="mrsi-prescribe",
        description="Prescribe the 10 mm MRSI slab that maximises the anterior "
                    "cingulate, drawn on the subject's own T1.")
    from .. import __version__
    p.add_argument("--version", action="version", version=f"mrsi-prescribe {__version__}",
                   help="Print the pipeline version and exit.")
    src = p.add_argument_group("input (give one)")
    src.add_argument("--t1", type=Path,
                     help="T1 DICOM series: a folder of DICOMs, or a .zip of one "
                          "(e.g. a scanner/Flywheel export). Give the RAW series.")
    src.add_argument("--data-dir", type=Path,
                     help="A study directory (any layout the pipeline reads); the T1 "
                          "is found in it.")
    src.add_argument("--labels", type=Path,
                     help="An existing FastSurfer label volume "
                          "(aparc.DKTatlas+aseg.deep.mgz); skips segmentation. Its "
                          "orig.mgz, if beside it, is used as the picture.")
    p.add_argument("--out-dir", type=Path, default=Path.cwd(),
                   help="Where to write the PNG/JSON and cache the segmentation "
                        "(default: current directory).")
    p.add_argument("--scan-id", help="Name for the outputs (default: from the input's "
                                     "folder or file name).")
    p.add_argument("--template-pfile", type=Path,
                   help="Take FOV, matrix, zero-fill and PRESS size from a previous "
                        "P-file of the protocol instead of the built-in defaults "
                        "(160 mm, 16x16 -> 32, 78x59x10 mm).")
    p.add_argument("--anterior", choices=("left", "right"), default="left",
                   help="Which side anterior is drawn on the sagittal, to match the "
                        "console (default: left).")
    p.add_argument("--fastsurfer", type=Path,
                   help="FastSurfer checkout (default $FASTSURFER_HOME, else "
                        "~/Desktop/FastSurfer).")
    p.add_argument("--device", default="cpu", help="cpu (default) or cuda.")
    p.add_argument("--quiet", action="store_true", help="No FastSurfer progress lines.")
    return p


def _dicom_dir(root: Path) -> Path:
    """The folder that actually holds the DICOM files under ``root``.

    ``load_dicom_series`` reads one folder, not a tree; an extracted export
    usually nests the series one or two levels down.
    """
    best, count = root, 0
    for d in [root, *[p for p in root.rglob("*") if p.is_dir()]]:
        n = sum(1 for f in d.iterdir() if f.is_file() and not f.name.startswith("."))
        if n > count:
            best, count = d, n
    return best


def _resolve_t1(args, tmp: Path) -> tuple[Path, str]:
    """``(t1_dicom_dir, default_scan_id)`` from --t1 or --data-dir."""
    if args.t1 is not None:
        t1 = args.t1.expanduser()
        if not t1.exists():
            raise SystemExit(f"error: {t1} does not exist")
        if t1.suffix == ".zip":
            with zipfile.ZipFile(t1) as z:
                z.extractall(tmp / "t1")
            name = t1.name[: -len(".zip")].removesuffix(".dicom")
            return _dicom_dir(tmp / "t1"), name
        return _dicom_dir(t1), t1.name
    from ..imaging.discover import detect_exam, discover_exam_inputs
    from ..io.sources import resolve_data_dir
    study, staged, scan_id = resolve_data_dir(args.data_dir.expanduser())
    exam = detect_exam(staged)
    found = discover_exam_inputs(staged, exam) if exam else None
    if found is None or found.t1 is None:
        raise SystemExit(f"error: no T1 found in {args.data_dir}; give --t1")
    return Path(found.t1), scan_id or args.data_dir.name


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    given = [a for a in (args.t1, args.data_dir, args.labels) if a is not None]
    if len(given) != 1:
        raise SystemExit("error: give exactly one of --t1, --data-dir, --labels")

    from ..imaging.pfile import read_mrsi_geometry
    from ..imaging.prescribe_figure import render_prescription
    from ..segmentation.prescribe import PrescriptionError, console_coords, prescribe
    from ..segmentation.project import load_label_volume

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        if args.labels is not None:
            labels_path = args.labels.expanduser()
            if not labels_path.is_file():
                raise SystemExit(f"error: {labels_path} not found")
            scan_id = args.scan_id or (labels_path.parents[1].name
                                       if labels_path.parent.name == "mri" else labels_path.stem)
        else:
            from ..segmentation.fastsurfer import FastSurferError, segment
            t1_dir, default_id = _resolve_t1(args, Path(tmp))
            scan_id = args.scan_id or default_id

            def progress(fraction: float, stage: str) -> None:
                if not args.quiet:
                    print(f"# [{int(round(fraction * 100)):3d}%] {stage}", file=sys.stderr,
                          flush=True)
            try:
                result = segment(t1_dir, out_dir, scan_id, home=args.fastsurfer,
                                 device=args.device, reuse=True, progress=progress)
            except FastSurferError as exc:
                raise SystemExit(f"error: {exc}")
            labels_path = Path(result.labels)
            print(f"# labels: {labels_path}{' (reused)' if result.reused else ''}",
                  file=sys.stderr)

    labels = load_label_volume(labels_path)
    orig = labels_path.parent / "orig.mgz"
    if not orig.is_file():
        raise SystemExit(f"error: {orig} not found (the picture is drawn on FastSurfer's "
                         "conformed T1, which sits beside the labels)")
    t1 = load_label_volume(orig)
    template = read_mrsi_geometry(args.template_pfile) if args.template_pfile else None

    try:
        rx = prescribe(labels, template)
    except PrescriptionError as exc:
        raise SystemExit(f"error: {exc}")

    png = render_prescription(t1, labels, rx, out_dir / f"{scan_id}_prescription.png",
                              anterior=args.anterior,
                              title=f"{scan_id}: ACC slab prescription")
    record = {"scan_id": scan_id, "labels": str(labels_path), **rx.to_json()}
    js = out_dir / f"{scan_id}_prescription.json"
    js.write_text(json.dumps(record, indent=2) + "\n")

    print(f"wrote {png}", file=sys.stderr)
    print(f"wrote {js}", file=sys.stderr)
    print(f"tilt {rx.tilt_deg:+.1f} deg from axial (anterior end "
          f"{'down' if rx.tilt_deg < 0 else 'up'}); slab centre {console_coords(rx.center)}")
    print(f"expected acc N_eff {rx.qc.acc_eff:.1f} (flat slab at the same centre "
          f"{rx.qc_flat.acc_eff:.1f}); wm75 {rx.qc.wm75_eff:.0f}")
    for w in rx.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
