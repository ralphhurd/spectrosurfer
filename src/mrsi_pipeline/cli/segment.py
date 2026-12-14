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
from .help_format import NoHyphenBreak


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        formatter_class=NoHyphenBreak,
        prog="mrsi-segment",
        description="Project a FreeSurfer segmentation onto the MRSI grid.",
    )
    from .. import __version__
    p.add_argument("--version", action="version",
                       version=f"mrsi-segment {__version__}",
                       help="Print the pipeline version and exit.")

    p.add_argument("--labels", type=Path,
                   help="Labelled volume (aparc+aseg.mgz, aseg.mgz, or NIfTI). "
                        "Insula needs a parcellation; aseg alone has only the "
                        "five subcortical structures. Omit to segment the T1 "
                        "here with FastSurfer.")
    p.add_argument("--data-dir", type=Path,
                   help="Study directory; the P-file and scan id are found in it.")
    p.add_argument("--series", type=int,
                   help="Which MRSI series supplies the geometry, when the "
                        "study holds more than one. The projection is onto "
                        "THAT series' grid, so this must match the series you "
                        "reconstruct: a 15x11 cortical grid and a 9x11 "
                        "subcortical one share a study but not a lattice.")
    p.add_argument("--pfile", type=Path, help="P-file (geometry). Overrides discovery.")
    p.add_argument("--zerofill", type=int, default=None, metavar="N",
                   help="Recon grid size the tissue fractions are projected onto "
                        "(default 32). Must match mrsi-recon --zerofill.")
    p.add_argument("--scan-id", help="Auto-detected from --data-dir when omitted.")
    p.add_argument("--out-dir", type=Path,
                   help="Where to write. PASS THE SAME DIRECTORY you give "
                        "mrsi-recon and mrsi-pipeline: that is the output root, "
                        "and a study directory is meant to hold only what came "
                        "off the scanner. Defaults to --data-dir, which still "
                        "works because both trees are searched, but it leaves "
                        "generated files in among the inputs.")
    p.add_argument("--tokens", nargs="+",
                   help="Which tokens to write (default: all known).")
    seg = p.add_argument_group("segmenting the T1 (when --labels is omitted)")
    seg.add_argument("--t1", type=Path, help="T1 DICOM series. Discovered from "
                                             "--data-dir when omitted. Give it "
                                             "the RAW series, never a resliced "
                                             "one.")
    seg.add_argument("--fastsurfer", type=Path,
                     help="FastSurfer checkout. Defaults to $FASTSURFER_HOME, "
                          "else ~/Desktop/FastSurfer. Not vendored, exactly as "
                          "the LCModel binary is not.")
    seg.add_argument("--device", default="cpu",
                     help="cpu (default) or cuda. Metal/mps is NOT a "
                          "supported FastSurfer device, so an Apple GPU does "
                          "not help; ~2 min on CPU either way.")
    seg.add_argument("--threads", type=int, default=0, help="FastSurfer worker threads. 0 = FastSurfer's default.")
    seg.add_argument("--resegment", action="store_true",
                     help="Re-run even if a labelled volume is already "
                          "cached. Segmentation is cached per study, so "
                          "normally a re-run only re-projects.")
    seg.add_argument("--segment-only", action="store_true",
                     help="Segment the T1 and STOP — no projection, no P-file "
                          "needed. Keeps the series-less scan id so the one "
                          "labelled volume is shared by every MRSI series' "
                          "projection (the GUI's Anatomy step). Project each "
                          "series afterwards with --labels pointing at it.")

    p.add_argument("--no-panel-e", action="store_true",
                   help="Skip Figure 2's panel E. It is drawn here for the same "
                        "reason panel C is drawn by the recon: this is the step "
                        "that has the labels.")
    p.add_argument("--sample-mm", type=float, default=1.0,
                   help="Lattice spacing. 1.0 reproduces the received files' "
                        "250 samples per 5x5x10 mm sub-voxel; finer costs time "
                        "and changes the quantisation.")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress the FastSurfer progress milestones printed to "
                        "stderr (the segmentation is otherwise silent for minutes).")
    return p


#: How the run splits when the T1 has to be segmented. Segmentation is minutes
#: and the projection is seconds, so a bar that gave them equal weight would sit
#: at 50 % for the whole job and then jump.
SEGMENT_SHARE = 0.9


def _run_fastsurfer(args, out_dir: Path, scan_id: str, progress):
    """Segment the study's T1 into ``out_dir/<scan_id>_seg`` and return the labels.

    The T1 is the RAW series (never resliced): FreeSurfer conforms internally, so
    a resliced input is interpolated twice. Cached per ``scan_id``; a re-run with
    the same id reuses it.
    """
    import sys

    from ..imaging.discover import detect_exam, discover_exam_inputs
    from ..segmentation.fastsurfer import FastSurferError, segment

    t1 = args.t1
    if t1 is None:
        exam = detect_exam(args.data_dir) if args.data_dir else None
        found = discover_exam_inputs(args.data_dir, exam) if exam else None
        t1 = found.t1 if found else None
    if t1 is None and args.data_dir:
        # a NIfTI-MRS study may carry its T1 as NIfTI (FastSurfer takes it as is)
        from ..io.sources import nifti_t1
        t1 = nifti_t1(Path(args.data_dir))
    if t1 is None:
        raise SystemExit(
            "error: no T1 found; give --t1, or --labels to project a volume "
            "you already have"
        )
    try:
        result = segment(
            t1, out_dir, scan_id, home=args.fastsurfer,
            device=args.device, threads=args.threads,
            reuse=not args.resegment, progress=progress,
        )
    except FastSurferError as exc:
        raise SystemExit(f"error: {exc}")
    print(f"# labels: {result.labels}"
          f"{' (reused)' if result.reused else ''}", file=sys.stderr)
    return result.labels


def main(argv: list[str] | None = None, progress=None) -> int:
    """``progress(fraction, stage)`` is optional; the GUI passes one.

    Without a callback the CLI installs one that prints FastSurfer's milestones to
    stderr, so a command-line run -- and the web GUI's Segment job, which captures
    this subprocess's stderr -- shows "predicting coronal plane (1 of 3)…" instead
    of sitting silent for the minutes FastSurfer takes. ``--quiet`` opts out.
    """
    import sys
    args = build_parser().parse_args(argv)

    if progress is None and not args.quiet:
        def progress(fraction: float, stage: str) -> None:
            print(f"# [{int(round(fraction * 100)):3d}%] {stage}",
                  file=sys.stderr, flush=True)

    def report(fraction: float, stage: str) -> None:
        if progress:
            progress(max(0.0, min(1.0, fraction)), stage)

    from ..imaging.pfile import read_mrsi_geometry
    from ..io.config import (describe_pfiles, detect_scan_id, discover_pfile,
                             mrsi_pfiles, series_of)
    from ..segmentation.project import load_label_volume, project_study

    # Accept any source layout (Flywheel download, scanner export, standard).
    if args.data_dir:
        import sys
        from ..io.sources import resolve_data_dir
        _study, args.data_dir, args.scan_id = resolve_data_dir(
            args.data_dir, args.scan_id)
        if _study.staged:
            print(f"# resolved {_study.layout} source (exam {_study.exam}, "
                  f"label {_study.label}) -> {args.data_dir}", file=sys.stderr)

    if args.segment_only:
        # FastSurfer for the whole study, no projection: the GUI's Anatomy step.
        # 🔑 Keep the BASE (series-less) scan id. A series-suffixed id would give
        # each MRSI series its own FastSurfer cache and re-run the ~2-minute
        # segmentation per series; every series' projection shares this one volume.
        base = args.scan_id or (detect_scan_id(args.data_dir) if args.data_dir else None)
        if not base:
            raise SystemExit("error: could not detect a scan id; pass --scan-id")
        seg_out = args.out_dir or args.data_dir
        if seg_out is None:
            raise SystemExit("error: give --out-dir (or --data-dir)")
        _run_fastsurfer(args, seg_out, base,
                        progress=lambda f, stage: report(f, stage))
        report(1.0, "done")
        return 0

    pfile = args.pfile
    if pfile is None:
        if not args.data_dir:
            raise SystemExit("error: give --pfile, or --data-dir to discover one")
        pfile = discover_pfile(args.data_dir, series=args.series)
        if pfile is None:
            raise SystemExit(f"error: no P-file found under {args.data_dir}")

    scan_id = args.scan_id or (detect_scan_id(args.data_dir) if args.data_dir else None)
    if not scan_id:
        raise SystemExit("error: could not detect a scan id; pass --scan-id")

    # 🔑 Same suffix rule as mrsi-recon, and it MUST match: the region files are
    # projected onto one series' grid, so <scan>_8_percentages_*.txt belongs to
    # series 8 and nothing else. Without this a cortical 15x11 segmentation
    # would overwrite the subcortical 9x11 one under the same name.
    others = [q for q in mrsi_pfiles(args.data_dir) if q != pfile] if args.data_dir else []
    if others and args.scan_id is None and not scan_id.endswith(f"_{series_of(pfile)}"):
        scan_id = f"{scan_id}_{series_of(pfile)}"
    if others:
        print(f"# MRSI series {series_of(pfile)} -> scan id {scan_id}"
              f"  (also present: series {describe_pfiles(others)})",
              file=sys.stderr)

    out_dir = args.out_dir or args.data_dir
    if out_dir is None:
        raise SystemExit("error: give --out-dir (or --data-dir)")

    label_path = args.labels
    if label_path is None:
        # No volume given: segment the T1 here, which is what makes a study
        # self-contained. Cached, so a re-run only re-projects. The bar's last
        # tenth is the projection, so FastSurfer owns the first SEGMENT_SHARE.
        label_path = _run_fastsurfer(
            args, out_dir, scan_id,
            progress=lambda f, stage: report(f * SEGMENT_SHARE, stage))
    elif not label_path.is_file():
        raise SystemExit(f"error: label volume not found: {label_path}")

    geom = read_mrsi_geometry(pfile, args.zerofill)
    labels = load_label_volume(label_path)
    figure_labels = labels            # panel E shows the segmentation as FastSurfer made it
    # Sulcal CSF is unlabelled (0) in FastSurfer; the brain mask beside the
    # labels tells it apart from outside the head, for the csf token.
    mask_path = label_path.parent / "mask.mgz"
    if mask_path.is_file():
        from ..segmentation.project import mark_sulcal_csf
        labels, n_csf = mark_sulcal_csf(labels, load_label_volume(mask_path))
        print(f"# csf: {n_csf} unlabelled in-mask voxels counted as CSF ({mask_path.name})",
              file=sys.stderr)
    else:
        print(f"# csf: no {mask_path.name} beside the labels; csf counts labelled "
              f"ventricles/CSF only (sulcal CSF is unlabelled)", file=sys.stderr)
    # Hand-drawn ROIs (<out>/<base>_seg/manual_roi.nii.gz) override the FastSurfer
    # labels in their voxels -- for the fractions and for panel E -- and each named
    # ROI becomes a token (roi_<name>) of its own.
    from ..segmentation.manual_roi import effective_labels
    from ..segmentation.project import default_label_sets
    labels, roi = effective_labels(labels, out_dir, scan_id,
                                   log=lambda m: print(m, file=sys.stderr))
    label_sets = default_label_sets()
    if roi is not None:
        figure_labels, _ = effective_labels(figure_labels, out_dir, scan_id)
        label_sets.update(roi.label_sets())
    n_cols, n_rows = geom.analyzed_shape()
    vx, vy = geom.voxel_size
    n = int(round(vx / args.sample_mm)) * int(round(vy / args.sample_mm)) \
        * int(round(geom.slice_thickness / args.sample_mm))
    print(f"# grid {n_cols}x{n_rows} = {n_cols * n_rows} sub-voxels of "
          f"{vx:.2f} x {vy:.2f} x {geom.slice_thickness:.2f} mm, "
          f"{n} samples each (1/{n} quantisation)", file=sys.stderr)

    # When a volume was given there was no segmentation stage, so the projection
    # owns the whole bar rather than its last tenth.
    base = SEGMENT_SHARE if args.labels is None else 0.0
    written = project_study(
        labels, geom, out_dir, scan_id, tokens=args.tokens,
        label_sets=label_sets, sample_mm=args.sample_mm,
        progress=lambda f, stage: report(base + (1.0 - base) * f, stage),
    )
    for token, path in written.items():
        print(f"wrote {path}", file=sys.stderr)

    if not args.no_panel_e:
        report(0.99, "drawing panel E")
        _render_panel_e(args, figure_labels, geom, out_dir, scan_id)
    report(1.0, "done")
    return 0


def _panel_e_reference(args, t1_dir, out_dir: Path, scan_id: str):
    """Panel E's underlay: the study's reference image (``imaging.reference``,
    chosen on the GUI Anatomy tab), else the T1. The labels are FastSurfer's on the
    T1 either way; only the grayscale under them changes."""
    from ..imaging.reference import check_frame, display_clip, read_reference, resolve

    choice = read_reference(out_dir, scan_id)
    if choice is None or not args.data_dir:
        return t1_dir, None
    from ..imaging.discover import detect_exam, discover_exam_inputs

    exam = detect_exam(args.data_dir)
    ex = discover_exam_inputs(args.data_dir, exam) if exam else None
    ref = resolve(ex, choice) if ex is not None else None
    if ref is None:
        print(f"# panel E: reference image {choice.label} not in this exam; drawn on the T1",
              file=sys.stderr)
        return t1_dir, None
    check_frame(t1_dir, ref)
    return ref, display_clip(ex, ref)


def _render_panel_e(args, labels, geom, out_dir: Path, scan_id: str) -> None:
    """Figure 2's panel E, into the study's figures directory.

    Drawn here for the same reason panel C is drawn by the recon: this is the
    step that has the labelled volume. Producing it only from the imaging tab
    would mean the check that the anatomy being counted is where the spectra are
    sampled exists only if someone thinks to go and look — and it is precisely
    the projection just written that it checks.

    Best-effort: a missing matplotlib, or no T1 to draw on, must not fail a
    projection that succeeded. The ``.txt`` files are the deliverable; the figure
    is the evidence for them.
    """
    from ..imaging.discover import detect_exam, discover_exam_inputs
    from ..imaging.render import figures_dir

    t1_dir = args.t1
    if t1_dir is None and args.data_dir:
        exam = detect_exam(args.data_dir)
        found = discover_exam_inputs(args.data_dir, exam) if exam else None
        t1_dir = found.t1 if found else None
    if t1_dir is None:
        print("# panel E skipped: no T1 series found", file=sys.stderr)
        return

    exam = detect_exam(args.data_dir) if args.data_dir else None
    try:
        import matplotlib
        matplotlib.use("Agg")

        from ..imaging.figures import render_panel_E
        from ..imaging.reference import load_reference_volume

        ref_dir, clip = _panel_e_reference(args, t1_dir, out_dir, scan_id)
        fig, _ = render_panel_E(load_reference_volume(ref_dir), labels, geom,
                                home=args.fastsurfer, clip=clip)
    except Exception as exc:  # matplotlib absent, unreadable T1, missing LUT
        print(f"# panel E skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return

    figs = figures_dir(out_dir, exam, scan_id)
    figs.mkdir(parents=True, exist_ok=True)
    out = figs / f"{exam or scan_id}_panelE.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}", file=sys.stderr)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
