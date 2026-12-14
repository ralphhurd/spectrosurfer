"""`mrsi-figures`: assemble AC/DC proposal Figure 2 — panels A, B, C, D.

Inputs are limited to the isotropic T1 (DICOM), one HOS phase map (DICOM), and
the GE P-file — all MRSI geometry is derived from the P-file header.

**Panel C is collected, not rendered.** The spectral array needs FIDs and a fit,
so ``mrsi-recon`` produces it; this tool copies it in so that all four panels of
the figure end up in one directory instead of three of them here and the fourth
at the root of the output tree. Run the recon first and panel C appears; run it
after, or not at all, and the other three are unaffected.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from ..cli.help_format import NoHyphenBreak


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        formatter_class=NoHyphenBreak,
        prog="mrsi-figures",
        description="Render Figure-2 panels A/B/D and per-voxel phase stats.",
    )
    from .. import __version__
    p.add_argument("--version", action="version",
                       version=f"mrsi-figures {__version__}",
                       help="Print the pipeline version and exit.")

    p.add_argument("--data-dir", type=Path, help="Exam directory to auto-discover inputs in.")
    p.add_argument("--exam", help="Exam number (e.g. 32599) used to find subdirectories. "
                   "Auto-detected from --data-dir when omitted.")
    p.add_argument("--series", type=int,
                   help="Which MRSI series the panels describe, when the study "
                        "holds more than one. Panels A/B/D/E are drawn from "
                        "the P-file's PRESCRIPTION, so the wrong series draws "
                        "the wrong box and the wrong grid on the right brain. "
                        "Panel C is copied from the recon and is unaffected, "
                        "which is exactly why the mismatch is easy to miss.")
    p.add_argument("--pfile", type=Path, help="GE P-file (geometry). Overrides discovery.")
    p.add_argument("--zerofill", type=int, default=None, metavar="N",
                   help="Recon grid the panels draw. Default: the fit's own (its "
                        "recon manifest), else 32.")
    p.add_argument("--t1", type=Path, help="T1 DICOM series directory. Overrides discovery.")
    p.add_argument("--reference-series", type=Path, metavar="DIR",
                   help="Draw the panels on this DICOM series instead of the T1 (e.g. a T2 "
                        "or FLAIR of the same exam; aligned by scanner coordinates, no "
                        "registration). Default: the study's <scan>_seg/reference.json "
                        "(set on the GUI Anatomy tab), else the T1.")
    p.add_argument("--phase", type=Path, help="HOS phase-map DICOM series (for B + "
                        "stats). Several maps are NOT equivalent: a coarse one "
                        "is a shim input. The FINEST is chosen, not the "
                        "latest, and the run prints which.")
    p.add_argument("--out-dir", required=True, type=Path,
                   help="Where the panels and phase stats are written.")

    p.add_argument("--fov-oblique", type=float, default=100.0,
                   help="Panel D minimum FOV (mm); grown automatically to fit the box.")
    p.add_argument("--fov-ortho", type=float, default=200.0, help="Panels A/B FOV (mm).")
    p.add_argument("--px", type=int, default=400,
                   help="Panel size in pixels.")

    g = p.add_argument_group("grayscale window/level")
    g.add_argument("--t1-window", type=float,
                   help="Greyscale window for the T1.")
    g.add_argument("--t1-level", type=float,
                   help="Greyscale level for the T1.")
    g.add_argument("--t1-clip", type=float, nargs=2, metavar=("LO", "HI"),
                   help="Percentiles for the T1 window, e.g. 1 99.")
    p.add_argument("--phase-range", type=float, default=219.0, help="±Hz for the LUT.")
    p.add_argument("--mask-frac", type=float, default=0.08,
                   help="Brain-mask threshold as a fraction of the magnitude's 95th "
                   "percentile (masks out-of-brain phase). 0 disables.")

    p.add_argument("--ab-plane", choices=["oblique", "axial"], default="oblique",
                   help="Second view in panels A/B: the prescribed MRSI plane (default) "
                   "or the native axial.")
    p.add_argument("--no-subvoxels", action="store_true", help="Hide the 81 sub-voxel outlines in D.")
    p.add_argument("--macro", action="store_true",
                   help="Draw the colour-coded 3x3 macro boxes in D (off by default, as in the imaging tab).")
    p.add_argument("--export-editable", action="store_true",
                   help="Also write TIFF planes + ImageJ RoiSet.zip + JSON overlays.")

    e = p.add_argument_group("panel E (the segmentation zoom)")
    e.add_argument("--labels", type=Path,
                   help="Segmentation volume for panel E. Found automatically in "
                        "--out-dir when mrsi-segment has run there.")
    e.add_argument("--fov-seg", type=float, default=90.0,
                   help="Panel E minimum FOV (mm); grown automatically to fit the box.")
    e.add_argument("--no-panel-e", action="store_true",
                   help="Skip panel E. It is drawn by mrsi-segment, "
                        "which is the step that has the labels.")
    e.add_argument("--no-panel-ce", action="store_true",
                   help="Skip panel C+E (the per-voxel spectra drawn over the "
                        "segmentation). Needs the labels and reconstructs the "
                        "P-file for the spectra (no LCModel).")

    c = p.add_argument_group("panel C (the spectral array)")
    c.add_argument("--panel-c", type=Path,
                   help="The recon's <scan>_panelC_spectra.png, copied in beside "
                        "A/B/D/E. Found automatically in --out-dir when "
                        "omitted; the recon now writes it straight into "
                        "<exam>_figures/.")
    c.add_argument("--scan-id",
                   help="Scan id used to pick this study's panel C out of a shared "
                        "--out-dir. Auto-detected from --data-dir when omitted, so "
                        "a batch loop needs no extra flag.")
    c.add_argument("--no-panel-c", action="store_true",
                   help="Do not collect panel C even if one is present.")
    return p


def _panel_scan_id(args, pfile) -> str | None:
    """The scan id the panels are named by: ``--scan-id``, else the study's id
    with this P-file's series appended when the study has several MRSI series
    (the recon's ``<base>_<series>`` naming), so each series keeps its own A/B/D/E."""
    if args.scan_id:
        return args.scan_id
    if not args.data_dir:
        return None
    from ..io.config import detect_scan_id, mrsi_pfiles, series_of
    base = detect_scan_id(args.data_dir)
    if base and len(mrsi_pfiles(args.data_dir)) > 1 and pfile is not None:
        return f"{base}_{series_of(pfile)}"
    return base


class _KeepExisting(Exception):
    """Internal: a recon-written panel CE is already in place."""


def _resolve_inputs(args):
    """Return (pfile, t1_dir, phase_dir) from explicit paths or exam discovery.

    ``--exam`` is auto-detected from ``--data-dir`` when omitted, so a batch loop
    can just point at each study folder.
    """
    if args.data_dir and not args.exam:
        from .discover import detect_exam
        args.exam = detect_exam(args.data_dir)
        if not args.exam:
            raise SystemExit(
                f"error: could not detect an exam number in {args.data_dir}; pass --exam"
            )
    if args.data_dir and args.exam:
        from .discover import discover_exam_inputs
        ex = discover_exam_inputs(args.data_dir, args.exam)
        pfile = args.pfile
        if pfile is None and getattr(args, "series", None) is not None:
            from ..io.config import discover_pfile

            pfile = discover_pfile(args.data_dir, series=args.series)
        if pfile is None:
            pfile = ex.pfile
        # ⚠️ Announce it, like the phase map. A study with four MRSI series
        # silently drew panels for the lowest-numbered one while panel C came
        # from whichever series was actually reconstructed.
        from ..io.config import mrsi_pfiles, series_of

        others = [q for q in mrsi_pfiles(args.data_dir) if q != pfile]
        if others and pfile is not None:
            print(f"# panels drawn for MRSI series {series_of(pfile)} "
                  f"({pfile.parent.name}); also present: "
                  f"{', '.join(str(series_of(q)) for q in others)}",
                  file=sys.stderr)
        t1 = args.t1 or ex.t1
        from .discover import phase_for
        # The map that goes with THIS MRSI: the last shim iteration before it.
        phase = args.phase or phase_for(ex, pfile)
        if not (pfile and t1):
            raise SystemExit(
                f"error: could not find inputs for exam {args.exam} in {args.data_dir} "
                f"(missing {ex.missing()}); pass --pfile/--t1/--phase explicitly"
            )
        # ⚠️ Say which phase map was chosen when there is more than one. The GUI
        # offers a dropdown; on the command line an unannounced pick is how a
        # study gets rendered from a coarse shim-optimisation map without anyone
        # noticing. --phase overrides.
        if not args.phase and len(ex.phase_candidates) > 1:
            chosen = next((c for c in ex.phase_candidates if c.path == phase), None)
            print(f"# phase map: {chosen.label if chosen else phase.name} "
                  f"(last of {len(ex.phase_candidates)} acquired before this MRSI; "
                  f"--phase to override)", file=sys.stderr)
            for c in ex.phase_candidates:
                if c.path != phase:
                    print(f"#      also: {c.label}", file=sys.stderr)
        return pfile, t1, phase
    if not (args.pfile and args.t1):
        raise SystemExit("error: give --data-dir + --exam, or --pfile + --t1 (+ --phase)")
    return args.pfile, args.t1, args.phase


def _reference_series(args, t1_dir):
    """``(series to draw on, grayscale clip)``: ``--reference-series``, else the
    study's reference.json (:mod:`.reference`), else the T1 (clip None = auto)."""
    from .reference import NON_T1_CLIP, check_frame, display_clip, read_reference, resolve

    if args.reference_series:
        ref = Path(args.reference_series)
        if t1_dir is not None and ref == Path(t1_dir):
            return t1_dir, None
        check_frame(t1_dir, ref)
        print(f"# reference image: {ref.name} (--reference-series)", file=sys.stderr)
        return ref, NON_T1_CLIP
    if not args.data_dir:
        return t1_dir, None
    from ..io.config import detect_scan_id

    choice = read_reference(args.out_dir, args.scan_id or detect_scan_id(args.data_dir))
    if choice is None:
        return t1_dir, None
    from .discover import detect_exam, discover_exam_inputs

    ex = discover_exam_inputs(args.data_dir, args.exam or detect_exam(args.data_dir))
    ref = resolve(ex, choice)
    if ref is None:
        print(f"# reference image {choice.label} not found in this exam; drawing on the T1",
              file=sys.stderr)
        return t1_dir, None
    check_frame(t1_dir, ref)
    print(f"# reference image: {choice.label} (study reference.json; "
          "--reference-series to override)", file=sys.stderr)
    return ref, display_clip(ex, ref)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")

    from .dicom import load_b0map
    from .pfile import read_mrsi_geometry
    from .render import RenderOptions, find_panel_c, generate_figures, save_all

    pfile, t1_dir, phase_dir = _resolve_inputs(args)
    from ..io.sources import manifest_zerofill
    zerofill = args.zerofill or manifest_zerofill(args.out_dir, _panel_scan_id(args, pfile))
    geom = read_mrsi_geometry(pfile, zerofill)
    ref_dir, ref_clip = _reference_series(args, t1_dir)
    from .reference import load_reference_volume

    t1 = load_reference_volume(ref_dir)
    phase, magnitude = load_b0map(phase_dir) if phase_dir else (None, None)
    if args.mask_frac <= 0:
        magnitude = None

    labels = None
    if not args.no_panel_e:
        lab_path = args.labels
        if lab_path is None and args.scan_id:
            cached = (args.out_dir / f"{args.scan_id}_seg" / args.scan_id
                      / "mri" / "aparc.DKTatlas+aseg.deep.mgz")
            lab_path = cached if cached.is_file() else None
        if lab_path is not None:
            from ..segmentation.project import load_label_volume
            labels = load_label_volume(lab_path)
            if args.scan_id:
                from ..segmentation.manual_roi import effective_labels
                labels, _ = effective_labels(labels, args.out_dir, args.scan_id,
                                             log=lambda m: print(m, file=sys.stderr))

    opts = RenderOptions(
        fov_oblique=args.fov_oblique, fov_ortho=args.fov_ortho, px=args.px,
        t1_window=args.t1_window, t1_level=args.t1_level,
        t1_clip=tuple(args.t1_clip) if args.t1_clip else ref_clip,
        phase_range=args.phase_range, mask_frac=args.mask_frac,
        show_subvoxels=not args.no_subvoxels, show_macro=args.macro, ab_plane=args.ab_plane,
        fov_seg=args.fov_seg,
    )
    result = generate_figures(geom, t1, phase, magnitude, opts, labels=labels)

    panel_c = None
    if not args.no_panel_c:
        if not args.scan_id and args.data_dir:
            # A batch writes every study into one --out-dir, so the scan id is
            # what keeps this study's spectra from being filed under another's.
            # It is derivable from the study folder, so do not make the user
            # pass it; mrsi-pipeline detects it the same way.
            from ..io.config import detect_scan_id
            args.scan_id = detect_scan_id(args.data_dir)
        panel_c = args.panel_c or find_panel_c(args.out_dir, args.scan_id, args.exam)
        if args.panel_c and not Path(args.panel_c).is_file():
            raise SystemExit(f"error: --panel-c {args.panel_c} does not exist")

    written = save_all(result, args.out_dir, geom, export_editable=args.export_editable,
                       show_subvoxels=not args.no_subvoxels, exam=args.exam,
                       panel_c=panel_c, scan_id=_panel_scan_id(args, pfile))
    for p in written:
        print(f"wrote {p}", file=sys.stderr)

    # Panel C+E: this acquisition's spectra drawn over the segmentation. Needs the
    # labels (like panel E) and the FIDs, reconstructed here from the P-file — the
    # same real-part-after-phasing data panel C shows (cheap; no LCModel). Best
    # effort, like panel E: a failure must not lose the panels that succeeded.
    if labels is not None and not args.no_panel_ce:
        from ..io.config import detect_scan_id
        from .render import find_panel_ce
        scan_id = (args.scan_id or (detect_scan_id(args.data_dir) if args.data_dir else None)
                   or args.exam or "scan")
        existing = find_panel_ce(args.out_dir, scan_id, args.exam)
        try:
            if existing is not None:
                # The recon writes CE from the FIDs it actually fitted (ECC, water
                # removal); a plain re-reconstruction here must not replace it.
                print(f"# panel C+E: keeping the recon's {existing}", file=sys.stderr)
                raise _KeepExisting
            from ..recon.recon import reconstruct
            from .render import figures_dir, render_panel_ce

            res = reconstruct(pfile, zerofill=geom.zerofill)
            fig = render_panel_ce(t1, labels, geom, res.fids(), res.label_grid(),
                                  sw=res.layout.spectral_width, hzppm=res.hzppm,
                                  clip=opts.t1_clip)
            out_ce = figures_dir(args.out_dir, args.exam, scan_id) / f"{scan_id}_panelCE.png"
            out_ce.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_ce, dpi=150)
            import matplotlib.pyplot as plt
            plt.close(fig)
            print(f"wrote {out_ce}", file=sys.stderr)
        except _KeepExisting:
            pass
        except Exception as exc:  # noqa: BLE001 - best effort, never fail the run
            print(f"# panel C+E skipped: {type(exc).__name__}: {exc}", file=sys.stderr)

    if phase is None:
        print("no phase map: skipped panel B and phase_stats.csv", file=sys.stderr)
    if labels is None and not args.no_panel_e:
        print("no segmentation found: skipped panel E — run mrsi-segment into "
              "the same --out-dir", file=sys.stderr)
    if panel_c is None and not args.no_panel_c:
        print("no panel C found: run mrsi-recon into the same --out-dir to include "
              "the spectral array", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
