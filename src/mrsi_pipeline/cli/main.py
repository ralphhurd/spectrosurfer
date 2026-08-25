"""Command-line entry point for the MRSI segmentation–LCModel pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..io.config import DEFAULT_CSV_SUFFIX, Gates, PipelineConfig
from ..io.config_file import load_config_file
from ..pipeline import run_pipeline
from ..qc.report import scan_summary
from ..reporting.writer import results_to_string, write_results
from .help_format import NoHyphenBreak

__all__ = ["build_parser", "config_from_args", "load_config_file", "main"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        formatter_class=NoHyphenBreak,
        prog="mrsi-pipeline",
        description="Join tissue segmentation to LCModel fits into per-ROI "
        "metabolite summaries.",
    )
    from .. import __version__
    p.add_argument("--version", action="version",
                       version=f"mrsi-pipeline {__version__}",
                       help="Print the pipeline version and exit.")

    p.add_argument(
        "--config",
        type=Path,
        help="TOML config file; explicit flags override its values.",
    )
    src = p.add_argument_group("inputs")
    src.add_argument("--data-dir", type=Path, help="Directory holding the scan files.")
    src.add_argument("--scan-id", help="Scan id prefix, e.g. 'testcsi53'. "
                     "Auto-detected from --data-dir when omitted.")
    src.add_argument(
        "--csv-suffix",
        default=DEFAULT_CSV_SUFFIX,
        help="Suffix appended to scan-id for the LCModel CSV "
        f"(default: {DEFAULT_CSV_SUFFIX}; the legacy _r_subcort_fixed.csv is "
        "picked up automatically if that's what's present).",
    )

    sel = p.add_argument_group("selection")
    sel.add_argument(
        "--metabolite-set",
        choices=["core", "alt", "all"],
        default="core",
        help="core = NAA, Gln, Glu, GPC+Pch, MYO. A core name the CSV does "
             "not have is dropped with a warning; an alt name that is "
             "missing is an error.",
    )
    sel.add_argument(
        "--alt-metabolites",
        nargs="+",
        default=[],
        help="Metabolite names when --metabolite-set alt.",
    )
    sel.add_argument(
        "--structures",
        nargs="+",
        default=None,
        metavar="TOKEN",
        help="Restrict to these region tokens, e.g. put caud (default: all "
        "discovered <scan>_percentages_<token>.txt files).",
    )

    sel.add_argument("--interp-factor", type=float, default=None,
                     help="Recon sub-voxels per acquired voxel, per axis "
                     "(zerofill/matrix, e.g. 32/16=2). Enables the estimated "
                     "snr_roi_effective column when the CSV carries SNR; without it "
                     "that column is left blank rather than assuming a full sqrt(N).")

    g = p.add_argument_group("gates")
    g.add_argument("--tissue-threshold", type=float, default=0.1,
                   help="Minimum tissue fraction for a sub-voxel to count.")
    g.add_argument("--metab-crlb", type=float, default=None,
                   help="CRLB limit on the metabolite under study. OFF by default: it selects on the value, not the quality (rho(ratio,%%SD) -0.5 to -0.9; kept sub-voxels average 94-205%% higher than rejected ones). Give a number, e.g. 30, to reproduce prior work.")
    g.add_argument("--denom-crlb", type=float, default=10.0,
                   help="%%SD limit on the denominator, Cre+PCr.")
    g.add_argument("--gm-gate", action="store_true", help="Enable gm/(gm+wm) gate.")
    g.add_argument("--gm-min", type=float, default=0.5,
                   help="gm/(gm+wm) floor, used with --gm-gate.")

    out = p.add_argument_group("output")
    out.add_argument("--out", type=Path, help="Write results to this .csv or .json.")
    out.add_argument("--out-dir", type=Path,
                     help="Write an auto-named results file into this directory: "
                     "<scan_id>_<metabolites>_results.csv. Handy for batching; "
                     "--out overrides it. Also SEARCHED FIRST for the LCModel "
                     "CSV and the segmentation .txt files, so a study that was "
                     "reconstructed and segmented into this directory needs "
                     "nothing copied back into --data-dir.")
    return p


def resolve_scan_id(args: argparse.Namespace) -> str | None:
    """The given --scan-id, else one detected from the data directory."""
    if args.scan_id:
        return args.scan_id
    if args.data_dir:
        from ..io.config import detect_scan_id
        return detect_scan_id(args.data_dir)
    return None


def metabolite_label(args: argparse.Namespace, metabolites: list[str]) -> str:
    """Filename tag for the exported metabolites ('core', 'all', or the alt names)."""
    if args.metabolite_set == "alt" and metabolites:
        return "-".join(m.replace("/", "_") for m in metabolites)[:60]
    return args.metabolite_set


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    if not args.data_dir:
        raise SystemExit("error: --data-dir is required")
    args.scan_id = resolve_scan_id(args)
    if not args.scan_id:
        raise SystemExit(
            f"error: could not detect a scan id in {args.data_dir}; pass --scan-id"
        )
    gates = Gates(
        tissue_threshold=args.tissue_threshold,
        metab_crlb_limit=args.metab_crlb,
        denom_crlb_limit=args.denom_crlb,
        gm_gate_enabled=args.gm_gate,
        gm_min=args.gm_min,
    )
    return PipelineConfig.from_scan_dir(
        args.data_dir,
        args.scan_id,
        # The recon writes its CSV and its tissue fractions into --out-dir, so
        # that is where a self-contained study's analysable products live. The
        # study directory holds only what came off the scanner.
        generated_dir=args.out_dir,
        csv_suffix=args.csv_suffix,
        structures=args.structures,
        metabolite_set=args.metabolite_set,
        alt_metabolites=args.alt_metabolites,
        gates=gates,
        interp_factor=args.interp_factor,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config:
        # Fold the file in as defaults, then reparse so explicit flags still win.
        try:
            overrides = load_config_file(args.config)
        except ValueError as exc:
            parser.error(str(exc))
        parser.set_defaults(**overrides)
        args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        result = run_pipeline(config)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = scan_summary(result)
    print(f"# {args.scan_id}: grid {summary['grid']} "
          f"({summary['n_subvoxels']} sub-voxels), "
          f"{summary['n_structures']} structures, "
          f"{summary['n_metabolites']} metabolites", file=sys.stderr)
    if result.interp_factor is not None:
        origin = {"pfile": "auto from pfile", "manual": "manual"}.get(
            result.interp_factor_source, result.interp_factor_source)
        print(f"# interp factor {result.interp_factor:.4g} ({origin}) "
              f"-> snr_roi_effective enabled", file=sys.stderr)
    else:
        print("# interp factor unknown (no pfile, none given) "
              "-> snr_roi_effective blank", file=sys.stderr)
    print(results_to_string(result.results))

    # --out-dir auto-names per study, so a batch loop needs no bookkeeping.
    out_path = args.out
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{args.scan_id}_{metabolite_label(args, result.metabolites)}"
        out_path = out_path or args.out_dir / f"{stem}_results.csv"

    if out_path:
        write_results(result.results, out_path)
        print(f"wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
