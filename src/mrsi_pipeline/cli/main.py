"""Command-line entry point for the MRSI segmentation–LCModel pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..io.config import DEFAULT_CSV_SUFFIX, Gates, PipelineConfig
from ..io.config_file import load_config_file
from ..pipeline import run_pipeline
from ..qc.report import qc_frame, scan_summary
from ..reporting.writer import results_to_string, write_results

__all__ = ["build_parser", "config_from_args", "load_config_file", "main"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mrsi-pipeline",
        description="Join tissue segmentation to LCModel fits into per-ROI "
        "metabolite summaries.",
    )
    p.add_argument(
        "--config",
        type=Path,
        help="TOML config file; explicit flags override its values.",
    )
    src = p.add_argument_group("inputs")
    src.add_argument("--data-dir", type=Path, help="Directory holding the scan files.")
    src.add_argument("--scan-id", help="Scan id prefix, e.g. 'testcsi53'.")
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

    g = p.add_argument_group("gates")
    g.add_argument("--tissue-threshold", type=float, default=0.1)
    g.add_argument("--metab-crlb", type=float, default=30.0)
    g.add_argument("--denom-crlb", type=float, default=7.0)
    g.add_argument("--gm-gate", action="store_true", help="Enable gm/(gm+wm) gate.")
    g.add_argument("--gm-min", type=float, default=0.5)

    out = p.add_argument_group("output")
    out.add_argument("--out", type=Path, help="Write results to this .csv or .json.")
    out.add_argument("--qc", type=Path, help="Write the QC table to this .csv.")
    return p


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    if not (args.data_dir and args.scan_id):
        raise SystemExit("error: --data-dir and --scan-id are required")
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
        csv_suffix=args.csv_suffix,
        structures=args.structures,
        metabolite_set=args.metabolite_set,
        alt_metabolites=args.alt_metabolites,
        gates=gates,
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
    print(results_to_string(result.results))

    if args.out:
        write_results(result.results, args.out)
        print(f"wrote {args.out}", file=sys.stderr)
    if args.qc:
        qc_frame(result).to_csv(args.qc, index=False)
        print(f"wrote {args.qc}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
