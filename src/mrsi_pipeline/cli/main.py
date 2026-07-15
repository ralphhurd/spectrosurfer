"""Command-line entry point for the MRSI segmentation–LCModel pipeline."""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

from ..io.config import STRUCTURE_FILE_TOKENS, Gates, PipelineConfig
from ..pipeline import run_pipeline
from ..qc.report import qc_frame, scan_summary
from ..reporting.writer import results_to_string, write_results

# TOML keys allowed at the top level and under [gates], mapped to argparse dests.
_TOP_LEVEL_KEYS = {
    "data_dir",
    "scan_id",
    "csv_suffix",
    "metabolite_set",
    "alt_metabolites",
    "structures",
    "out",
    "qc",
}
_GATE_KEYS = {"tissue_threshold", "metab_crlb", "denom_crlb", "gm_gate", "gm_min"}


def load_config_file(path: str | Path) -> dict:
    """Load a TOML config into a dict of argparse-dest overrides.

    Recognises the same names as the CLI flags (underscored), plus a ``[gates]``
    table. Unknown keys raise, to catch typos early.
    """
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)

    gates = raw.pop("gates", {}) or {}
    unknown_top = set(raw) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise SystemExit(f"error: unknown config keys: {sorted(unknown_top)}")
    unknown_gate = set(gates) - _GATE_KEYS
    if unknown_gate:
        raise SystemExit(f"error: unknown [gates] keys: {sorted(unknown_gate)}")

    overrides: dict = dict(raw)
    overrides.update(gates)

    bad = [s for s in overrides.get("structures", []) if s not in STRUCTURE_FILE_TOKENS]
    if bad:
        raise SystemExit(
            f"error: unknown structures in config: {bad}; "
            f"valid: {sorted(STRUCTURE_FILE_TOKENS)}"
        )
    return overrides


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
        default="_r_subcort_fixed.csv",
        help="Suffix appended to scan-id for the LCModel CSV.",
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
        choices=list(STRUCTURE_FILE_TOKENS),
        default=None,
        help="Restrict to these ROI structures (default: all).",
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
        parser.set_defaults(**load_config_file(args.config))
        args = parser.parse_args(argv)
    config = config_from_args(args)
    result = run_pipeline(config)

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
