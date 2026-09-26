"""Read/write the pipeline's TOML config, shared by the CLI and the GUI.

The on-disk form mirrors the CLI flags (underscored) plus a ``[gates]`` table;
in memory it is a flat dict of argparse-style keys (gates flattened in).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from .config import RESERVED_TOKENS

TOP_LEVEL_KEYS = {
    "data_dir",
    "scan_id",
    "csv_suffix",
    "metabolite_set",
    "alt_metabolites",
    "structures",
    "interp_factor",
    "out",
    "out_dir",
}
GATE_KEYS = {"tissue_threshold", "metab_crlb", "denom_crlb", "gm_gate", "gm_min",
             "quality_gate", "max_fwhm", "min_snr"}


def load_config_file(path: str | Path) -> dict:
    """Load a TOML config into a flat dict of overrides.

    Raises ``ValueError`` on unknown keys or invalid structures (callers decide
    how to surface it — the CLI turns it into a usage error, the GUI into a
    dialog).
    """
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)

    gates = raw.pop("gates", {}) or {}
    unknown_top = set(raw) - TOP_LEVEL_KEYS
    if unknown_top:
        raise ValueError(f"unknown config keys: {sorted(unknown_top)}")
    unknown_gate = set(gates) - GATE_KEYS
    if unknown_gate:
        raise ValueError(f"unknown [gates] keys: {sorted(unknown_gate)}")

    overrides: dict = dict(raw)
    overrides.update(gates)

    reserved = [s for s in overrides.get("structures", []) if s in RESERVED_TOKENS]
    if reserved:
        raise ValueError(
            f"reserved tokens cannot be ROI structures: {reserved} "
            f"({sorted(RESERVED_TOKENS)} are tissue-class / union files)"
        )
    return overrides


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"cannot serialize {type(v).__name__} to TOML")


def dump_config_toml(overrides: dict) -> str:
    """Serialize a flat overrides dict back to TOML text (top-level + [gates])."""
    top = [k for k in TOP_LEVEL_KEYS if k in overrides]
    gates = [k for k in GATE_KEYS if k in overrides]
    lines = [f"{k} = {_toml_value(overrides[k])}" for k in top]
    if gates:
        lines.append("")
        lines.append("[gates]")
        lines += [f"{k} = {_toml_value(overrides[k])}" for k in gates]
    return "\n".join(lines) + "\n"
