"""Write per-ROI results to CSV or JSON."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_results(results: pd.DataFrame, path: str | Path, fmt: str | None = None) -> Path:
    """Write the per-ROI results table. ``fmt`` defaults from the path suffix."""
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    if fmt == "csv":
        results.to_csv(path, index=False)
    elif fmt == "json":
        results.to_json(path, orient="records", indent=2)
    else:
        raise ValueError(f"unsupported format {fmt!r} (use 'csv' or 'json')")
    return path


def results_to_string(results: pd.DataFrame, digits: int = 3) -> str:
    """Pretty, fixed-precision table for terminal output."""
    return results.round(digits).to_string(index=False)
