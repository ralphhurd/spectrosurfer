"""Write per-ROI results to CSV or JSON."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Decimal places for float columns on export and on screen. Counts are integers
#: and are never rounded.
DEFAULT_DECIMALS = 2

#: Columns whose natural precision is not :data:`DEFAULT_DECIMALS`, wherever they
#: are written — one quantity, one precision.
#:
#: * ``fwhm_ppm``: linewidths run ~0.05-0.09 ppm, so 2 dp would round every ROI
#:   to 0.06 or 0.09 and throw the measurement away. 3 dp is what LCModel reports.
#: * ``effective_voxels``: a tissue-weighted count. 2.3 is meaningful; 2.302
#:   invites reading a weighted sum as an exact one.
COLUMN_DECIMALS = {"fwhm_ppm": 3, "effective_voxels": 1}


def decimals_for(column: str) -> int:
    """Decimal places to show for ``column``."""
    return COLUMN_DECIMALS.get(column, DEFAULT_DECIMALS)


def round_results(results: pd.DataFrame) -> pd.DataFrame:
    """Round float columns for display/export, leaving integer counts untouched."""
    out = results.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(decimals_for(col))
    return out


def format_frame(frame: pd.DataFrame, *, decimals: int = DEFAULT_DECIMALS) -> pd.DataFrame:
    """Render float columns as fixed-decimal text, so 0.8 exports as '0.80'.

    ``decimals`` is the fallback; :data:`COLUMN_DECIMALS` still wins per column,
    so a table exported at a different precision does not disagree with the ROI
    results about how many places a linewidth or a weighted count has.

    NaN stays blank rather than becoming the literal 'nan' — a region whose
    sub-voxels were all gated out should read as missing, not as a value.
    """
    out = frame.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            nd = COLUMN_DECIMALS.get(col, decimals)
            out[col] = out[col].map(lambda v, nd=nd: "" if pd.isna(v) else f"{v:.{nd}f}")
    return out


def format_results(results: pd.DataFrame) -> pd.DataFrame:
    """The per-ROI results table, formatted for export and for the terminal."""
    return format_frame(results)


def write_results(results: pd.DataFrame, path: str | Path, fmt: str | None = None) -> Path:
    """Write the per-ROI results table. ``fmt`` defaults from the path suffix."""
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    if fmt == "csv":
        format_results(results).to_csv(path, index=False)
    elif fmt == "json":
        # JSON stays numeric — it is read by programs, not pasted into tables.
        round_results(results).to_json(path, orient="records", indent=2)
    else:
        raise ValueError(f"unsupported format {fmt!r} (use 'csv' or 'json')")
    return path


def results_to_string(results: pd.DataFrame) -> str:
    """Pretty, fixed-precision table for terminal output (matches the export)."""
    return format_results(results).to_string(index=False)
