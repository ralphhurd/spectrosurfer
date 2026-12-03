"""Compare a scan's regional mM with a reference (RH, 2026-10-19).

The Recon + fit page's "Reference…" button (Qt and web) and ``mrsi-reference``
pick a reference; every regional row then gains:

* ``ref_mM``      -- the reference value for that ROI and metabolite;
* ``delta_mM``    -- ``conc_mM_est - ref_mM``;
* ``sd_mM``       -- the estimate's own LCModel SD, ``conc_mM_est x %SD / 100``
  (blank when %SD is the 999 "undefined" sentinel);
* ``exceeds_sd``  -- ``|delta_mM| > sd_mM``, the cells highlighted in the GUIs
  and in ``<scan>_regional_results[_all].xlsx``;
* ``reference``   -- what the reference was;

and, on GABA rows of a ``--gaba-fit nomm`` scan, ``gaba_nomm_delta_mM`` and
``gaba_nomm_exceeds_sd``.

References (``{"kind": ..., ...}`` in ``<scan>_reference.json``):

* ``truth`` -- the averaged-spectrum ("ideal") truth the simulations are built
  from: pure GM / WM unmixed from ``ideal_{acc,wm75}.COORD``, mixed by each
  row's own ``gm_frac`` / ``wm_frac`` (mM per tissue volume, as ``conc_mM_est``);
* ``scan``  -- another scan's ``conc_mM_est`` (e.g. a reference control);
* ``table`` -- a CSV of ``structure, metabolite, mM`` (optional ``label``).

The choice persists, and :func:`mrsi_pipeline.quant.anchor.anchor_scan` re-applies
it whenever a scan is (re-)anchored, so the deltas follow ``conc_mM_est``.
Rows without ``conc_mM_est`` (no SVS anchor yet) or without a reference value
get the columns blank.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ("ref_mM", "delta_mM", "sd_mM", "exceeds_sd", "reference")
#: Columns written by earlier versions, dropped whenever a table is rewritten.
RETIRED = ("delta_sd",)
GABA_COLUMNS = ("gaba_nomm_delta_mM", "gaba_nomm_exceeds_sd")
#: The highlight colour for exceeding cells (the web's flagged-row orange).
FILL = "FFE0B2"


def _json_path(out_root: Path, scan_id: str) -> Path:
    return Path(out_root) / f"{scan_id}_reference.json"


def _tables(out_root: Path, scan_id: str) -> list[Path]:
    return [p for p in (Path(out_root) / f"{scan_id}_regional_results.csv",
                        Path(out_root) / f"{scan_id}_regional_results_all.csv") if p.is_file()]


def label(ref: dict) -> str:
    if ref["kind"] == "truth":
        return "ideal sim truth"
    if ref["kind"] == "scan":
        return ref.get("label") or f"scan {ref['scan']}"
    return ref.get("label") or f"table {Path(ref['path']).name}"


def reference_values(ref: dict, frame: pd.DataFrame, out_root: Path) -> pd.Series:
    """The reference mM for every row of ``frame`` (NaN where there is none)."""
    if ref["kind"] == "truth":
        from ..synthetic.score import grey_truth, roi_truth, scored
        from ..synthetic.study import load_truth_set
        # The subcortical set for a subcortical scan (``set`` overrides), the
        # cortical one otherwise -- as the simulated studies were built.
        cls = str(frame["quality_class"].iloc[0]) if "quality_class" in frame and len(frame) else ""
        name = ref.get("set") or ("subcort" if cls.startswith("subcortical") else "cortical")
        try:
            t = load_truth_set(name)
        except (ValueError, FileNotFoundError):
            if ref.get("set"):
                raise
            t = load_truth_set("cortical")
        man = dict(gm_mM=t["gm"].mM, wm_mM=t["wm"].mM,
                   sub_mM=t["sub"].mM if t["sub"] is not None else None)

        def one(r):
            g, w = float(r.get("gm_frac", np.nan)), float(r.get("wm_frac", np.nan))
            if not (scored(str(r["metabolite"])) and math.isfinite(g) and math.isfinite(w)
                    and g + w > 0):
                return np.nan
            return roi_truth(grey_truth(man, str(r["structure"])), man["wm_mM"], g, w,
                             str(r["metabolite"]))[1]
        return frame.apply(one, axis=1).astype(float)
    if ref["kind"] == "scan":
        # ``root``: a scan in another output tree (Scratch compared with the common
        # tree's agreed fit, workspaces.py); else this tree.
        tree = Path(ref.get("root") or out_root)
        src = tree / f"{ref['scan']}_regional_results_all.csv"
        if not src.is_file():
            src = tree / f"{ref['scan']}_regional_results.csv"
        other = pd.read_csv(src)
        if "conc_mM_est" not in other:
            raise ValueError(f"{ref['scan']} has no conc_mM_est (fit its single voxels first)")
        table = other.set_index(["structure", "metabolite"])["conc_mM_est"]
    elif ref["kind"] == "table":
        other = pd.read_csv(ref["path"])
        missing = {"structure", "metabolite", "mM"} - set(other.columns)
        if missing:
            raise ValueError(f"{ref['path']}: missing columns {sorted(missing)}")
        table = other.set_index(["structure", "metabolite"])["mM"]
    else:
        raise ValueError(f"unknown reference kind {ref['kind']!r}")
    table = table[~table.index.duplicated()]
    keys = list(zip(frame["structure"], frame["metabolite"]))
    return pd.Series([table.get(k, np.nan) for k in keys], index=frame.index, dtype=float)


def compare(frame: pd.DataFrame, ref_mm: pd.Series, ref_label: str) -> pd.DataFrame:
    """``frame`` with the comparison columns (replacing any already there)."""
    out = frame.drop(columns=[*COLUMNS, *GABA_COLUMNS, *RETIRED], errors="ignore").copy()
    def col(name):
        return (pd.to_numeric(out[name], errors="coerce") if name in out
                else pd.Series(np.nan, index=out.index))

    est, crlb = col("conc_mM_est"), col("crlb_af")
    sd = (est * crlb / 100).where(crlb < 999)
    delta = est - ref_mm
    out["ref_mM"] = ref_mm.round(2)
    out["delta_mM"] = delta.round(2)
    out["sd_mM"] = sd.round(2)
    out["exceeds_sd"] = (delta.abs() > sd).where(delta.notna() & sd.notna())
    out["reference"] = ref_label
    if "gaba_nomm_mM_est" in out:
        g, gc = col("gaba_nomm_mM_est"), col("gaba_nomm_crlb")
        gsd = (g * gc / 100).where(gc < 999)
        gd = g - ref_mm
        out["gaba_nomm_delta_mM"] = gd.round(2)
        out["gaba_nomm_exceeds_sd"] = (gd.abs() > gsd).where(gd.notna() & gsd.notna())
    from ..analysis.gates import quality_last
    return quality_last(out)


def write_xlsx(frame: pd.DataFrame, path: Path) -> Path:
    """``frame`` as .xlsx with exceeding ``delta_mM`` (and no-MM GABA delta) cells filled."""
    from openpyxl.styles import PatternFill

    fill = PatternFill(start_color=FILL, end_color=FILL, fill_type="solid")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        frame.to_excel(xw, index=False, sheet_name="regional")
        ws = xw.sheets["regional"]
        cols = list(frame.columns)
        for value_col, flag_col in (("delta_mM", "exceeds_sd"),
                                    ("gaba_nomm_delta_mM", "gaba_nomm_exceeds_sd")):
            if value_col not in cols or flag_col not in cols:
                continue
            c = cols.index(value_col) + 1
            for i, flag in enumerate(frame[flag_col].tolist(), start=2):
                if flag is True or flag == "True":
                    ws.cell(row=i, column=c).fill = fill
        ws.freeze_panes = "C2"
    return path


def apply_reference(out_root: Path, scan_id: str, ref: dict | None = None) -> str:
    """Store ``ref`` for ``scan_id`` (or reuse the stored one) and (re)write the
    comparison columns and the .xlsx. Returns a one-line note."""
    out_root = Path(out_root)
    jp = _json_path(out_root, scan_id)
    if ref is None:
        if not jp.is_file():
            return f"{scan_id}: no reference set"
        ref = json.loads(jp.read_text())
    else:
        jp.write_text(json.dumps(ref, indent=1))
    lab = label(ref)
    n_exceed = n_rows = 0
    for path in _tables(out_root, scan_id):
        frame = pd.read_csv(path)
        out = compare(frame, reference_values(ref, frame, out_root), lab)
        out.to_csv(path, index=False)
        write_xlsx(out, path.with_suffix(".xlsx"))
        if path.name.endswith("_all.csv"):
            n_rows = int(out["delta_mM"].notna().sum())
            n_exceed = int((out["exceeds_sd"] == True).sum())  # noqa: E712
    if not n_rows:
        return f"{scan_id}: reference '{lab}' set; no conc_mM_est yet (fit the single voxels)"
    return f"{scan_id}: vs {lab}: {n_exceed} of {n_rows} values beyond their SD"


def clear_reference(out_root: Path, scan_id: str) -> str:
    out_root = Path(out_root)
    _json_path(out_root, scan_id).unlink(missing_ok=True)
    for path in _tables(out_root, scan_id):
        frame = pd.read_csv(path).drop(columns=[*COLUMNS, *GABA_COLUMNS, *RETIRED],
                                       errors="ignore")
        frame.to_csv(path, index=False)
        path.with_suffix(".xlsx").unlink(missing_ok=True)
    return f"{scan_id}: reference cleared"


def current(out_root: Path, scan_id: str) -> dict | None:
    jp = _json_path(out_root, scan_id)
    return json.loads(jp.read_text()) if jp.is_file() else None


def study_scans(out_root: Path, study: str) -> list[str]:
    """MRSI scans of ``study`` in ``out_root``: ``<study>`` and ``<study>_<n>...``."""
    out = []
    for p in sorted(Path(out_root).glob(f"{study}*_regional_results.csv")):
        scan = p.name[: -len("_regional_results.csv")]
        if scan == study or scan.startswith(f"{study}_"):
            out.append(scan)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mrsi-reference", description=__doc__.split("\n")[0])
    p.add_argument("--output-root", type=Path, default=Path.home() / "Desktop" / "GUI_output")
    p.add_argument("--scan", action="append", required=True,
                   help="scan id (repeatable); a study name selects all its scans")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--truth", action="store_true", help="the ideal (averaged-spectrum) sim truth")
    g.add_argument("--ref-scan", help="another scan's conc_mM_est")
    g.add_argument("--table", type=Path, help="CSV of structure, metabolite, mM")
    g.add_argument("--clear", action="store_true")
    a = p.parse_args(argv)
    root = a.output_root.expanduser()
    ref = ({"kind": "truth"} if a.truth else {"kind": "scan", "scan": a.ref_scan} if a.ref_scan
           else {"kind": "table", "path": str(a.table.expanduser().resolve())} if a.table else None)
    scans = []
    for s in a.scan:
        scans += study_scans(root, s) if not (root / f"{s}_regional_results.csv").is_file() else [s]
    for s in scans:
        print(clear_reference(root, s) if a.clear else apply_reference(root, s, ref))
    if not scans:
        print("no matching scans", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
