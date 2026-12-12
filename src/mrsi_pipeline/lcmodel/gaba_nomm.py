"""A second regional fit for GABA, without the MM/lipid basis (RH, 2026-10-17).

``mrsi-recon --gaba-fit nomm`` refits every regional spectrum with LCModel's
simulated macromolecule and lipid terms omitted (the spline baseline then carries
the whole non-metabolite signal) and reports that fit's **GABA only**, in extra
columns beside the default fit's:

* ``gaba_nomm_ratio`` -- GABA / tCr from the no-MM fit;
* ``gaba_nomm_crlb``  -- its %SD;
* ``gaba_nomm_mM_est`` -- the same ratio on the default fit's tCr-anchored scale
  (:func:`mrsi_pipeline.quant.anchor.anchor_scan` fills it, so it stays in step
  with ``conc_mM_est`` whenever a study is re-anchored).

The columns sit on the ``GABA`` rows; every other row is blank. Every other
metabolite stays the default fit's.

**Why GABA only.** Against ground truth (the ideal ACC/wm75 simulations at the
five-session average's S/N, half and a third, own linewidth and 0.05 ppm; and the
8-subject synthetic study), dropping the MM/lipid basis cut the GABA
overestimate by 60-70 % (synthetic study mean |bias| 0.035 -> 0.013 ratio to
tCr) and in vivo improved ACC GABA test-retest (within-subject SD 0.029 ->
0.018, V2-V8). It made Glu/Gln worse in grey matter (synthetic Glu 0.023 ->
0.048), so it is not a replacement for the default fit. Scripts:
``scripts/mm_basis/{ideal_conditions_mm,synthetic_mm,compare_mm}.py``.

Files: ``<scan>_regions/<scan>_<region>_nomm.{CONTROL,tab,csv,PS,pdf}`` beside the
default fit, using the same ``.RAW`` (and ``.H2O``).
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

#: LCModel's simulated macromolecule and lipid terms (its built-in CHSIMU set).
OMIT = ("MM09", "MM12", "MM14", "MM17", "MM20", "Lip09", "Lip13a", "Lip13b", "Lip20")
SUFFIX = "_nomm"
METABOLITE = "GABA"
COLUMNS = ("gaba_nomm_ratio", "gaba_nomm_crlb")
MM_COLUMN = "gaba_nomm_mM_est"
_OUTPUTS = {"FILTAB": ".tab", "FILPS": ".PS", "FILCSV": ".csv", "FILCOO": ".COORD"}


def nomm_control(text: str, stem: Path) -> str:
    """``text`` (a regional .CONTROL) with every MM/lipid term omitted, their sums
    dropped, and its outputs pointed at ``stem`` + extension."""
    keep, combos, omitted = [], [], []
    for line in text.splitlines():
        key = line.strip().split("=")[0].strip().upper()
        if key.startswith("CHOMIT"):            # keep the control's own omissions (-CrCH2, a caller's)
            omitted.append(line.split("=", 1)[1].strip().strip("'"))
            continue
        if key == "NOMIT" or key == "NCOMBI":
            continue
        if key.startswith("CHCOMB"):
            if not any(t in line for t in OMIT):
                combos.append(line.split("=", 1)[1].strip())
            continue
        if key in _OUTPUTS:
            line = f" {key}='{stem}{_OUTPUTS[key]}'"
        elif key == "TITLE":
            line = re.sub(r"'\s*$", " [no MM/lipid basis: GABA fit]'", line.rstrip())
        keep.append(line)
    extra = [f" NCOMBI = {len(combos)}"] + [f" CHCOMB({i}) = {c}" for i, c in enumerate(combos, 1)]
    omit = list(dict.fromkeys(omitted + list(OMIT)))
    extra += [f" NOMIT = {len(omit)}"] + [f" CHOMIT({i}) = '{m}'" for i, m in enumerate(omit, 1)]
    end = max(i for i, ln in enumerate(keep) if re.match(r"\s*\$END", ln))
    return "\n".join(keep[:end] + extra + keep[end:]) + "\n"


def _run(control: Path, binary: Path) -> None:
    scratch = Path(tempfile.mkdtemp(prefix="lcmodel-nomm-"))
    try:
        with open(control) as stdin:
            proc = subprocess.run([str(binary)], stdin=stdin, capture_output=True, text=True,
                                  cwd=scratch, timeout=600)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if proc.returncode != 0:
        raise RuntimeError(f"LCModel exited {proc.returncode} on {control.name}\n{proc.stdout}")


def regional_controls(regions_dir: Path, scan_id: str) -> list[Path]:
    """The default regional fits' controls (not the no-MM ones)."""
    return sorted(p for p in Path(regions_dir).glob(f"{scan_id}_*.CONTROL")
                  if not p.stem.endswith(SUFFIX))


def fit_scan(out_root: Path, scan_id: str, *, binary=None, workers: int = 1,
             render: bool = True) -> list[str]:
    """Refit every region of ``scan_id`` without the MM/lipid basis; returns the regions."""
    from .runner import default_binary

    binary = Path(binary).expanduser() if binary else default_binary()
    regions_dir = Path(out_root) / f"{scan_id}_regions"
    controls = regional_controls(regions_dir, scan_id)

    def one(ctl: Path) -> str:
        stem = ctl.with_name(ctl.stem + SUFFIX)
        path = stem.with_suffix(".CONTROL")
        path.write_text(nomm_control(ctl.read_text(), stem))
        _run(path, binary)
        if render:
            try:
                from .plots import ps_to_pdf
                ps_to_pdf(stem.with_suffix(".PS"), stem.with_suffix(".pdf"))
            except Exception:
                pass                      # the .PS is there; the PDF is a convenience
        return ctl.stem[len(scan_id) + 1:]

    if workers > 1 and len(controls) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(controls))) as pool:
            return list(pool.map(one, controls))
    return [one(c) for c in controls]


def merge_scan(out_root: Path, scan_id: str) -> str:
    """Add the no-MM GABA columns to both regional tables from the ``_nomm.tab``
    files on disk (idempotent; no files -> columns removed, nothing else touched)."""
    import pandas as pd

    from ..analysis.gates import quality_last
    from .basis_names import read_tab as parse_tab

    out_root = Path(out_root)
    regions_dir = out_root / f"{scan_id}_regions"
    values = {}
    for tab_path in regions_dir.glob(f"{scan_id}_*{SUFFIX}.tab"):
        region = tab_path.stem[len(scan_id) + 1:-len(SUFFIX)]
        entry = parse_tab(tab_path).by_metabolite().get(METABOLITE)
        if entry is not None:
            values[region] = (entry.ratio, entry.pct_sd)
    done = 0
    for name in (f"{scan_id}_regional_results.csv", f"{scan_id}_regional_results_all.csv"):
        path = out_root / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path).drop(columns=[*COLUMNS, MM_COLUMN], errors="ignore")
        if values:
            is_gaba = frame["metabolite"] == METABOLITE
            for i, col in enumerate(COLUMNS):
                frame[col] = [values.get(s, (math.nan, math.nan))[i] if g else math.nan
                              for s, g in zip(frame["structure"], is_gaba)]
        quality_last(frame).to_csv(path, index=False)
        done += 1
    if not values:
        return f"{scan_id}: no no-MM GABA fits"
    return f"{scan_id}: no-MM GABA for {len(values)} regions ({done} tables)"


def mm_estimate(frame):
    """``gaba_nomm_mM_est``: the no-MM GABA ratio on the default fit's anchored
    scale -- each GABA row's own ``conc_mM_est / ratio_af`` factor."""
    import numpy as np

    if "gaba_nomm_ratio" not in frame or "conc_mM_est" not in frame:
        return frame.drop(columns=[MM_COLUMN], errors="ignore")
    ratio = frame["ratio_af"].astype(float)
    factor = np.where(ratio > 0, frame["conc_mM_est"].astype(float) / ratio.where(ratio > 0),
                      np.nan)
    # Rounded as conc_mM_est is (2 decimals).
    return frame.assign(**{MM_COLUMN: (frame["gaba_nomm_ratio"].astype(float) * factor).round(2)})
