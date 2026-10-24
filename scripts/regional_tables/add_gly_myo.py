"""Add the Gly+MYO sum to fits made before it was a reported sum (RH, 2026-10-23).

``Gly+MYO`` joined ``lcmodel.control.DEFAULT_COMBINATIONS`` on 2026-10-17. A
reported sum does not change a fit -- LCModel adds one line to its table, with the
sum's own %SD from the fit's covariance -- so the older fits are re-run on their
**own spectra** (``.RAW``, ``.H2O``) with only the combination list changed, and
every other value is checked to be identical. No reconstruction is repeated, so
nothing is re-baselined.

1. Back up the affected fit folders (APFS clones) and tables to
   ``<out>/_backup_<date>_glymyo/``.
2. For each ``<scan>_regions/*.CONTROL`` and ``<scan>_svs/*.CONTROL`` without
   ``Gly+MYO``: append ``CHCOMB(n+1) = 'Gly+MYO'``, run LCModel, re-render the
   ``.png`` / ``.pdf`` that existed, and compare the new ``.tab`` with the old one
   (every concentration line but the new one must match).
3. Rebuild the MRSI regional tables with ``mrsi-refresh`` (fits on disk, no refit;
   re-anchors and re-applies any reference).
4. Insert the Gly+MYO row into each ``<scan>_svs_results.csv`` from the new
   ``.tab``: ratio, %SD and apparent mM from the fit, ``conc_mM_af`` the sum of its
   parts' T2-corrected values at the voxel's TE (as ``svs.cli``); the other columns
   from the voxel's own rows.

    uv run python scripts/regional_tables/add_gly_myo.py [--prefix testcsi] [--dry-run]
"""
from __future__ import annotations

import argparse
import math
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

GUI = Path.home() / "Desktop" / "GUI_output"
SUM = "Gly+MYO"
CONC_LINE = re.compile(r"^\s*([-\d.E+]+)\s+(\d+)%\s+([-\d.E+]+)\s+(\S+)\s*$")


def controls(out: Path, prefix: str) -> list[Path]:
    found = sorted(out.glob(f"{prefix}*_regions/*.CONTROL")) + sorted(out.glob(f"{prefix}*_svs/*.CONTROL"))
    return [c for c in found if SUM not in c.read_text(errors="replace")]


def concentrations(tab: Path) -> dict[str, tuple[str, str, str]]:
    """``{metabolite: (conc, %SD, /tCr)}`` from a .tab's concentration table, as text."""
    out, on = {}, False
    for line in tab.read_text(errors="replace").splitlines():
        if line.startswith("$$CONC"):
            on = True
            continue
        if on and line.startswith("$$"):
            break
        m = CONC_LINE.match(line) if on else None
        if m:
            out[m.group(4)] = (m.group(1), m.group(2), m.group(3))
    return out


def patch(text: str) -> str:
    n = int(re.search(r"NCOMBI\s*=\s*(\d+)", text).group(1))
    text = re.sub(r"NCOMBI\s*=\s*\d+", f"NCOMBI = {n + 1}", text, count=1)
    last = list(re.finditer(rf"^\s*CHCOMB\({n}\)\s*=.*$", text, flags=re.M))[-1]
    return text[: last.end()] + f"\n CHCOMB({n + 1}) = '{SUM}'" + text[last.end():]


def refit(control: Path, binary: Path) -> tuple[Path, str]:
    """Patch, run LCModel in a scratch folder, re-render, verify. Returns a status."""
    from mrsi_pipeline.lcmodel.plots import ps_to_pdf, ps_to_png

    tab = control.with_suffix(".tab")
    before = concentrations(tab) if tab.is_file() else {}
    text = patch(control.read_text(errors="replace"))
    control.write_text(text)
    with tempfile.TemporaryDirectory(prefix="glymyo-") as scratch:
        with control.open() as stdin:
            proc = subprocess.run([str(binary)], stdin=stdin, cwd=scratch, capture_output=True,
                                  text=True, timeout=300)
    if proc.returncode != 0 or not tab.is_file():
        return control, f"LCModel failed ({proc.returncode})"
    after = concentrations(tab)
    if SUM not in after:
        return control, "no Gly+MYO line in the new .tab"
    changed = [m for m, v in before.items() if after.get(m) != v]
    stem = control.with_suffix("")
    ps = control.with_suffix(".PS")
    for ext, render in ((".png", lambda: ps_to_png(ps, stem.with_suffix(".png"), dpi=150)),
                        (".pdf", lambda: ps_to_pdf(ps, stem.with_suffix(".pdf")))):
        if stem.with_suffix(ext).is_file() and ps.is_file():
            try:
                render()
            except Exception:  # noqa: BLE001 -- the .PS is the record; previews are a convenience
                pass
    return control, ("ok" if not changed else f"CHANGED: {', '.join(changed[:6])}")


def backup(out: Path, prefix: str, todo: list[Path]) -> Path:
    dest = out / f"_backup_{date.today().isoformat()}_glymyo"
    dest.mkdir(exist_ok=True)
    for d in sorted({c.parent for c in todo}):
        if not (dest / d.name).exists():
            subprocess.run(["cp", "-c", "-R", str(d), str(dest / d.name)], check=True)
    for pattern in (f"{prefix}*_regional_results*.csv", f"{prefix}*_regional_results*.xlsx",
                    f"{prefix}*_svs_results.csv", f"{prefix}*_reference.json"):
        for f in out.glob(pattern):
            if not (dest / f.name).exists():
                shutil.copy2(f, dest / f.name)
    return dest


def svs_rows(out: Path, prefix: str) -> list[str]:
    """Insert the Gly+MYO row into every single-voxel table whose fits now have it."""
    from mrsi_pipeline.quant.relaxation import metabolite_factor_or_assumed
    from mrsi_pipeline.reporting.writer import decimals_for

    notes = []
    for res_path in sorted(out.glob(f"{prefix}*_svs_results.csv")):
        scan = res_path.name[: -len("_svs_results.csv")]
        res = pd.read_csv(res_path)
        te = {}
        vox = out / f"{scan}_svs_voxels.csv"
        if vox.is_file():
            v = pd.read_csv(vox)
            te = dict(zip(v.structure, v.te_ms))
        new_rows, added = [], 0
        for voxel, rows in res.groupby("structure", sort=False):
            rows = rows.copy()
            if SUM in set(rows.metabolite):
                new_rows.append(rows); continue
            tab = out / f"{scan}_svs" / f"{scan}_{voxel}.tab"
            conc = concentrations(tab) if tab.is_file() else {}
            if SUM not in conc:
                new_rows.append(rows); continue
            c, sd, ratio = conc[SUM]
            base = rows[rows.metabolite == "Glu+Gln"]
            row = (base if len(base) else rows).iloc[0].copy()
            row["metabolite"] = SUM
            row["ratio_af"], row["crlb_af"] = float(ratio), float(sd)
            scaled = rows["conc_af"].notna().any()
            row["conc_af"] = float(c) if scaled else float("nan")
            mM, src = float("nan"), ""
            t = te.get(voxel, float("nan"))
            if scaled and math.isfinite(t) and all(p in conc for p in ("Gly", "MYO")):
                vals = []
                for p in ("Gly", "MYO"):
                    f, s = metabolite_factor_or_assumed(p, t)
                    vals.append((float(conc[p][0]) / f if f else float("nan"), s))
                if all(math.isfinite(v) for v, _ in vals):
                    mM = round(sum(v for v, _ in vals), decimals_for("conc_mM_af"))
                    src = "sum (assumed T2)" if any(s == "assumed T2" for _, s in vals) else "sum"
            row["conc_mM_af"], row["conc_mM_source"] = mM, src
            # placed after Glu+Gln, where a fresh fit's table has it
            at = list(rows.metabolite).index("Glu+Gln") + 1 if "Glu+Gln" in set(rows.metabolite) else len(rows)
            rows = pd.concat([rows.iloc[:at], row.to_frame().T, rows.iloc[at:]], ignore_index=True)
            new_rows.append(rows); added += 1
        if added:
            pd.concat(new_rows, ignore_index=True)[res.columns].to_csv(res_path, index=False)
            notes.append(f"{scan}: +{added} voxels")
    return notes


def main() -> int:
    from mrs_core.lcmodel.runner import default_binary

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output-root", type=Path, default=GUI)
    ap.add_argument("--prefix", default="testcsi")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = a.output_root.expanduser()
    todo = controls(out, a.prefix)
    print(f"{len(todo)} fits without {SUM}")
    if a.dry_run or not todo:
        return 0
    print("backup:", backup(out, a.prefix, todo))
    binary = default_binary()
    with ThreadPoolExecutor(a.workers) as ex:
        status = list(ex.map(lambda c: refit(c, binary), todo))
    bad = [(c, s) for c, s in status if s != "ok"]
    print(f"refit {len(status)}: {len(status) - len(bad)} identical apart from {SUM}; "
          f"{len(bad)} not")
    for c, s in bad[:20]:
        print("  ", c.relative_to(out), s)
    scans = sorted({c.parent.name[: -len("_regions")] for c in todo if c.parent.name.endswith("_regions")})
    for s in scans:
        r = subprocess.run([str(Path(sys.executable).with_name("mrsi-refresh")), "--output-root",
                            str(out), "--scan", s], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  mrsi-refresh {s} failed: {r.stderr.strip().splitlines()[-1:]}")
    print(f"mrsi-refresh: {len(scans)} MRSI scans")
    for n in svs_rows(out, a.prefix):
        print("  svs", n)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
