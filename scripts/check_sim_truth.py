"""Check fitted simulated cells against the truth they were built from.

This is the QC an install runs: every cell's answer is known, so the question is
not "do two installs agree" but "does this one return what went in".

Usage::

    uv run --extra imaging python scripts/check_sim_truth.py \\
        --out-dir ~/Desktop/out_sims --truth ~/Desktop/truth/testcsi53_sum_truth.json

⚠️ **Gln is reported but never gated.** It fails by tens of per cent at zero
noise — a conditioning problem, not a precision one — so including it in a
pass/fail would fail every healthy install. The gate is on the four
well-determined endpoints.

⚠️ **The linewidth axis is the Voigt INPUT, not LCModel's reported FWHM.**
LCModel under-reports badly at the narrow end (a 0.020 input comes back as
0.010), so cells are keyed by what was simulated.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

#: Gated endpoints. Gln is excluded by design -- see the module note.
GATED = ["NAA", "Glu", "GPC+Pch", "MYO"]

#: Fitted-vs-truth tolerance, per cent, on the 9x9 at nominal noise, applied to
#: the **median over seeds** — which is why the reduced set now ships five seeds
#: per linewidth rather than one.
#:
#: 🔑 **What sets this number is MYO, and it is a real bias rather than scatter.**
#: MYO runs **−9.7 / −12.4 / −15.7 %** across 0.03 / 0.05 / 0.07 ppm: a genuine
#: monotone linewidth effect (see the module's own matrix analysis). So the gate
#: cannot go below ~18 % while 0.07 is included, and **that is the right kind of
#: limit — set by physics we understand, not by sampling noise.**
#:
#: ⚠️ **It is only defensible on multi-seed medians.** Individual seeds reach
#: **23.6 %** across the full matrix against 15.7 % for 5-seed medians. An
#: earlier single-seed subset false-failed at 21.3 % on Glu at 0.07 purely
#: because it shipped seed 0, the worst of that cell's five (3.8, 4.9, 12.1,
#: 15.9, 21.3). If a set with < 3 seeds per cell must be used, raise this to 30
#: — the report flags such rows.
TOLERANCE_PCT = 20.0

#: Below this many seeds a cell's bias is one draw, not an estimate, and is
#: reported as provisional.
MIN_SEEDS_FOR_CONFIDENCE = 3

CELL = re.compile(r"sim_fw(\d+)_nz(\d+)_s(\d+)_regional_results\.csv$")


def truth_ratios(path: Path) -> dict[str, float]:
    amps = json.loads(Path(path).read_text())["amplitudes"]
    den = amps["Cre"] + amps["PCr"]
    out = {m: amps[m] / den for m in ("NAA", "Glu", "MYO", "Gln")}
    # PCho's truth is zero, so total choline is GPC's truth -- see io/config.py.
    out["GPC+Pch"] = amps["GPC"] / den
    return out


def collect(out_dir: Path, truth: dict[str, float]) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(out_dir).glob("sim_fw*_regional_results.csv")):
        m = CELL.search(f.name)
        if not m:
            continue
        fw, nz, seed = int(m.group(1)), int(m.group(2)), int(m.group(3))
        d = pd.read_csv(f)
        for region in ("all", "middle7x7", "middle5x5", "middle3x3"):
            sub = d[d.structure == region]
            if sub.empty:
                continue
            for metab, tv in truth.items():
                r = sub[sub.metabolite == metab]
                if r.empty:
                    continue
                rows.append({
                    "fwhm": fw / 1000, "noise": nz / 100, "seed": seed,
                    "region": region, "metabolite": metab,
                    "bias": 100 * (float(r.ratio_af.iloc[0]) / tv - 1),
                    "snr": float(r.snr_af.iloc[0]),
                    "fitted_fwhm": float(r.fwhm_af.iloc[0]),
                })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--tolerance", type=float, default=TOLERANCE_PCT)
    a = ap.parse_args()

    truth = truth_ratios(a.truth)
    df = collect(a.out_dir, truth)
    if df.empty:
        print("no fitted cells found"); return 1
    cells = df.groupby(["fwhm", "noise", "seed"]).ngroups
    print(f"{cells} cells fitted, {df.metabolite.nunique()} metabolites, "
          f"{df.region.nunique()} regions\n")

    # --- the design intent: fixed noise, so a narrower line must raise S/N ---
    print("--- S/N vs linewidth at nominal noise, 9x9 (median of seeds) ---")
    nom = df[(df.noise == 1.0) & (df.region == "all") & (df.metabolite == "NAA")]
    piv = nom.groupby("fwhm").agg(snr=("snr", "median"),
                                  reported=("fitted_fwhm", "median"))
    for fw, r in piv.iterrows():
        print(f"  Voigt {fw:.3f}  ->  reported {r.reported:.3f}   S/N {r.snr:5.1f}")
    ok_trend = piv.snr.is_monotonic_decreasing
    print(f"  {'OK' if ok_trend else 'UNEXPECTED'}: S/N "
          f"{'falls' if ok_trend else 'does NOT fall'} as the line broadens\n")

    # --- bias vs truth ---
    print(f"--- bias vs truth, 9x9, nominal noise (median of seeds, %) ---")
    hdr = "  ".join(f"{m:>8s}" for m in GATED + ["Gln"])
    print(f"  {'Voigt':>7s}  {hdr}   seeds")
    worst = 0.0
    thin = []
    for fw, g in df[(df.noise == 1.0) & (df.region == "all")].groupby("fwhm"):
        cells_ = []
        for m in GATED + ["Gln"]:
            v = g[g.metabolite == m].bias.median()
            cells_.append(f"{v:+8.1f}" if np.isfinite(v) else "       -")
            if m in GATED and np.isfinite(v):
                worst = max(worst, abs(v))
        seeds = g.seed.nunique()
        if seeds < MIN_SEEDS_FOR_CONFIDENCE:
            thin.append(fw)
        print(f"  {fw:7.3f}  " + "  ".join(cells_) + f"   {seeds:5d}")
    if thin:
        print(f"\n  ⚠️ {len(thin)} linewidth(s) backed by fewer than "
              f"{MIN_SEEDS_FOR_CONFIDENCE} seeds: those rows are single draws, "
              f"not estimates.")

    # --- seed spread: is the matrix reproducible cell to cell? ---
    spread = (df[(df.noise == 1.0) & (df.region == "all") & df.metabolite.isin(GATED)]
              .groupby(["fwhm", "metabolite"]).bias.agg(lambda x: x.max() - x.min()))
    print(f"\n  seed-to-seed range (max-min over 5 seeds): "
          f"median {spread.median():.1f} pts, worst {spread.max():.1f} pts")

    print(f"\n--- verdict ---")
    print(f"  worst |bias| over {GATED} on the 9x9 = {worst:.1f} % "
          f"(tolerance {a.tolerance:.0f} %)")
    ok = worst <= a.tolerance and ok_trend
    print(f"  {'PASS' if ok else 'FAIL'}")
    print("  (Gln is shown but never gated: it fails at zero noise by "
          "construction — conditioning, not precision.)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
