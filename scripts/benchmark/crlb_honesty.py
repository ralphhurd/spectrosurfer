"""Are the fitters' CRLBs honest on the six-ways sims? (RH, 2026-11-16)

Each condition has 100 noise draws of one known spectrum, so the spread of a fitted
concentration across the draws IS its real precision. A fitter's reported uncertainty
should match it. Per fitter, condition and metabolite:

    honesty = median(reported absolute SD) / SD over draws of the concentration

with reported absolute SD = concentration x relative CRLB (LCModel %SD / 100; Osprey's
relCRLB, which is in %), the absolute-SD rule (never %SD alone). 1 = honest, < 1 = the CRLB understates
the real scatter, > 1 = conservative. Concentrations are each fitter's own (arbitrary)
units, which cancel in the ratio.

    uv run python scripts/benchmark/crlb_honesty.py \\
        --arm "MRSpecLAB default=<set>/mrspeclab/mrspeclab_default_fits.csv" ...

SpectroSurfer (its LCModel .tab beside each draw) is always included.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from mrsi_pipeline.lcmodel.tab import parse_tab

#: the six-ways set; SIX_WAYS_SET selects another (e.g. background_six_ways_G3.85)
SET = Path(os.environ.get("SIX_WAYS_SET", "~/Desktop/ideal_ref/background_six_ways")).expanduser()
#: metabolite (scorer vocabulary) -> names a fitter may use
METS = {"NAA": ("NAA",), "tCr parts: Cr": ("Cr", "Cre"), "PCr": ("PCr",), "GPC": ("GPC",),
        "Glu": ("Glu",), "Gln": ("Gln",), "mI": ("mI", "MYO", "Ins"), "GABA": ("GABA",), "GSH": ("GSH",)}


def spectrosurfer() -> pd.DataFrame:
    man = json.loads((SET / "benchmark_manifest.json").read_text())
    rows = []
    for c in man["conditions"]:
        for k, tab in enumerate(sorted((SET / c["folder"]).glob("r[0-9][0-9][0-9].tab")), start=1):
            for x in parse_tab(tab).concentrations:
                rows.append(dict(condition=c["condition"], draw=k, metabolite=x.metabolite,
                                 amplitude=x.concentration, relCRLB=x.pct_sd / 100))
    return pd.DataFrame(rows)


def honesty(df: pd.DataFrame, percent: bool = False) -> pd.DataFrame:
    """``percent``: the CSV's relCRLB is in % (Osprey's Model.CRLB table:
    rawCRLB / amplitude * 100, gLCM createModel.m)."""
    df = df[df.draw > 0].copy()
    if percent:
        df["relCRLB"] = df.relCRLB / 100
    out = []
    for label, names in METS.items():
        sub = df[df.metabolite.isin(names)]
        for cond, g in sub.groupby("condition"):
            g = g[g.relCRLB < 9.98]                       # LCModel's 999 % = undefined fit
            if len(g) < 20:
                continue
            emp = g.amplitude.std(ddof=1)
            rep = (g.amplitude * g.relCRLB).median()
            out.append(dict(metabolite=label.split(": ")[-1], condition=cond, n=len(g),
                            mean=g.amplitude.mean(), empirical_sd=emp, reported_sd=rep,
                            honesty=rep / emp if emp > 0 else np.nan))
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", action="append", default=[],
                    help="label=fits.csv, or label=fits.csv@percent when relCRLB is in %% (Osprey)")
    ap.add_argument("--out", type=Path, default=SET / "crlb_honesty.csv")
    a = ap.parse_args()
    parts = [honesty(spectrosurfer()).assign(fitter="SpectroSurfer (LCModel)")]
    for item in a.arm:
        label, _, path = item.rpartition("=")
        path, _, unit = path.partition("@")
        parts.append(honesty(pd.read_csv(Path(path).expanduser()), unit == "percent").assign(fitter=label))
    res = pd.concat(parts)
    res.to_csv(a.out, index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    tab = res.pivot_table(index="metabolite", columns="fitter", values="honesty", aggfunc="median")
    print("median honesty over the 6 conditions (reported SD / real SD; 1 = honest)")
    print(tab.round(2).to_string())
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
