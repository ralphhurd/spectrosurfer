"""Rebuild the fitter-benchmark score files and paper Tables 1 and S2 from the fits on disk (RH, 2026-12-09).

Run after any refit of an arm (e.g. ``refit_omit_gssg.py`` for the 0.11.4 default):

1. ``<set>/priors/<arm>/<arm>_fits.csv`` re-collected from the prior arms' ``.tab`` files (the
   long CSV ``mm_prior_summary.py`` / ``score_six_ways.py`` read; draw 0 = noiseless);
2. ``score_six_ways.py`` into ``<set>/alt_tables`` with the paper's arms (our basis throughout;
   Osprey-MRSI with ph0 fixed at the truth where that arm exists, plus its free-phase arm);
3. ``<set>/alt_tables/rms_0.045.json``: rms of fitted - true over 1.8-4.0 ppm (complete fit,
   background, metabolites; mean of 30 draws, x noiseless tCr height), with the truth mapped into the
   fitter's frame on its noiseless fit (as the figures) and, ``*_d``, on the mean of its draws;
4. ``~/Desktop/ideal_ref/paper_tables/table1.{csv,md}`` and ``tableS2.{csv,md}``.

Table S1 is ``mm_prior_summary.py`` (run it after this), Figure 4 ``bias_overview_figure.py``.

    uv run --extra imaging python scripts/benchmark/paper_tables.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
IDEAL = Path("~/Desktop/ideal_ref").expanduser()
OUT = IDEAL / "paper_tables"
FWHM = "0.045"
SETS = {"six": IDEAL / "background_six_ways", "gauss": IDEAL / "background_six_ways_G3.85w25+G2.10w50",
        "lhbg": IDEAL / "background_six_ways_LHbg", "mmlit": IDEAL / "background_six_ways_MMlit"}
#: score label -> (rms key, fits CSV relative to the set); only arms whose CSV exists are scored
ARMS = {"MRSpecLAB, our basis": ("msl_ourbasis", "mrspeclab/mrspeclab_ourbasis_fits.csv"),
        "Osprey, our basis, ph0 = 0": ("osp_ph0fixed", "osprey_ph0fixed/osprey_ph0fixed_fits.csv"),
        "Osprey, our basis": ("osp_ourbasis", "osprey_ourbasis/osprey_ourbasis_fits.csv"),
        "Osprey default": (None, "osprey_default/osprey_default_fits.csv"),
        "ABfit, our basis": ("abf_ourbasis", "abfit/abfit_ourbasis_fits.csv")}
LABEL = {"LCModel": "SpectroSurfer", "MRSpecLAB, our basis": "MRSpecLAB",
         "Osprey, our basis, ph0 = 0": "Osprey-MRSI (ph0 fixed)", "Osprey, our basis": "Osprey-MRSI",
         "Osprey default": "Osprey-MRSI default (own basis)", "ABfit, our basis": "ABfit"}
BG = {"acc": "ACC (native)", "put": "Putamen (swapped in)", "wm75": "White matter (swapped in)",
      "g385w25g210w50": "Two Gaussians"}


def collect_priors(set_dir: Path) -> None:
    sys.path.insert(0, str(HERE.parent / "ideal_ref"))
    from mrs_core.lcmodel.tab import parse_tab
    rename = {"Cre": "Cr", "Pch": "PCh", "MYO": "mI", "ASP": "Asp", "ASC": "Asc"}   # mm_prior_fits.RENAME
    man = json.loads((set_dir / "benchmark_manifest.json").read_text())
    for arm_dir in sorted((set_dir / "priors").glob("*")) if (set_dir / "priors").is_dir() else []:
        rows = []
        for c in man["conditions"]:
            d = arm_dir / c["folder"]
            names = ["noiseless"] + [f"r{k:03d}" for k in range(c["n_draws"])]
            for k, n in enumerate(names):
                tab = d / f"{n}.tab"
                if not tab.exists():
                    continue
                rows += [f"{c['condition']},{k},{rename.get(x.metabolite, x.metabolite)},"
                         f"{x.concentration:.6g},{x.pct_sd / 100:.6g}" for x in parse_tab(tab).concentrations]
        (arm_dir / f"{arm_dir.name}_fits.csv").write_text(
            "condition,draw,metabolite,amplitude,relCRLB\n" + "\n".join(rows) + "\n")
        print(f"  {arm_dir.name}_fits.csv: {len(rows)} rows", flush=True)


def score(set_dir: Path) -> list[str]:
    arms = [(lab, set_dir / rel) for lab, (_, rel) in ARMS.items() if (set_dir / rel).exists()]
    out = set_dir / "alt_tables"
    out.mkdir(exist_ok=True)
    cmd = [sys.executable, str(HERE / "score_six_ways.py"), "--out", str(out)]
    for lab, path in arms:
        cmd += ["--osprey", f"{lab}={path}"]
    subprocess.run(cmd, check=True, env={**os.environ, "SIX_WAYS_SET": str(set_dir)},
                   capture_output=True)
    return [lab for lab, _ in arms]


def rms(set_dir: Path, labels: list[str]) -> dict:
    os.environ["SIX_WAYS_SET"] = str(set_dir)
    sys.path.insert(0, str(HERE))
    for m in [m for m in sys.modules if m == "background_residual_figure"]:
        del sys.modules[m]
    import background_residual_figure as b
    man = json.loads((set_dir / "benchmark_manifest.json").read_text())
    keys = ["lcm"] + [ARMS[lab][0] for lab in labels if ARMS[lab][0]]
    res = {}
    for c in [c["condition"] for c in man["conditions"] if c["condition"].endswith(FWHM)]:
        for k in keys:
            if not b.available(k):
                continue
            r = b.summarise(k, c, 30)
            w = (r["ppm"] > 1.8) & (r["ppm"] < 4.0)
            f = lambda x: float(np.sqrt(np.nanmean(x[w] ** 2)))  # noqa: E731
            res[f"{c}|{k}"] = dict(all=f(r["fit_all"] - r["true_all"]), bg=f(r["bg_err"]),
                                   met=f(r["met_err"]), misfit=float(r["misfit"]), **draw_aligned(b, k, c))
    (set_dir / "alt_tables" / f"rms_{FWHM}.json").write_text(json.dumps(res, indent=1))
    return res


def draw_aligned(b, key: str, cond: str, draws: int = 30) -> dict:
    """The same rms with the truth mapped into the fitter's frame on the MEAN OF THE DRAWS, not the noiseless
    fit. The noiseless fit can settle at another zero-order phase than the noisy draws (two Gaussians at 0.11.4:
    0 vs -8 deg), and the mapping then charges that phase difference to the fit as error."""
    bg, fw = cond.split("_fwhm")
    metab, back = b.truth_parts(bg, fw)
    nl, dr = b.curves(key, cond, draws)
    p = nl["ppm"]
    o = np.argsort(p)
    p = p[o]
    d0 = dr["data"].mean(axis=0)[o]
    to_f, misfit, _ = b.align(p, d0, b._spec(metab + back))
    norm = d0[(p > 2.95) & (p < 3.10)].max()
    m = lambda a: a.mean(axis=0)[o] / norm  # noqa: E731
    w = (p > 1.8) & (p < 4.0)
    f = lambda x: float(np.sqrt(np.nanmean(x[w] ** 2)))  # noqa: E731
    ta, tb = to_f(b._spec(metab + back)) / norm, to_f(b._spec(back)) / norm
    return dict(all_d=f(m(dr["fit"]) - ta), bg_d=f(m(dr["nonmet"]) - tb), met_d=f(m(dr["met"]) - (ta - tb)),
                misfit_d=float(misfit))


def table(sets, fitters, mets, with_all: bool) -> pd.DataFrame:
    rows = []
    for set_dir, bgs in sets:
        sc = pd.read_csv(set_dir / "alt_tables" / "six_ways_lcmodel_vs_osprey.csv")
        rm = json.loads((set_dir / "alt_tables" / f"rms_{FWHM}.json").read_text())
        for bg in bgs:
            cond = f"{bg}_fwhm{FWHM}"
            for fit in fitters:
                key = "lcm" if fit == "LCModel" else ARMS[fit][0]
                s = sc[(sc.condition == cond) & (sc.fitter == fit)].set_index("metabolite")
                if s.empty:
                    continue
                r = rm.get(f"{cond}|{key}", {}) if key else {}
                row = dict(background=BG.get(bg, bg), fitter=LABEL[fit])
                if with_all:
                    row["complete_fit"] = r.get("all", np.nan)
                row["background_err"] = r.get("bg", np.nan)
                if with_all:
                    row["metabolites_err"] = r.get("met", np.nan)
                    row["complete_fit_d"] = r.get("all_d", np.nan)
                row["background_err_d"] = r.get("bg_d", np.nan)
                if with_all:
                    row["metabolites_err_d"] = r.get("met_d", np.nan)
                for m in mets:
                    row[f"{m}_bias"] = s.bias.get(m, np.nan)
                    row[f"{m}_sd"] = s.sd.get(m, np.nan)
                rows.append(row)
    return pd.DataFrame(rows)


def write(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(OUT / f"{stem}.csv", index=False, float_format="%.4f")
    fmt = df.copy()
    for col in fmt.columns[2:]:
        fmt[col] = [("" if pd.isna(v) else (f"{v:+.2f}" if col.endswith("_bias") else f"{v:.3f}"))
                    for v in fmt[col]]
    lines = ["| " + " | ".join(fmt.columns) + " |", "|" + "---|" * len(fmt.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in fmt.itertuples(index=False)]
    (OUT / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / stem}.csv/.md")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    labels = {}
    for name, s in SETS.items():
        print(s.name, flush=True)
        collect_priors(s)
        labels[name] = score(s)
        if name != "mmlit":
            rms(s, labels[name])
    t1_fit = ["LCModel", "MRSpecLAB, our basis", "Osprey, our basis, ph0 = 0", "Osprey, our basis",
              "Osprey default", "ABfit, our basis"]
    write(table([(SETS["six"], ["acc", "put", "wm75"]), (SETS["gauss"], ["g385w25g210w50"])],
                t1_fit, ["Glx", "GSH", "GABA"], True), "table1")
    write(table([(SETS["lhbg"], ["acc", "put", "wm75"])],
                ["LCModel", "MRSpecLAB, our basis", "Osprey, our basis", "Osprey default", "ABfit, our basis"],
                ["Glx", "Glu", "Gly+mI", "tNAA", "GABA", "GSH"], False), "tableS2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
