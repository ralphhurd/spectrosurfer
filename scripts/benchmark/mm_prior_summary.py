"""Does a measured MM prior improve the metabolite / background separation? (RH, 2026-11-28)

Every fitter with our basis, without and with a measured MM prior replacing its own MM
model (``mm_basis/mm_priors.py``: Landheer 2020; Osprey's Philips PCC / CSO), on five truths:
the two-Gaussian background (no fitter tuned on it), the measured ACC, putamen and wm75
backgrounds (LCModel-made), and a measured-MM-only background (the Landheer spectrum: the
best case for the Landheer prior, a mismatch for the Philips ones).

Per truth and arm, at one linewidth: rms of fitted - true over 1.8-4.0 ppm for the complete
fit, the background and the metabolites (``background_residual_figure.summarise``, mean of 30
draws, x noiseless tCr height) and the bias of each metabolite's ratio to tCr (100 draws).

Writes ``~/Desktop/ideal_ref/mm_prior_summary/mm_prior_summary.{csv,png,pdf}``.

    uv run python scripts/benchmark/mm_prior_summary.py [--fwhm 0.045]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
IDEAL = Path("~/Desktop/ideal_ref").expanduser()
SETS = {"two Gaussians": IDEAL / "background_six_ways_G3.85w25+G2.10w50",
        "measured MM (Landheer)": IDEAL / "background_six_ways_MMlit",
        "ACC": IDEAL / "background_six_ways",
        "putamen": IDEAL / "background_six_ways",
        "white matter": IDEAL / "background_six_ways"}
BG_OF = {"ACC": "acc", "putamen": "put", "white matter": "wm75"}
PRIORS = ("none", "lit", "pcc", "cso")
#: family -> prior -> fitter key (background_residual_figure.FITTERS)
ARMS = {"SpectroSurfer": {"none": "lcm", **{p: f"pri_ss002_{p}" for p in PRIORS[1:]}},
        "SpectroSurfer, DKNTMN 0.15": {"none": "pri_ss015_none", **{p: f"pri_ss015_{p}" for p in PRIORS[1:]}},
        "MRSpecLAB": {"none": "msl_ourbasis", **{p: f"msl_ourbasis_mm{p}" for p in PRIORS[1:]}},
        "Osprey-MRSI": {"none": "osp_ourbasis", **{p: f"osp_mm{p}" for p in PRIORS[1:]}},
        #: spant ABfit (abfit_six_ways.R): prior replaces its simulated MM09-MM20, lipids kept
        "ABfit": {"none": "abf_ourbasis", **{p: f"abf_ourbasis_mm{p}" for p in PRIORS[1:]}}}
TICK = ("SS\n0.02", "SS\n0.15", "MRSpec-\nLAB", "Osprey", "ABfit")
METS = ("Glx", "Glu", "Gln", "GABA", "tNAA", "mI", "GSH", "tCho")


def fits_csv(SET: Path, key: str) -> Path | None:
    src, arm = key.split("_", 1)
    return {"pri": SET / "priors" / arm / f"{arm}_fits.csv",
            "msl": SET / "mrspeclab" / f"mrspeclab_{arm}_fits.csv",
            "osp": SET / f"osprey_{arm}" / f"osprey_{arm}_fits.csv",
            "abf": SET / "abfit" / f"abfit_{arm}_fits.csv"}[src]


import paper_tables as pt  # noqa: E402


def score(set_dir: Path, fwhm: str, draws: int) -> list[dict]:
    os.environ["SIX_WAYS_SET"] = str(set_dir)
    import background_residual_figure as brf
    import score_six_ways as ssw
    brf, ssw = importlib.reload(brf), importlib.reload(ssw)        # both fix SET at import
    man = json.loads((set_dir / "benchmark_manifest.json").read_text())
    truth = {m: sum(man["truth_ratio_to_tcr"].get(p, 0.0) for p in parts) for m, (_, _, parts) in ssw.SHOW.items()}
    lcm = ssw.lcmodel_ratios(man)
    rows = []
    for name, sd in SETS.items():
        if sd != set_dir:
            continue
        conds = [c["condition"] for c in man["conditions"] if c["condition"].endswith(f"_fwhm{fwhm}")
                 and (name not in BG_OF or c["condition"].startswith(BG_OF[name] + "_"))]
        cond = conds[0]
        for fam, arms in ARMS.items():
            for prior, key in arms.items():
                if not brf.available(key) or (key != "lcm" and not fits_csv(set_dir, key).is_file()):
                    print(f"  missing {name} {key}")
                    continue
                r = brf.summarise(key, cond, draws)
                k = (r["ppm"] > 1.8) & (r["ppm"] < 4.0)
                rms = {f"rms_{n}": float(np.sqrt(np.nanmean((r[f] - r[t])[k] ** 2)))
                       for n, f, t in (("complete", "fit_all", "true_all"), ("background", "fit_bg", "true_bg"),
                                       ("metabolites", "fit_met", "true_met"))}
                # the same rms with the truth mapped on the mean of the draws (paper_tables.draw_aligned)
                rms.update({f"rms_{n}_d": v for n, v in zip(("complete", "background", "metabolites"),
                            (lambda d: (d["all_d"], d["bg_d"], d["met_d"]))(pt.draw_aligned(brf, key, cond, draws)))})
                rat = lcm if key == "lcm" else ssw.osprey_ratios(fits_csv(set_dir, key))
                rat = rat[(rat.condition == cond) & (rat.draw > 0)]
                bias = {f"bias_{m}": float(rat[rat.metabolite == m].ratio.mean() - truth[m]) for m in METS}
                rows.append(dict(truth=name, condition=cond, family=fam, prior=prior, key=key,
                                 n_draws=int(rat.draw.nunique()), **rms, **bias))
                print(f"  {name:24s} {fam:28s} {prior:5s} bg {rms['rms_background']:.3f}  "
                      f"Glx {bias['bias_Glx']:+.2f}", flush=True)
    return rows


def figure(df: pd.DataFrame, out: Path, fwhm: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    truths = list(SETS)
    fams = list(ARMS)
    marker = {"none": ("o", "#212529"), "lit": ("s", "#2a78d6"), "pcc": ("^", "#7b4fc9"), "cso": ("v", "#eb6834")}
    plabel = {"none": "no prior (own MM model)", "lit": "Landheer MM prior", "pcc": "Philips PCC MM prior",
              "cso": "Philips CSO MM prior"}
    metrics = (("rms_background", "background error\n(rms, × tCr height)", (0, None)),
               ("rms_complete", "complete-fit error\n(rms, × tCr height)", (0, None)),
               ("bias_Glx", "Glx bias\n(ratio to tCr)", None),
               ("bias_GABA", "GABA bias\n(ratio to tCr)", None))
    fig, axes = plt.subplots(len(metrics), len(truths), figsize=(15, 9.6), sharey="row")
    for i, (col, ylab, ylim) in enumerate(metrics):
        for j, t in enumerate(truths):
            ax = axes[i, j]
            d = df[df.truth == t]
            for x, fam in enumerate(fams):
                for q, p in enumerate(PRIORS):
                    v = d[(d.family == fam) & (d.prior == p)][col]
                    if v.empty:
                        continue
                    m, c = marker[p]
                    ax.plot(x + (q - 1.5) * 0.15, v.iloc[0], m, color=c, ms=6, mec="white", mew=0.6, zorder=3)
            if col.startswith("bias"):
                ax.axhline(0, color="#212529", lw=0.8)
            ax.set_xticks(range(len(fams)), TICK if i == len(metrics) - 1 else [], fontsize=7.5)
            ax.grid(axis="y", color="#e3e6ea", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=7.5)
            if ylim:
                ax.set_ylim(*ylim)
            if i == 0:
                ax.set_title(t, fontsize=9.5, loc="left")
            if j == 0:
                ax.set_ylabel(ylab, fontsize=8.5)
    h = [plt.Line2D([], [], ls="", marker=marker[p][0], color=marker[p][1], ms=6, label=plabel[p]) for p in PRIORS]
    fig.legend(handles=h, ncol=4, loc="upper center", frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.01, 0.005, f"SS = SpectroSurfer at DKNTMN 0.02 or 0.15. ACC metabolites under each truth background, FWHM {fwhm} ppm, S/N 35; all fitters with our "
             "basis.\nA prior replaces the fitter's own MM model (lipids kept in LCModel; Osprey fits it as a basis "
             "column, its window 1.8–4.0 ppm). rms over 1.8–4.0 ppm, mean of 30 draws; bias from 100 draws.",
             fontsize=7.5, color="#5c6773")
    fig.tight_layout(rect=(0, 0.035, 1, 0.965))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"mm_prior_summary.{ext}", dpi=160)
    print("wrote", out / "mm_prior_summary.png")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fwhm", default="0.045")
    ap.add_argument("--draws", type=int, default=30)
    a = ap.parse_args()
    out = IDEAL / "mm_prior_summary"
    out.mkdir(exist_ok=True)
    rows = []
    for set_dir in dict.fromkeys(SETS.values()):
        print(set_dir.name, flush=True)
        rows += score(set_dir, a.fwhm, a.draws)
    df = pd.DataFrame(rows)
    df.to_csv(out / "mm_prior_summary.csv", index=False, float_format="%.4f")
    figure(df, out, a.fwhm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
