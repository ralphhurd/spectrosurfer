"""Overall fit, background alone and metabolites alone vs the truth, one row per fitter (RH, 2026-11-27).

For an analytic-background set (``background_six_ways.py --gauss``; default the two-Gaussian
set, 25 Hz at 3.85 ppm + 50 Hz at 2.10 ppm), whose background no fitter was tuned on (the
measured backgrounds came from LCModel fits, a home advantage). All fitters use our basis:

* SpectroSurfer (LCModel, our control);
* MRSpecLAB, its default control;
* Osprey-MRSI, its default MRSI procedure forced to fit 0.2-4.3 ppm;
* Osprey-MRSI, its default MRSI procedure in its own 1.8-4.0 ppm window;
* the same with the zero-order phase pinned to 0 (``osprey_procedures/..._ph0fixed.json``),
  drawn when its export exists.

Columns: complete fit, fitted background (spline + the fitter's MM/lipid), fitted metabolites
(the sum of its metabolite basis components), each over the truth (black), with fitted - true
in a strip below. Mean over the draws, in units of the noiseless tCr peak height, the truth
mapped into each fitter's frame (scale, shift, phase) as in ``background_residual_figure.py``.

    uv run python scripts/benchmark/fit_decomposition_figure.py [--set DIR] [--fwhm 0.045]
    uv run python scripts/benchmark/fit_decomposition_figure.py --set ~/Desktop/ideal_ref/background_six_ways
        # the three measured backgrounds: one figure each
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_SET = Path("~/Desktop/ideal_ref/background_six_ways_G3.85w25+G2.10w50").expanduser()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", type=Path, default=Path(os.environ.get("SIX_WAYS_SET", DEFAULT_SET)))
    ap.add_argument("--fwhm", default="0.045")
    ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--rows", nargs="+", metavar="KEY",
                    help="fitter keys (background_residual_figure.FITTERS), one row each; default the five above")
    ap.add_argument("--suffix", default="", help="appended to the output name, e.g. _mmprior")
    a = ap.parse_args()
    os.environ["SIX_WAYS_SET"] = str(a.set.expanduser())     # before the import: it fixes SET
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import json

    import matplotlib
    matplotlib.use("Agg")

    import background_residual_figure as brf

    SET = brf.SET
    man = json.loads((SET / "benchmark_manifest.json").read_text())
    conds = [c["condition"] for c in man["conditions"] if c["condition"].endswith(f"_fwhm{a.fwhm}")]
    for cond in conds:                     # one figure per background (the measured set has three)
        label = next(c["background"] for c in man["conditions"] if c["condition"] == cond)
        figure(brf, SET, cond, label, a, single=len(conds) == 1)
    return 0


def figure(brf, SET, cond, label, a, single) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    rows = [("lcm", "SpectroSurfer (LCModel), our basis + our control"),
            ("msl_ourbasis", "MRSpecLAB, our basis + its control"),
            ("osp_wide_ourbasis", "Osprey-MRSI, our basis, fit 0.2–4.3 ppm"),
            ("osp_ourbasis", "Osprey-MRSI, our basis, its window 1.8–4.0 ppm"),
            ("osp_ph0fixed", "Osprey-MRSI, our basis, its window 1.8–4.0 ppm, ph0 fixed at 0")]
    colour = {k: c for k, _b, _l, c, _s in brf.FITTERS}
    if a.rows:
        long = {k: lab for k, _b, lab, _c, _s in brf.FITTERS}
        rows = [(k, long[k]) for k in a.rows]
    rows = [(k, t) for k, t in rows if brf.available(k)]
    res = {k: brf.summarise(k, cond, a.draws) for k, _ in rows}
    cols = [("fit_all", "true_all", "complete fit (metabolites + background)"),
            ("fit_bg", "true_bg", "background alone (spline + MM/lipid)"),
            ("fit_met", "true_met", "metabolites alone")]
    fig = plt.figure(figsize=(13, 3.1 * len(rows) + 0.9))
    outer = fig.add_gridspec(len(rows), 3, hspace=0.42, wspace=0.22)
    for i, (k, title) in enumerate(rows):
        r = res[k]
        for j, (fk, tk, ctitle) in enumerate(cols):
            g = outer[i, j].subgridspec(2, 1, height_ratios=[2.6, 1], hspace=0.06)
            ax, dx = fig.add_subplot(g[0]), fig.add_subplot(g[1])
            ax.plot(r["ppm"], r[tk], color=brf.INK, lw=1.0, ls=(0, (3, 2)), label="truth", zorder=4)
            ax.plot(r["ppm"], r[fk], color=colour[k], lw=1.2, label="fitted", zorder=3)
            d = r[fk] - r[tk]
            dx.plot(r["ppm"], d, color=colour[k], lw=1.0)
            dx.axhline(0, color=brf.INK, lw=0.7)
            rms = np.sqrt(np.nanmean(d[(r["ppm"] > 1.8) & (r["ppm"] < 4.0)] ** 2))
            dx.text(0.99, 0.92, f"rms {rms:.3f}", transform=dx.transAxes, ha="right", va="top",
                    fontsize=7, color=brf.MUTED)
            for x in (ax, dx):
                for lo, hi in brf.GLX_BAND:
                    x.axvspan(lo, hi, color="#eef1f4", zorder=0)
                x.set_xlim(4.2, 0.2)
                brf._style(x)
            ax.tick_params(labelbottom=False)
            dx.set_ylim(-0.25, 0.25)
            if j == 0:
                dx.set_ylabel("fitted − true", fontsize=7.5, color=brf.INK)
                ax.set_ylabel("× noiseless tCr height", fontsize=7.5, color=brf.INK)
            if i == len(rows) - 1:
                dx.set_xlabel("ppm", fontsize=8.5, color=brf.INK)
            ax.set_title((f"{title}\n" if j == 0 else (f"{label}\n" if j == 1 and i == 0 else "\n")) + f"{'abc'[j]}{i + 1}  {ctitle}",
                         loc="left", fontsize=8.5, color=brf.INK)
            if i == 0 and j == 0:
                ax.legend(loc="upper right", fontsize=7.5, frameon=False, labelcolor=brf.INK)
    fig.text(0.01, 0.004, f"{label}, FWHM {a.fwhm} ppm, S/N 35, ACC metabolites; mean over {a.draws} noise "
             "draws.\nTruth = the simulated noiseless spectrum and its two parts, mapped into each fitter's frame "
             "(scale, ppm shift, phase). Osprey curves are drawn over its fit window only.\nrms = fitted − true "
             "over 1.8–4.0 ppm. Gray bands: Glu/Gln (2.05–2.50, 3.70–3.80 ppm).",
             fontsize=7.5, color=brf.MUTED, va="bottom")
    fig.subplots_adjust(top=0.95, bottom=0.085, left=0.06, right=0.99)
    out = SET / "mrspeclab"
    name = f"fit_decomposition_ourbasis{a.suffix}_fwhm{a.fwhm}" if single else \
        f"fit_decomposition_ourbasis{a.suffix}_{cond.split('_fwhm')[0]}_fwhm{a.fwhm}"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=170)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


if __name__ == "__main__":
    raise SystemExit(main())
