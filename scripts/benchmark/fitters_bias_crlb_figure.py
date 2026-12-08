"""Bias and CRLB honesty of every fitter on the six-ways sims (RH, 2026-11-16).

Inputs (``background_six_ways/mrspeclab/``): ``six_ways_lcmodel_vs_osprey.csv`` from
``score_six_ways.py`` (all arms) and ``crlb_honesty.csv`` from ``crlb_honesty.py``.

* top: mean bias over the 6 conditions x 100 draws (estimate - truth, ratio to tCr);
  the vertical line spans the best to the worst condition.
* bottom: CRLB honesty = median reported absolute SD / SD over the draws (log axis);
  1 = honest, < 1 the fitter's CRLB understates the real scatter.

MRSpecLAB with our basis AND our control reproduces SpectroSurfer exactly (same
LCModel), so it is not drawn.

    uv run python scripts/benchmark/fitters_bias_crlb_figure.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = Path("~/Desktop/ideal_ref/background_six_ways/mrspeclab").expanduser()
#: (bias-table name, honesty-table name, legend label, colour, marker); palette slots 1-6
FITTERS = [("LCModel", "SpectroSurfer (LCModel)", "SpectroSurfer (LCModel, our basis + control)", "#2a78d6", "o"),
           ("Osprey default", "Osprey default", "Osprey-MRSI default (its GE basis)", "#eb6834", "s"),
           ("Osprey, our basis", "Osprey, our basis", "Osprey-MRSI, our basis", "#1baf7a", "D"),
           ("Osprey matched", "Osprey matched", "Osprey-MRSI, our basis + LCModel-matched settings", "#eda100", "^"),
           ("MRSpecLAB default", "MRSpecLAB default", "MRSpecLAB default (its 3 T PRESS TE 35 basis + default control)", "#e87ba4", "v"),
           ("MRSpecLAB, our basis", "MRSpecLAB, our basis", "MRSpecLAB, our basis + its default control", "#008300", "P")]
BIAS_METS = ["tNAA", "tCho", "Glu", "Gln", "Glx", "Gly+mI", "GABA", "GSH", "PE", "Tau", "Asp", "Asc"]
#: benchmark figures report Gly+MYO, not myo-inositol alone: the fitters do not separate Gly from
#: myo-inositol reliably (RH, 2026-12-06). It is NOT Ins, so it is labelled as what it is.
SHOWN = {"Gly+mI": "Gly+MYO"}
HON_METS = ["NAA", "Cr", "PCr", "GPC", "Glu", "Gln", "mI", "GABA", "GSH"]
INK, MUTED, GRID = "#212529", "#5c6773", "#e3e6ea"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main() -> int:
    bias = pd.read_csv(D / "six_ways_lcmodel_vs_osprey.csv")
    hon = pd.read_csv(D / "crlb_honesty.csv")
    truth = bias.groupby("metabolite").truth.first()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11.5, 8.2), gridspec_kw=dict(height_ratios=[1.15, 1]))
    w = 0.8 / len(FITTERS)

    for j, (bname, _h, label, col, mk) in enumerate(FITTERS):
        sub = bias[bias.fitter == bname]
        x = np.arange(len(BIAS_METS)) + (j - (len(FITTERS) - 1) / 2) * w
        g = sub.groupby("metabolite").bias
        mean, lo, hi = (g.mean().reindex(BIAS_METS), g.min().reindex(BIAS_METS), g.max().reindex(BIAS_METS))
        a1.vlines(x, lo, hi, color=col, lw=2, alpha=0.55, zorder=2)
        a1.plot(x, mean, mk, color=col, ms=6.5, mec="white", mew=1.0, zorder=3, label=label)
    a1.axhline(0, color=INK, lw=1, zorder=1)
    a1.axhspan(-0.1, 0.1, color="#eef1f4", zorder=0)
    a1.set_xticks(range(len(BIAS_METS)), [f"{SHOWN.get(m, m)}\n{truth.get(m, np.nan):.2f}" for m in BIAS_METS])
    a1.set_ylabel("bias: estimate − truth\n(ratio to tCr)", color=INK, fontsize=9)
    a1.set_xlim(-0.6, len(BIAS_METS) - 0.4)
    _style(a1)
    a1.set_title("a  Bias, six simulated single-voxel conditions × 100 noise draws "
                 "(marker = mean, line = best to worst condition; gray band ±0.1; x labels: truth)",
                 loc="left", fontsize=9.5, color=INK)

    for j, (_b, hname, label, col, mk) in enumerate(FITTERS):
        sub = hon[hon.fitter == hname]
        x = np.arange(len(HON_METS)) + (j - (len(FITTERS) - 1) / 2) * w
        g = sub.groupby("metabolite").honesty
        med, lo, hi = (g.median().reindex(HON_METS), g.min().reindex(HON_METS), g.max().reindex(HON_METS))
        a2.vlines(x, lo, hi, color=col, lw=2, alpha=0.55, zorder=2)
        a2.plot(x, med, mk, color=col, ms=6.5, mec="white", mew=1.0, zorder=3)
    a2.set_yscale("log")
    a2.axhline(1, color=INK, lw=1, zorder=1)
    a2.axhspan(0.8, 1.25, color="#eef1f4", zorder=0)
    a2.set_ylim(0.1, 10)
    a2.set_yticks([0.1, 0.25, 0.5, 1, 2, 4, 10], ["0.1", "0.25", "0.5", "1", "2", "4", "10"])
    a2.set_xticks(range(len(HON_METS)), [{"mI": "MYO"}.get(m, m) for m in HON_METS])
    a2.set_xlim(-0.6, len(HON_METS) - 0.4)
    a2.set_ylabel("CRLB honesty: reported SD ÷\nSD over draws (log)", color=INK, fontsize=9)
    a2.text(len(HON_METS) - 0.45, 6.5, "conservative (CRLB too large)", ha="right", fontsize=8, color=MUTED)
    a2.text(len(HON_METS) - 0.45, 0.13, "overconfident (CRLB too small)", ha="right", fontsize=8, color=MUTED)
    _style(a2)
    a2.set_title("b  CRLB honesty (marker = median over the 6 conditions, line = range; gray band 0.8–1.25)",
                 loc="left", fontsize=9.5, color=INK)

    fig.legend(*a1.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    fig.text(0.01, 0.005, "Truth: ACC, putamen and wm75 measured backgrounds × 2 linewidths, built with our measured "
             "37 °C sLASER TE 30 basis (an LCModel home advantage).\nMRSpecLAB with our basis + our control "
             "equals SpectroSurfer exactly (not drawn). Osprey default has no Gln/GPC CRLB rows. Gly+MYO is reported because the fitters do not separate Gly from myo-inositol reliably; panel b shows MYO alone (a sum has no single CRLB).",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(D / f"fitters_bias_crlb_honesty.{ext}", dpi=170)
    print("wrote", D / "fitters_bias_crlb_honesty.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
