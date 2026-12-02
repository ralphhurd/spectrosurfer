"""Overview figure for Table 1: estimates against truth per metabolite, background and fitter (RH, 2026-12-01).

One panel per metabolite (Glx, GSH, GABA; own y-axis), its truth a horizontal line; within it the four backgrounds of Table 1 (ACC native, putamen and white matter swapped
in, two Gaussians); within each background one box per fitter spanning mean +/- SD of its
estimate over the 100 noise draws, with a tick at the mean. Same score files as Table 1
(``score_six_ways.py`` into ``<set>/alt_tables``), FWHM 0.045 ppm, S/N 35.

    uv run python scripts/benchmark/bias_overview_figure.py [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

IDEAL = Path("~/Desktop/ideal_ref").expanduser()
SETS = {"acc": "background_six_ways", "put": "background_six_ways", "wm75": "background_six_ways",
        "g385w25g210w50": "background_six_ways_G3.85w25+G2.10w50"}
BACKGROUNDS = [("acc", "ACC\n(native)"), ("put", "Putamen\n(swapped in)"), ("wm75", "White matter\n(swapped in)"),
               ("g385w25g210w50", "Two\nGaussians")]
#: score label -> legend label, colour (as background_residual_figure.FITTERS)
FITTERS = [("LCModel", "SpectroSurfer", "#2a78d6"), ("MRSpecLAB, our basis", "MRSpecLAB", "#008300"),
           ("Osprey, our basis, ph0 = 0", "Osprey-MRSI", "#b5179e"),
           ("ABfit, our basis", "ABfit", "#8c564b")]
METS = ("Glx", "GSH", "GABA")
INK, MUTED, GRID = "#212529", "#5c6773", "#e3e6ea"
MIN_H = 0.02


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=IDEAL / "mm_prior_summary")
    ap.add_argument("--fwhm", default="0.045")
    a = ap.parse_args()
    tabs = {s: pd.read_csv(IDEAL / s / "alt_tables" / "six_ways_lcmodel_vs_osprey.csv") for s in set(SETS.values())}

    fig, axes = plt.subplots(1, len(METS), figsize=(11, 4.6))
    w, gap_f, gap_b = 0.8, 0.25, 0.9
    for ax, m in zip(axes, METS):
        x, top = 0.0, 0.0
        for bg, blab in BACKGROUNDS:
            t = tabs[SETS[bg]]
            d = t[(t.condition == f"{bg}_fwhm{a.fwhm}") & (t.metabolite == m)].set_index("fitter")
            gx = x
            for fit, _lab, col in FITTERS:
                r = d.loc[fit]
                est, sd = r.truth + r.bias, r.sd
                top = max(top, est + sd)
                ax.add_patch(Rectangle((x, est - sd), w, 2 * sd, facecolor=col, edgecolor="white", lw=0.8,
                                       alpha=0.9, zorder=3))
                ax.plot([x - 0.05, x + w + 0.05], [est, est], color=INK, lw=1.0, zorder=4)
                x += w + gap_f
            ax.text((gx + x - gap_f) / 2, -0.035, blab, ha="center", va="top", fontsize=7.5, color=INK,
                    transform=ax.get_xaxis_transform())
            x += gap_b
        truth = float(tabs[SETS["acc"]].query("metabolite == @m").truth.iloc[0])
        ax.plot([-0.4, x - gap_b + 0.4], [truth, truth], color=INK, lw=1.1, zorder=2)
        ax.text(-0.35, truth, f"truth {truth:.2f}", ha="left", va="top", fontsize=7.5, color=MUTED,
                transform=ax.transData)
        ax.set_xlim(-0.6, x - gap_b + 0.5)
        ax.set_ylim(0, top * 1.08)
        ax.set_xticks([])
        ax.set_title(m, fontsize=10, color=INK, fontweight="bold")
        ax.set_ylabel(f"{m}, ratio to tCr", fontsize=8.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        for s_ in ("top", "right", "bottom"):
            ax.spines[s_].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.tick_params(colors=INK, labelsize=8)
    h = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="white") for _f, _l, c in FITTERS]
    fig.legend(h, [lab for _f, lab, _c in FITTERS], ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               frameon=False, fontsize=8.5, labelcolor=INK)
    fig.text(0.01, 0.01, f"ACC metabolites under each background, FWHM {a.fwhm} ppm, S/N 35; every fitter on the "
             "same metabolite basis. Box: mean ± SD of the estimate over 100 noise draws; dark tick: mean; "
             "line: truth.", fontsize=7, color=MUTED)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.86, bottom=0.17, wspace=0.28)
    a.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"bias_overview_table1.{ext}", dpi=200)
    print("wrote", a.out / "bias_overview_table1.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
