"""Figure: binary-mask (MIDAS-style) vs fraction-weighted regional sums (RH, 2026-11-16).

From ``binary_vs_weighted_regions.csv`` (``binary_vs_weighted_regions.py``): per region, one
point per sim series (8-13) for each rule. Panels share the region axis:
(a) sub-voxels summed, (b) target-tissue purity of the summed signal, (c) LCModel S/N,
(d) tNAA/tCr error against the pure target-tissue truth.

    uv run python scripts/benchmark/binary_vs_weighted_figure.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = Path("~/Desktop/ideal_ref/sim_cortical_nifti/binary_vs_weighted").expanduser()
REGIONS = ["acc", "cmidfront", "rmidfront", "supfront", "pcc", "wm75"]
RULES = [("weighted", "SpectroSurfer: every sub-voxel, weighted by its region fraction", "#2a78d6", "o"),
         ("weighted50", "Middle: the binary mask's voxels, weighted by their region fraction", "#1baf7a", "D"),
         ("binary", "Binary mask (Goryawala 2016): region ≥ 50 %, CSF ≤ 20 %, equal weights", "#eb6834", "s")]
INK, MUTED, GRID = "#212529", "#5c6773", "#e3e6ea"
PANELS = [("n_voxels", "a  Sub-voxels summed", "count (log)", True),
          ("purity", "b  Target-tissue share of the summed signal", "GM (wm75: WM) share", False),
          ("snr", "c  LCModel S/N of the summed spectrum", "S/N", False),
          ("err_tNAA", "d  tNAA/tCr error vs pure-tissue truth", "estimate − truth", False)]


def main() -> int:
    r = pd.read_csv(D / "binary_vs_weighted_regions.csv")
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4))
    rng = np.random.default_rng(0)
    for ax, (col, title, ylab, logy) in zip(axs.flat, PANELS):
        for k, (rule, label, colr, mk) in enumerate(RULES):
            sub = r[r.rule == rule]
            for i, reg in enumerate(REGIONS):
                v = sub[sub.region == reg][col].to_numpy()
                x = i + (k - 1) * 0.27 + rng.uniform(-0.05, 0.05, len(v))
                ax.plot(x, v, mk, color=colr, ms=6, mec="white", mew=0.8, alpha=0.9,
                        label=label if i == 0 else None, zorder=3)
                if len(v):
                    ax.hlines(np.median(v), i + (k - 1) * 0.27 - 0.11, i + (k - 1) * 0.27 + 0.11,
                              color=colr, lw=2, zorder=4)
                elif rule == "weighted50":
                    ax.text(i + 0.135, 0.93, "≥ 50 % rules:\nno voxel", transform=ax.get_xaxis_transform(),
                            ha="center", va="center", fontsize=7, color=MUTED)
        if logy:
            ax.set_yscale("log")
            ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        if col == "err_tNAA":
            ax.axhline(0, color=INK, lw=1, zorder=1)
        ax.set_xticks(range(len(REGIONS)), REGIONS)
        ax.set_xlim(-0.6, len(REGIONS) - 0.4)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.set_ylabel(ylab, fontsize=8.5, color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc="upper center", ncol=1, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    fig.text(0.01, 0.005, "Six simulated cortical grids (sim_cortical 8–13: S/N 1, ½, ⅓ × two linewidths); one point "
             "per series, bar = median. Same sub-voxel spectra, phase alignment,\nCre+PCr gate and LCModel CONTROL for "
             "all three rules: only the weights differ. Truth: pure GM (cortical regions) or WM (wm75). White-matter "
             "contamination raises cortical\ntNAA/tCr; the wm75 offset (−0.16) is a fit bias shared by all three.",
             fontsize=7.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(D / f"binary_vs_weighted_regions.{ext}", dpi=170)
    print("wrote", D / "binary_vs_weighted_regions.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
