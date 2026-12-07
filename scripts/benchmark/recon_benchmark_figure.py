"""Figure: recon benchmark round 1 (SpectroSurfer vs spant recon, sim_cortical 8-13).

Reads recon_benchmark/scores.csv (recon_benchmark.py). Downstream is identical for every
arm, so differences are the recon's.
a, b  regional bias vs truth in mM (acc, wm75): mean over the six conditions, the bar the
      range across them; common -3 to 4 mM axis (figure conventions).
c, d  acc regional LCModel S/N and FWHM for each of the six conditions.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path.home() / "Desktop" / "ideal_ref" / "recon_benchmark"
ARMS = [  # arm, label, colour (categorical slots 1-5, fixed order), marker
    ("ss_default", "SpectroSurfer default", "#257de0", "o"),
    ("ss_matched", "SpectroSurfer, 16×16 no filter/ECC", "#00b894", "D"),
    ("spant_default", "spant default combine", "#f47230", "s"),
    ("spant_gls", "spant GLS combine", "#f2a600", "^"),
    ("spant_zf", "spant Hamming + zero-fill", "#ee7fac", "v"),
]
METS = [("NAA+NAAG", "tNAA"), ("GPC+Pch", "tCho"), ("Gly+MYO", "Gly+MYO"), ("Glu", "Glu"),
        ("Gln", "Gln"), ("GSH", "GSH")]
CONDS = [(8, "0.029 ppm\nS/N ×1"), (9, "×½"), (10, "×⅓"), (11, "0.050 ppm\nS/N ×1"),
         (12, "×½"), (13, "×⅓")]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def _style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main() -> None:
    s = pd.read_csv(OUT / "scores.csv")
    s["series"] = s.session.str.rsplit("_", n=1).str[1].astype(int)
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK})
    fig = plt.figure(figsize=(7.4, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.25, 1), hspace=0.45, wspace=0.1)
    y = np.arange(len(METS))[::-1]
    off = np.linspace(0.3, -0.3, len(ARMS))
    for k, roi in enumerate(("acc", "wm75")):
        ax = fig.add_subplot(gs[0, k])
        _style(ax)
        for yy in y[1::2]:
            ax.axhspan(yy - 0.5, yy + 0.5, color="#f6f6f6", zorder=0, lw=0)
        ax.axvline(0, color=MUTED, lw=0.8)
        for (arm, lab, col, mk), o in zip(ARMS, off):
            d = s[(s.arm == arm) & (s.roi == roi)]
            for (m, _), yy in zip(METS, y):
                b = d[d.metabolite == m].bias_mM
                if b.empty:
                    continue
                ax.plot([b.min(), b.max()], [yy + o] * 2, color=col, lw=1.2, alpha=0.6, zorder=2)
                ax.plot(b.mean(), yy + o, marker=mk, color=col, ms=5.5, mec="white", mew=0.8,
                        ls="none", zorder=3, label=lab if m == METS[0][0] else None)
        ax.set_xlim(-3, 4)
        ax.set_ylim(-0.6, len(METS) - 0.4)
        ax.set_yticks(y, [n for _, n in METS] if k == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Bias vs truth (mM)")
        ax.set_title(f"{'ab'[k]}  {roi.upper() if roi == 'acc' else 'WM (wm75)'} regional bias",
                     loc="left", fontsize=9, color=INK)

    for k, (col_name, lab) in enumerate((("snr", "acc regional S/N (LCModel)"),
                                         ("fwhm", "acc regional FWHM (ppm)"))):
        ax = fig.add_subplot(gs[1, k])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        x = np.arange(len(CONDS))
        for (arm, _, col, mk), o in zip(ARMS, np.linspace(-0.24, 0.24, len(ARMS))):
            d = (s[(s.arm == arm) & (s.roi == "acc") & (s.metabolite == "NAA+NAAG")]
                 .set_index("series").reindex([c for c, _ in CONDS]))
            ax.plot(x + o, d[col_name], marker=mk, color=col, ms=5.5, mec="white", mew=0.8, ls="none")
        ax.set_xticks(x, [t for _, t in CONDS])
        ax.axvline(2.5, color=GRID, lw=1)
        ax.set_title(f"{'cd'[k]}  {lab}", loc="left", fontsize=9, color=INK)
        if col_name == "snr":
            ax.set_ylim(0, None)

    h, l = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01),
               fontsize=8)
    fig.text(0.01, 0.005, "sim_cortical series 8–13 (two linewidths × three S/N levels). Same LCModel "
             "basis/control, phantom-label segmentation, gates and regional sums for every arm; "
             "mM via the SVS tCr anchor.", fontsize=6.8, color=MUTED)
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.08, right=0.98)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"recon_benchmark_spant.{ext}", dpi=300, bbox_inches="tight")
    print(OUT / "recon_benchmark_spant.png")


if __name__ == "__main__":
    main()
