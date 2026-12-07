"""Figure: recon benchmark round 2 -- precision and its honesty across 50 noise draws.

Reads recon_benchmark/draws/draws_summary.csv (recon_benchmark_draws.py). sim_cortical
series 9 (0.029 ppm, S/N x1/2). Absolute SDs, in metabolite / tCr units (RH: compare
precision on absolute SD, never %SD).
Arms: the recon benchmark's (recon varies, our LCModel chain fits) plus spant's native
pipeline (its recon + ABfit per voxel, averaged with our weights; spant_full_pipeline.py), and
the hybrid of spant's Hamming + zero-fill recon with ABfit on our regional sum (--recon zf).
a, c  empirical SD across draws (filled) and mean LCModel-reported SD (open), per arm
b, d  calibration = reported / empirical; 1 = honest, < 1 = overconfident. Bars: 95 %
      interval from the chi-square distribution of the empirical SD (n draws).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2

sys_path = Path(__file__).resolve().parent
OUT = Path.home() / "Desktop" / "ideal_ref" / "recon_benchmark" / "draws"
ARMS = [
    ("ss_default", "SpectroSurfer default", "#257de0", "o"),
    ("ss_matched", "SpectroSurfer, 16×16 no filter/ECC", "#00b894", "D"),
    ("spant_default", "spant default combine", "#f47230", "s"),
    ("spant_gls", "spant GLS combine", "#f2a600", "^"),
    ("spant_zf", "spant Hamming + zero-fill", "#ee7fac", "v"),
    # spant's native route (spant_full_pipeline.py): its recon + ABfit per voxel, then averaged
    ("abfit_avg_of_fits", "spant native (ABfit per voxel, averaged)", "#7b4fc9", "P"),
    # hybrid: spant Hamming + zero-fill recon, ABfit on our regional sum (--recon zf)
    ("abfit_fit_of_avg_zf", "hybrid: spant Hamming + ZF, ABfit on our sum", "#8c564b", "X"),
]
METS = [("NAA+NAAG", "tNAA"), ("GPC+Pch", "tCho"), ("Gly+MYO", "Gly+MYO"), ("Glu", "Glu"),
        ("Gln", "Gln"), ("GSH", "GSH")]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def _style(ax, y):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for yy in y[1::2]:
        ax.axhspan(yy - 0.5, yy + 0.5, color="#f6f6f6", zorder=0, lw=0)


def main() -> None:
    s = pd.read_csv(OUT / "draws_summary.csv")
    native = OUT / "full_spant" / "full_spant_summary.csv"
    if native.exists():
        f = pd.read_csv(native)
        s = pd.concat([s, f[f.arm == "abfit_avg_of_fits"]], ignore_index=True)
    hybrid = OUT / "full_spant_zf" / "full_spant_summary.csv"
    if hybrid.exists():
        f = pd.read_csv(hybrid)
        s = pd.concat([s, f[f.arm == "abfit_fit_of_avg_zf"]], ignore_index=True)
    n = int(s.n.median())
    lo_f, hi_f = np.sqrt((n - 1) / chi2.ppf(0.975, n - 1)), np.sqrt((n - 1) / chi2.ppf(0.025, n - 1))
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK})
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.6), sharey=True,
                            gridspec_kw={"wspace": 0.08, "hspace": 0.32})
    y = np.arange(len(METS))[::-1]
    off = np.linspace(0.3, -0.3, len(ARMS))
    letters = iter("abcd")
    for row, roi in zip(axs, ("acc", "wm75")):
        a, b = row
        for ax in row:
            _style(ax, y)
        b.axvline(1, color=MUTED, lw=0.8)
        for (arm, lab, col, mk), o in zip(ARMS, off):
            d = s[(s.arm == arm) & (s.structure == roi)].set_index("metabolite")
            for (m, _), yy in zip(METS, y):
                if m not in d.index:
                    continue
                r = d.loc[m]
                a.plot(r.empirical_sd, yy + o, marker=mk, color=col, ms=5.5, mec="white", mew=0.8,
                       ls="none", zorder=3, label=lab if m == METS[0][0] else None)
                a.plot(r.reported_sd, yy + o, marker=mk, mfc="none", mec=col, ms=5.5, mew=1.1,
                       ls="none", zorder=3)
                # calibration CI: reported / (empirical * [lo, hi])
                b.plot([r.reported_sd / (r.empirical_sd * hi_f), r.reported_sd / (r.empirical_sd * lo_f)],
                       [yy + o] * 2, color=col, lw=1.2, alpha=0.6, zorder=2)
                b.plot(r.calibration, yy + o, marker=mk, color=col, ms=5.5, mec="white", mew=0.8,
                       ls="none", zorder=3)
        a.set_xscale("log")
        a.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1])
        a.set_xticklabels(["0.005", "0.01", "0.02", "0.05", "0.1"])
        a.xaxis.set_minor_formatter(plt.NullFormatter())
        a.set_yticks(y, [nm for _, nm in METS])
        a.set_ylim(-0.6, len(METS) - 0.4)
        a.tick_params(axis="y", length=0)
        b.tick_params(axis="y", length=0)
        name = "ACC" if roi == "acc" else "wm75"
        a.set_title(f"{next(letters)}  {name}: SD, empirical (filled) vs reported (open)",
                    loc="left", fontsize=8.8, color=INK)
        b.set_title(f"{next(letters)}  {name}: reported / empirical", loc="left", fontsize=8.8,
                    color=INK)
    axs[1][0].set_xlabel("SD (metabolite / tCr)")
    axs[1][1].set_xlabel("Calibration (1 = honest, < 1 = overconfident)")
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02), fontsize=7.5)
    fig.text(0.01, 0.0, f"sim_cortical series 9 (0.029 ppm, S/N ×½), {n} noise draws. Recon arms: identical LCModel fitting "
             "downstream; spant native: ABfit per voxel, averaged with our weights;\nhybrid: ABfit on our regional sum. Bars: 95 % interval of the calibration from the empirical SD's chi-square.",
             fontsize=6.8, color=MUTED)
    fig.subplots_adjust(top=0.88, bottom=0.1, left=0.08, right=0.98)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"recon_benchmark_draws.{ext}", dpi=300, bbox_inches="tight")
    print(OUT / "recon_benchmark_draws.png")


if __name__ == "__main__":
    main()
