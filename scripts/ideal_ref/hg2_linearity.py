"""2HG linearity and y-intercept from ``hg2_detectability.py`` fits (RH, 2026-12-14).

One panel per region x composition: fitted vs true 2HG (mean +/- SD of the draws per
level, per S/N), the identity line, and an ordinary least-squares line through all draws
(slope, intercept printed in the legend). A second fit over 2-5 mM only (CSV) tests
whether the intercept is just LCModel's non-negativity floor near 0 mM: it is not -- at
low S/N the 2-5 mM intercept is nearly the same, i.e. a constant additive offset across
the whole range (2HG absorbing noise/baseline), not curvature at the bottom.

    uv run python scripts/ideal_ref/hg2_linearity.py            # healthy, glioma
    uv run python scripts/ideal_ref/hg2_linearity.py --lipmm    # + the lipid/MM gliomas
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path.home() / "Desktop/ideal_ref/hg2"
REGION = {"wm75": "white matter (wm75)", "acc": "ACC"}
SNR_COLORS = {10: "#9ecae1", 20: "#6baed6", 40: "#2171b5", 80: "#08306b"}
OFFSET = {10: -0.12, 20: -0.04, 40: 0.04, 80: 0.12}  # x jitter so error bars don't overlap
COMP_TITLE = {"healthy": "healthy", "glioma": "glioma (metabolites only)",
              "glioma_lipmm": "glioma + lipid/MM\n(Lip13 0.5× NAA, MM ×1.5)",
              "glioma_lipmm_hi": "glioma + high lipid/MM\n(Lip13 2× NAA, MM ×2)"}


def ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lipmm", action="store_true",
                    help="add the lipid/MM glioma fits (hg2_fits_lipmm.csv)")
    a = ap.parse_args()
    d = pd.read_csv(OUT / "hg2_fits.csv")
    if a.lipmm:
        d = pd.concat([d, pd.read_csv(OUT / "hg2_fits_lipmm.csv")], ignore_index=True)
    comps = [c for c in COMP_TITLE if c in set(d.composition)]
    noisy = d[d.snr != "noiseless"].copy()
    noisy["snr"] = noisy.snr.astype(int)
    nl = d[d.snr == "noiseless"]
    regs = ("wm75", "acc")
    panels = [(r, c) for r in regs for c in comps]
    nrow = len(regs) if a.lipmm else 1
    fig, axes = plt.subplots(nrow, len(panels) // nrow, figsize=(4 * len(panels) // nrow, 4.6 * nrow),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    axes = axes.ravel()
    rows = []
    xs = np.array([0, 5.3])
    for ax, (reg, comp) in zip(axes, panels):
        ax.plot(xs, xs, color="0.6", lw=1, ls="--", label="identity", zorder=1)
        g0 = nl[(nl.region == reg) & (nl.composition == comp)].sort_values("hg2_mM")
        s, b = ols(g0.hg2_mM.to_numpy(), g0["2HG_mM"].to_numpy())
        ax.plot(g0.hg2_mM, g0["2HG_mM"], "o", ms=5, mfc="white", mec="0.25", mew=1.2,
                zorder=4, label=f"noiseless  slope {s:.2f}, int {b:+.2f}")
        rows.append(dict(region=reg, composition=comp, snr="noiseless", slope=s,
                         intercept=b, slope_2to5=np.nan, intercept_2to5=np.nan,
                         mean_at_0=float(g0[g0.hg2_mM == 0]["2HG_mM"].mean())))
        for snr, col in SNR_COLORS.items():
            g = noisy[(noisy.region == reg) & (noisy.composition == comp) & (noisy.snr == snr)]
            s, b = ols(g.hg2_mM.to_numpy(), g["2HG_mM"].to_numpy())
            hi = g[g.hg2_mM >= 2]
            s2, b2 = ols(hi.hg2_mM.to_numpy(), hi["2HG_mM"].to_numpy())
            st = g.groupby("hg2_mM")["2HG_mM"].agg(["mean", "std"])
            ax.errorbar(st.index + OFFSET[snr], st["mean"], yerr=st["std"], fmt="o", ms=5,
                        color=col, ecolor=col, elinewidth=1.2, capsize=2.5, zorder=3)
            ax.plot(xs, s * xs + b, color=col, lw=2, zorder=2,
                    label=f"noise S/N {snr}  slope {s:.2f}, int {b:+.2f}")
            rows.append(dict(region=reg, composition=comp, snr=snr, slope=s, intercept=b,
                             slope_2to5=s2, intercept_2to5=b2,
                             mean_at_0=float(st.loc[0.0, "mean"])))
        ax.set_title(f"{REGION[reg]}, {COMP_TITLE[comp]}", fontsize=10)
        ax.set_xlabel("true 2HG (mM)")
        ax.set_xlim(-0.4, 5.6)
        ax.set_xticks([0, 1, 2, 3, 5])
        ax.grid(color="0.92", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    for ax in axes[:: len(panels) // nrow]:
        ax.set_ylabel("fitted 2HG (mM), mean ± SD of 40 draws")
    fig.suptitle("2HG linearity, sLASER TE 30, LCModel (0.12.x defaults), slaser_30ms_37c_2HG "
                 "basis — lines: OLS through all draws, 0–5 mM\n"
                 "noise S/N = the healthy spectrum's LCModel S/N at that noise level (same noise in "
                 "every column; lipid raises LCModel's reported S/N)", fontsize=11)
    stem = "hg2_linearity_lipmm" if a.lipmm else "hg2_linearity"
    png = OUT / f"{stem}.png"
    fig.savefig(png, dpi=150)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"{stem}.csv", index=False, float_format="%.3f")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(png)


if __name__ == "__main__":
    main()
