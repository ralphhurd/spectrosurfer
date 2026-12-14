"""Summarize ``hg2_detectability.py``: table + figure (RH, 2026-12-14).

Per region x composition x S/N x true 2HG:

* mean, SD (absolute, mM) and median of the 2HG estimate;
* the fraction "detected" by LCModel's usual rule (%SD <= 20; also <= 30) -- and the
  same fraction at 0 mM, which is the FALSE-POSITIVE rate of that rule;
* a threshold set at the 95th percentile of the 0 mM estimates (5 % false positives
  by construction) and the power against it;
* crosstalk: mean change of Glu, Gln, GABA, GSH (mM) from the 0 mM fits.

    uv run python scripts/ideal_ref/hg2_summary.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path.home() / "Desktop/ideal_ref/hg2"
NEIGHBORS = ("Glu", "Gln", "GABA", "GSH")
REGION = {"wm75": "white matter (wm75)", "acc": "ACC"}
#: Sequential single hue, light -> dark with S/N.
SNR_COLORS = {10: "#9ecae1", 20: "#6baed6", 40: "#2171b5", 80: "#08306b"}


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    noisy = d[d.snr != "noiseless"].copy()
    noisy["snr"] = noisy.snr.astype(int)
    sd = noisy["2HG_sd"].where(noisy["2HG_sd"] < 999)
    noisy["det20"] = (sd <= 20) & (noisy["2HG_mM"] > 0)
    noisy["det30"] = (sd <= 30) & (noisy["2HG_mM"] > 0)
    rows = []
    for (reg, comp, snr), g in noisy.groupby(["region", "composition", "snr"]):
        zero = g[g.hg2_mM == 0]
        thr = float(np.percentile(zero["2HG_mM"], 95))
        base = {m: zero[f"{m}_mM"].mean() for m in NEIGHBORS}
        for mm, h in g.groupby("hg2_mM"):
            rows.append(dict(region=reg, composition=comp, snr=snr, hg2_true=mm,
                             snr_fit=h.snr_fit.median(), n=len(h),
                             mean=h["2HG_mM"].mean(), sd=h["2HG_mM"].std(ddof=1),
                             median=h["2HG_mM"].median(),
                             gt0=(h["2HG_mM"] > 0).mean(),
                             det20=h.det20.mean(), det30=h.det30.mean(),
                             median_pct_sd=h["2HG_sd"].where(h["2HG_sd"] < 999).median(),
                             thr95=thr, power95=(h["2HG_mM"] > thr).mean(),
                             **{f"d_{m}": h[f"{m}_mM"].mean() - base[m] for m in NEIGHBORS}))
    return pd.DataFrame(rows)


def figure(s: pd.DataFrame, nl: pd.DataFrame) -> Path:
    regs = [r for r in ("wm75", "acc") if r in set(s.region)]
    comps = ["healthy", "glioma"]
    fig, axes = plt.subplots(3, len(regs) * 2, figsize=(4.0 * len(regs) * 2, 10.5),
                             squeeze=False, constrained_layout=True)
    for j, (reg, comp) in enumerate([(r, c) for r in regs for c in comps]):
        g = s[(s.region == reg) & (s.composition == comp)]
        n = nl[(nl.region == reg) & (nl.composition == comp)]
        ax = axes[0, j]
        lim = max(g.hg2_true) + 0.5
        ax.plot([0, lim], [0, lim], color="0.6", lw=1, ls=":")
        ax.plot(n.hg2_mM, n["2HG_mM"], "k-", lw=1.5, label="noiseless")
        for k, (snr, h) in enumerate(g.groupby("snr")):
            off = (k - 1.5) * 0.06
            ax.errorbar(h.hg2_true + off, h["mean"], yerr=h["sd"], fmt="o-", ms=4, lw=1.2,
                        capsize=2, color=SNR_COLORS[snr], label=f"S/N {snr}")
        ax.set(xlabel="true 2HG (mM)", ylabel="fitted 2HG (mM), mean ± SD",
               title=f"{REGION[reg]}, {comp}")
        ax.axvspan(2, 3, color="#fdd0a2", alpha=0.35, lw=0)
        ax.set_xlim(-0.3, lim)
        ax = axes[1, j]
        for snr, h in g.groupby("snr"):
            ax.plot(h.hg2_true, 100 * h.det20, "o-", ms=4, color=SNR_COLORS[snr])
            ax.plot(h.hg2_true, 100 * h.det30, "^:", ms=3.5, color=SNR_COLORS[snr])
            ax.plot(h.hg2_true, 100 * h.power95, "s--", ms=3.5, color=SNR_COLORS[snr], alpha=0.8)
        ax.axvspan(2, 3, color="#fdd0a2", alpha=0.35, lw=0)
        ax.set(xlabel="true 2HG (mM)", ylabel="% of draws detected", ylim=(-3, 103))
        ax.set_title("— %SD≤20   ··· %SD≤30   -- >95th pct at 0 mM", fontsize=9)
        ax = axes[2, j]
        three = g[g.hg2_true == 3.0].sort_values("snr")
        x = np.arange(len(NEIGHBORS))
        for k, (_, r) in enumerate(three.iterrows()):
            ax.bar(x + (k - 1.5) * 0.2, [r[f"d_{m}"] for m in NEIGHBORS], 0.18,
                   color=SNR_COLORS[int(r.snr)])
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xticks(x, NEIGHBORS)
        ax.set(ylabel="change vs 0 mM (mM)", title="crosstalk at 3 mM 2HG")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(l), frameon=False)
    fig.suptitle("2HG detectability, sLASER TE 30, LCModel (0.12.0 defaults) with "
                 "slaser_30ms_37c_2HG.basis; 40 noise draws per point; shaded = 2–3 mM",
                 fontsize=11)
    p = OUT / "hg2_detectability.png"
    fig.savefig(p, dpi=140)
    return p


def main() -> None:
    d = pd.read_csv(OUT / "hg2_fits.csv")
    s = summarize(d)
    s.to_csv(OUT / "hg2_summary.csv", index=False)
    nl = d[d.snr == "noiseless"]
    pd.set_option("display.width", 220)
    cols = ["region", "composition", "snr", "snr_fit", "hg2_true", "mean", "sd", "median_pct_sd",
            "gt0", "det20", "det30", "thr95", "power95", "d_Glu", "d_Gln", "d_GABA", "d_GSH"]
    print(s[cols].round(3).to_string(index=False))
    print("wrote", figure(s, nl))


if __name__ == "__main__":
    main()
