"""Paper 1, Fig. 2 (draft): where the phase correction sits, before vs after a sum.

Reads the sum-order runs (sim/sum_order.py) and the test-retest fits, and writes
a PNG. No subject images: simulation summaries and pooled test-retest ratios
only (V3-V8, cleared for figures).

    uv run --extra imaging python scripts/paper1/fig2_sum_order.py [OUT.png]
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

SIM = Path("~/Desktop/sim_calibration/sum_order").expanduser()
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/figures/fig2_sum_order_draft.png")

# Reference palette (dataviz skill): slots 1-3 in validated adjacent order,
# neutral grey for the no-ECC reference. Oracle = same hue + hatching.
GREY, BLUE, ORANGE, AQUA = "#8a8984", "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ARMS = [  # (kind, label, colour); display order keeps validated neighbours adjacent
    ("bs_none", "no ECC", GREY),
    ("bs_after", "C: after zero-fill (ZF-ECC)", BLUE),
    ("bs_before_interp", "B: acquired grid", ORANGE),
    ("bs_before_coil", "A: per coil", AQUA),
]
METS = ("Glu", "MYO", "NAA+NAAG")


def summary(cond):
    rows = list(csv.DictReader(open(SIM / cond / "calibration_summary.csv")))
    return {(r["arm"], r["estimator"], r["metabolite"]): float(r["calibration"]) for r in rows}


def noise(cond):
    return list(csv.DictReader(open(SIM / f"{cond}_noise" / "noise_structure.csv")))


def test_retest():
    """Pooled within-subject SD / default's, V3-V8, with bootstrap 95 % CI."""
    os.environ["TEST_RETEST_EXCLUDE"] = "V2"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test_retest"))
    from test_retest import PAIRS, _table

    regions = ("acc", "supfront", "cmidfront", "rmidfront", "wm75")
    mets = ("NAA", "Glu", "Gln", "MYO", "GPC+Pch")
    configs = [("fermi_pcoff", "per-coil ECC off"),
               ("fermi_pcpoly4e", "per-coil polynomial"),
               ("ecc64s_pcoff", "ECC at 64, per-coil off"),
               ("ecc64s_pcon", "ECC at 64, per-coil on")]
    vols = list(PAIRS)
    diff = {}
    for c in ("fermi_pcon", *[c for c, _ in configs]):
        for v, (a, b) in PAIRS.items():
            ta, tb = _table(c, a), _table(c, b)
            diff[(c, v)] = {(r, m): float(ta[(r, m)]["ratio_af"]) - float(tb[(r, m)]["ratio_af"])
                            for r in regions for m in mets if (r, m) in ta and (r, m) in tb}
    cells = [(r, m) for r in regions for m in mets
             if all((r, m) in diff[(c, v)] for c in ("fermi_pcon", *[c for c, _ in configs])
                    for v in vols)]

    def gm(c, vs):
        def wsd(cc, x):
            d = np.array([diff[(cc, v)][x] for v in vs])
            return np.sqrt(np.mean(d ** 2) / 2)
        r = [np.log(wsd(c, x) / wsd("fermi_pcon", x)) for x in cells]
        r = [x for x in r if np.isfinite(x)]
        return float(np.exp(np.mean(r)))
    rng = np.random.default_rng(0)
    out = []
    for c, label in configs:
        boots = [gm(c, list(rng.choice(vols, len(vols)))) for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append((label, gm(c, vols), lo, hi))
    return out


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def panel_label(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight="bold",
            color=INK, ha="right", va="bottom")


def schematic(ax):
    ax.set_axis_off()
    boxes = [("32 coils", 0.02), ("coil sum", 0.26), ("zero-fill\n(interpolation sum)", 0.50),
             ("sub-voxel fit /\nregion sum", 0.78)]
    for text, x in boxes:
        ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch(
            (x, 0.42), 0.18, 0.26, boxstyle="round,pad=0.01,rounding_size=0.02",
            fc="#f0efec", ec=INK2, lw=1))
        ax.text(x + 0.09, 0.55, text, ha="center", va="center", fontsize=8.5, color=INK)
    for x0, x1 in ((0.20, 0.26), (0.44, 0.50), (0.68, 0.78)):
        ax.annotate("", (x1, 0.55), (x0, 0.55),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    for (x, lab, col) in ((0.23, "A", AQUA), (0.47, "B", ORANGE), (0.73, "C", BLUE)):
        ax.plot([x, x], [0.78, 0.60], color=col, lw=1.5, zorder=1)
        ax.plot(x, 0.80, "o", ms=20, color=col, mec=SURF, mew=2, zorder=2)
        ax.text(x, 0.80, lab, ha="center", va="center", fontsize=9, color="white",
                fontweight="bold", zorder=3)
    ax.text(0.5, 0.20, "The same water-referenced phase correction e$^{-i\\varphi(t)}$ placed at A, "
            "B or C;\nphase estimated from each signal's own noisy water, or an oracle "
            "from the noiseless phantom (hatched).", ha="center", va="center", fontsize=8,
            color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def bars(ax, s8, s16):
    groups = [(cond_lab, s) for cond_lab, s in (("S/N 8", s8), ("S/N 16", s16))]
    width = 0.11
    xticks, xlabels = [], []
    x = 0
    for cond_lab, s in groups:
        for mi, m in enumerate(METS):
            base = x
            j = 0
            for kind, _, col in ARMS:
                for oracle in ((False,) if kind == "bs_none" else (False, True)):
                    k = kind + ("_oracle" if oracle else "")
                    v = s[(k, "voxel", m)]
                    ax.bar(base + j * (width + 0.015), v, width, color=col if not oracle else SURF,
                           edgecolor=col, hatch="////" if oracle else None, lw=1.2)
                    j += 1
            xticks.append(base + (j - 1) * (width + 0.015) / 2)
            xlabels.append(f"{'NAA' if m == 'NAA+NAAG' else m}\n{cond_lab}")
            x = base + j * (width + 0.015) + 0.25
    ax.axhline(1.0, color=INK, lw=1, ls=(0, (4, 3)))
    ax.set_title("per-voxel calibration (dashed line: 1 = honest)", fontsize=8, color=INK2,
                 loc="left")
    ax.set_xticks(xticks, xlabels, fontsize=7.5)
    ax.set_ylabel("reported SD / true SD (per voxel)", fontsize=8.5, color=INK)
    ax.set_ylim(0.8, 1.42)


def noise_panel(ax, rows):
    windows = list(dict.fromkeys(r["window_ms"] for r in rows))
    xs = np.arange(len(windows))
    for kind, label, col in ARMS:
        for oracle in ((False,) if kind == "bs_none" else (False, True)):
            k = kind + ("_oracle" if oracle else "")
            y = [float(r["adjacent_corr"]) for r in rows if r["kind"] == k]
            ax.plot(xs, y, color=col, lw=2, ls=(0, (3, 2)) if oracle else "-",
                    marker="o", ms=4.5, mfc=SURF if oracle else col, mec=col, mew=1.2)
    ax.set_xticks(xs, [f"{w} ms" for w in windows], fontsize=7.5)
    ax.set_ylabel("noise correlation, adjacent sub-voxels", fontsize=8.5, color=INK)
    ax.set_ylim(0.3, 0.82)
    lag = {r["kind"]: float(r["spectral_lag1"]) for r in rows}
    ax.text(0.02, 0.04, "spectral lag-1 correlation of the summed noise:\n"
            f"none {lag['bs_none']:+.2f}   C {lag['bs_after']:+.2f}   "
            f"A {lag['bs_before_coil']:+.2f} (oracle {lag['bs_before_coil_oracle']:+.2f})",
            transform=ax.transAxes, fontsize=7, color=INK2)
    ax.text(0.02, 0.30, "S/N 8 · dashed = oracle\n(B and A-oracle overlap)", transform=ax.transAxes,
            fontsize=7, color=INK2, ha="left", va="top")


def regional(ax, s8, s16):
    ests = ("voxel", "sum3x3", "sum5x5", "sum7x7")
    xs = np.arange(len(ests))
    for s, ls, lab in ((s8, "-", "S/N 8"), (s16, (0, (1, 1.5)), "S/N 16")):
        for kind, col in (("bs_none", GREY), ("bs_after", BLUE)):
            y = [s[(kind, e, "Glu")] for e in ests]
            ax.plot(xs, y, color=col, lw=2, ls=ls, marker="o", ms=4.5, mfc=col, mec=col)
        y = [s[("bs_after_oracle", e, "Glu")] for e in ests]
        ax.plot(xs, y, color=BLUE, lw=0, marker="o", ms=8, mfc="none", mec=BLUE, mew=1.2)
    ax.axhline(1.0, color=INK, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(xs, ["per voxel", "sum 3×3", "sum 5×5", "sum 7×7"], fontsize=7.5)
    ax.set_ylabel("reported SD / true SD, Glu", fontsize=8.5, color=INK)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=GREY, lw=2, label="no ECC"),
                       Line2D([], [], color=BLUE, lw=2, label="C: ZF-ECC"),
                       Line2D([], [], color=BLUE, lw=0, marker="o", ms=8, mfc="none",
                              label="C, oracle phase"),
                       Line2D([], [], color=INK2, lw=2, label="S/N 8"),
                       Line2D([], [], color=INK2, lw=2, ls=(0, (1, 1.5)), label="S/N 16")],
              fontsize=7, frameon=False, loc="upper left", ncol=2)
    ax.set_ylim(0.95, 1.85)


def forest(ax, tr):
    ys = np.arange(len(tr))[::-1]
    for y, (label, v, lo, hi) in zip(ys, tr):
        sig = hi < 1 or lo > 1
        ax.plot([lo, hi], [y, y], color=INK2, lw=2, solid_capstyle="round")
        ax.plot(v, y, "o", ms=7, color=INK if sig else SURF, mec=INK, mew=1.5)
        ax.text(hi + 0.02, y, f"{v:.2f}", va="center", fontsize=7.5, color=INK)
    ax.axvline(1.0, color=INK, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(ys, [t[0] for t in tr], fontsize=8)
    ax.set_xlabel("within-subject SD / current default's (V3–V8, 95 % CI)", fontsize=8.5,
                  color=INK)
    ax.set_xlim(0.6, 1.55)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.yaxis.grid(False)
    ax.set_title("in vivo test–retest (filled: 95 % CI excludes 1)",
                 fontsize=8, color=INK2, loc="left")
    ax.set_ylim(-0.6, len(tr) - 0.4)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    s8, s16 = summary("lw050_snr8"), summary("lw030_snr16")
    n8 = noise("lw050_snr8")
    tr = test_retest()
    fig = plt.figure(figsize=(13, 8.2), facecolor=SURF)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.42, wspace=0.55,
                          left=0.06, right=0.98, top=0.86, bottom=0.08)
    axa = fig.add_subplot(gs[0, :2]); schematic(axa); panel_label(axa, "a")
    axb = fig.add_subplot(gs[0, 2]); style(axb); bars(axb, s8, s16); panel_label(axb, "b")
    axc = fig.add_subplot(gs[1, 0]); style(axc); noise_panel(axc, n8); panel_label(axc, "c")
    axd = fig.add_subplot(gs[1, 1]); style(axd); regional(axd, s8, s16); panel_label(axd, "d")
    axe = fig.add_subplot(gs[1, 2]); style(axe); forest(axe, tr); panel_label(axe, "e")
    handles = [Patch(fc=c, ec=c, label=l) for _, l, c in ARMS]
    handles.append(Patch(fc=SURF, ec=INK2, hatch="////", label="oracle phase"))
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Fig. 2 (draft) — A phase correction is neutral per voxel only after the last sum",
                 x=0.06, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.text(0.06, 0.012, "Multi-coil phantom (32 channels, testcsi53 truth), 100 draws; "
             "absolute calibration (1 = honest). b–d: SIMULATED. e: in vivo, 6 volunteers.",
             fontsize=7.5, color=INK2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, facecolor=SURF)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
