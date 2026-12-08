"""Figure: ACC test-retest repeatability, MRSI vs SVS vs their mean (V3-V8).

Reads ``gate/gate_repeatability.csv`` (acc_gate_quality.py + the gate repeatability step):
every session's MRSI acc fit re-summed at the same tissue% gate, one row per gate.
Left column: within-subject SD (absolute, metabolite/tCr; log axis so all metabolites
share it). Right column: ICC(1,1).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path.home() / "Desktop" / "ideal_ref" / "testretest_acc_mrsi_vs_svs"
MODS = [("MRSI", "#257de0", "o"), ("SVS", "#f47230", "s"), ("MRSI+SVS", "#00b894", "D")]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def _style(ax, y):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for yy in y[1::2]:
        ax.axhspan(yy - 0.5, yy + 0.5, color="#f6f6f6", zorder=0, lw=0)


def main() -> None:
    r = pd.read_csv(OUT / "gate" / "gate_repeatability.csv")
    gates = sorted(r.gate.unique())
    mets = list(dict.fromkeys(r.metabolite))[::-1]          # top-to-bottom as in the table
    y = np.arange(len(mets))
    off = {m: d for (m, _, _), d in zip(MODS, (0.22, 0.0, -0.22))}

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK})
    fig, axs = plt.subplots(len(gates), 2, figsize=(7.2, 3.0 * len(gates) + 0.6), sharey=True,
                            sharex="col", gridspec_kw={"wspace": 0.08, "hspace": 0.28})
    letters = iter("abcdefgh")
    for row, gate in zip(axs, gates):
        a, b = row
        for ax in row:
            _style(ax, y)
        g = r[r.gate == gate]
        for mod, col, mk in MODS:
            d = g[g.modality == mod].set_index("metabolite").reindex(mets)
            kw = dict(color=col, marker=mk, ms=6.5, ls="none", mec="white", mew=1.0, label=mod, zorder=3)
            a.plot(d.sw, y + off[mod], **kw)
            b.plot(d.icc, y + off[mod], **kw)
        a.set_title(f"{next(letters)}  Test-retest SD, MRSI tissue gate > {gate:g}",
                    loc="left", fontsize=9.5, color=INK)
        b.set_title(f"{next(letters)}  ICC, MRSI tissue gate > {gate:g}",
                    loc="left", fontsize=9.5, color=INK)
        a.set_yticks(y, mets)
        a.set_ylim(-0.6, len(mets) - 0.4)
        b.axvline(0, color=MUTED, lw=0.8)
        b.tick_params(axis="y", length=0)

    a, b = axs[-1]
    a.set_xscale("log")
    a.set_xticks([0.01, 0.02, 0.05, 0.1])
    a.set_xticklabels(["0.01", "0.02", "0.05", "0.1"])
    a.xaxis.set_minor_formatter(plt.NullFormatter())
    a.set_xlabel("Within-subject SD (metabolite / tCr), lower is better")
    b.set_xlim(-0.6, 1.0)
    b.set_xlabel("ICC(1,1), higher is better")

    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "ACC, V3–V8 (6 test-retest pairs; all 12 MRSI sessions re-summed at the "
             "stated gate). Ratios to each modality's own tCr; MRSI+SVS = per-session mean of the two.",
             fontsize=7.2, color=MUTED)
    fig.subplots_adjust(top=0.92, bottom=0.1, left=0.08, right=0.98)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"acc_mrsi_svs_repeatability_gates.{ext}", dpi=300, bbox_inches="tight")
    print(OUT / "acc_mrsi_svs_repeatability_gates.png")


if __name__ == "__main__":
    main()
