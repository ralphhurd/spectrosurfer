"""Figure: MRSpecLAB from per-coil data vs SpectroSurfer on the sim_cortical 5 x 5 (RH, 2026-11-30).

Reads ``score_voxels.csv`` / ``score_region.csv`` (``score_mrspeclab_grid.py``).

* a: per-voxel bias (ratio to tCr; mean over the six series) with the across-voxel SD;
* b: per-voxel CRLB honesty, median reported SD / SD of the error over the 25 voxels;
* c: the 5 x 5 region, per series: MRSpecLAB's mean of 25 voxel fits vs SpectroSurfer's
  one fit of the summed footprint (box5), with each arm's own reported SE.

    uv run --extra imaging python scripts/benchmark/mrspeclab_grid_figure.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("~/Desktop/ideal_ref/sim_cortical_nifti/mrspeclab_coils").expanduser()
INK, MUTED, GRID = "#1f2933", "#5c6773", "#e4e7eb"
#: arm (score label prefix) -> short label, colour, marker
ARMS = [("SpectroSurfer", "SpectroSurfer", "#1f5fa8", "o"),
        ("SpectroSurfer, prewhitened", "SpectroSurfer, prewhitened", "#6fa8dc", "s"),
        ("MRSpecLAB, our basis + control", "MRSpecLAB, our basis + control", "#dd6b20", "D"),
        ("MRSpecLAB, our basis + control + ZeroPadding", "MRSpecLAB, + its ZeroPadding", "#805ad5", "v"),
        ("MRSpecLAB default", "MRSpecLAB default", "#2f855a", "^"),
        ("MRSpecLAB, our basis + control, own signal as water ref (ECC on; off label)",
         "MRSpecLAB, ECC on own signal (off label)", "#8a939c", "x")]
METS = ["tNAA", "tCho", "Glu", "Gln", "Glx", "mI", "GABA", "GSH"]
REG_METS = ["tNAA", "Glx", "mI"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main() -> int:
    v = pd.read_csv(ROOT / "score_voxels.csv")
    r = pd.read_csv(ROOT / "score_region.csv")
    arms = [a for a in ARMS if a[0] in set(v.arm)]
    fig = plt.figure(figsize=(13, 8.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.42, wspace=0.22)
    ax = fig.add_subplot(gs[0, :2])
    bx = fig.add_subplot(gs[1, :2])
    w = 0.8 / len(arms)
    x = np.arange(len(METS))
    for k, (key, lab, col, mk) in enumerate(arms):
        g = v[v.arm == key].groupby("metabolite")[["bias", "sd", "honesty"]].mean().reindex(METS)
        xx = x - 0.4 + w * (k + 0.5)
        ax.errorbar(xx, g.bias, yerr=g.sd, fmt=mk, color=col, ms=5, lw=1.0, capsize=0, label=lab)
        bx.plot(xx, g.honesty, mk, color=col, ms=5, label=lab)
    for a in (ax, bx):
        a.set_xticks(x, METS)
        style(a)
    ax.axhline(0, color=INK, lw=0.8)
    bx.axhline(1, color=INK, lw=0.8)
    ax.set_ylabel("bias, ratio to tCr", fontsize=8.5, color=INK)
    bx.set_ylabel("reported SD / true SD", fontsize=8.5, color=INK)
    ax.set_title("a  per-voxel bias, mean of 6 series (bars: SD of the error across the 25 voxels)",
                 loc="left", fontsize=9, color=INK)
    bx.set_title("b  per-voxel CRLB honesty (median reported SD ÷ SD of the error; 1 = honest, < 1 overconfident)",
                 loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left", labelcolor=INK)

    reg_arms = [("SpectroSurfer (box5 pre-fit sum)", "SpectroSurfer: one fit of the summed 5 × 5", "#1f5fa8", "o"),
                ("SpectroSurfer, prewhitened (box5 pre-fit sum)", "prewhitened", "#6fa8dc", "s"),
                ("MRSpecLAB, our basis + control (mean of 25 fits)", "MRSpecLAB: mean of 25 fits", "#dd6b20", "D"),
                ("MRSpecLAB, our basis + control + ZeroPadding (mean of 25 fits)", "+ ZeroPadding", "#805ad5", "v"),
                ("MRSpecLAB default (mean of 25 fits)", "MRSpecLAB default", "#2f855a", "^")]
    reg_arms = [a for a in reg_arms if a[0] in set(r.arm)]
    series = sorted(r.series.unique())
    conds = r.drop_duplicates("series").set_index("series").condition
    sub = gs[:, 2].subgridspec(3, 1, hspace=0.55)
    for q, met in enumerate(REG_METS):
        cx = fig.add_subplot(sub[q])
        for k, (key, lab, col, mk) in enumerate(reg_arms):
            g = r[(r.arm == key) & (r.metabolite == met)].set_index("series").reindex(series)
            xx = np.arange(len(series)) - 0.3 + 0.6 * k / max(1, len(reg_arms) - 1)
            cx.errorbar(xx, g.error, yerr=1.96 * g.reported_se, fmt=mk, color=col, ms=4, lw=0.9,
                        capsize=0, label=lab)
        cx.axhline(0, color=INK, lw=0.8)
        cx.set_xticks(np.arange(len(series)), [c.replace("fwhm", "").replace(" snr", "\n×")
                                              for c in conds.reindex(series)], fontsize=6.5)
        style(cx)
        cx.set_title(("c  5 × 5 region error (bars: ±1.96 reported SE)\n" if q == 0 else "") + met,
                     loc="left", fontsize=9, color=INK)
        if q == len(REG_METS) - 1:
            cx.set_xlabel("series: FWHM (ppm) and S/N scale", fontsize=7.5, color=INK)
            cx.legend(fontsize=6.5, frameon=False, loc="upper center", labelcolor=INK, ncol=2,
                      bbox_to_anchor=(0.5, -0.36))
    fig.text(0.01, 0.005,
             "sim_cortical series 8–13 (32 coils, 16 × 16 acquired; truth = cortical GM/WM truth mixed by each voxel's "
             "fractions). MRSpecLAB was given the centre 5 × 5 ACQUIRED voxels per coil (our spatial FT only) and ran its "
             "default chain\n(adaptive coil combination, alignment, ECC, bad-average removal, averaging) + LCModel. "
             "GE MRSI has no unsuppressed water reference, so its ECC skips itself unless given the voxel's own signal "
             "(off label).\nSpectroSurfer per voxel: the sub-voxel at the acquired sample (Fermi, zero-fill 32, smooth "
             "post-ZF ECC); region: the 5 × 5 footprint summed before fitting (box5).",
             fontsize=7, color=MUTED, va="bottom")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"mrspeclab_coils_vs_spectrosurfer.{ext}", dpi=170)
    print("wrote", ROOT / "mrspeclab_coils_vs_spectrosurfer.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
