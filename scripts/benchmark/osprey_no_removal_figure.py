"""Deviation from truth: SpectroSurfer vs Osprey-MRSI with its water/lipid removal off (RH, 2026-11-02).

The six sim_cortical grids (series 8-13), 6 cortical regions each (pcc absent in 13), as
scored by ``score_sim_grids.py`` (``nonuis_figure/sim_grids_osprey_vs_lcmodel_regions.csv``):
estimate - truth as ratio to tCr.

* SpectroSurfer: LCModel's regional-sum fit, and the tissue-weighted mean of LCModel's
  per-voxel fits (the like-for-like comparison with Osprey's per-voxel maps).
* Osprey-MRSI per voxel, tissue-weighted the same way, with its L2 water and lipid removal
  OFF (``osprey_mrsi_grids.m`` extraOpts): its default model (GE basis), our basis, and our
  basis + LCModel-matched settings (fit range, DKNTMN 0.02, LCModel MM/lipids, Gly).
* Open diamonds: the same Osprey arm as shipped (removal on), mean over regions.

    uv run python scripts/benchmark/osprey_no_removal_figure.py

Writes ``osprey_no_removal_vs_spectrosurfer.{png,pdf}`` beside the CSV.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = Path("~/Desktop/ideal_ref/sim_cortical_nifti/nonuis_figure").expanduser()
#: benchmark figures report Gly+MYO, not myo-inositol alone: the fitters do not separate Gly from
#: myo-inositol reliably (RH, 2026-12-06). It is NOT Ins, so it is labelled as what it is.
SHOWN = {"Gly+mI": "Gly+MYO"}
MET = ["tNAA", "tCho", "Glu", "Gln", "Glx", "Gly+mI", "GABA", "GSH", "PE"]
#: (column in the CSV, legend label, colour, shipped-arm column for the open diamond)
EST = [("LCModel regional-sum fit", "SpectroSurfer: LCModel regional-sum fit", "#1f4e8c", None),
       ("LCModel per-voxel mean", "SpectroSurfer: LCModel per-voxel, tissue-weighted", "#7fb2e5", None),
       ("default, no removal per-voxel mean", "Osprey default (GE basis), no water/lipid removal", "#d9822b",
        "default per-voxel mean"),
       ("our basis, no removal per-voxel mean", "Osprey, our basis, no removal", "#2f855a",
        "our basis per-voxel mean"),
       ("matched, no removal per-voxel mean", "Osprey, our basis + LCModel-matched settings, no removal",
        "#7b4fb8", "matched per-voxel mean")]
YLIM = (-0.8, 2.3)


def main() -> int:
    r = pd.read_csv(D / "sim_grids_osprey_vs_lcmodel_regions.csv")
    truth = r.groupby("metabolite").truth.mean()
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    w = 0.8 / len(EST)
    clipped = []
    for j, (col, label, colour, shipped) in enumerate(EST):
        data = [(r[r.metabolite == m][col] - r[r.metabolite == m].truth).dropna().to_numpy() for m in MET]
        pos = np.arange(len(MET)) + (j - (len(EST) - 1) / 2) * w
        bp = ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, manage_ticks=False,
                        whis=(5, 95), medianprops=dict(color="white", lw=1.2),
                        flierprops=dict(marker=".", markersize=2.5, markeredgecolor=colour),
                        whiskerprops=dict(color=colour), capprops=dict(color=colour))
        for b in bp["boxes"]:
            b.set(facecolor=colour, edgecolor=colour)
        ax.plot([], [], "s", color=colour, ms=8, label=label)
        for k, d in enumerate(data):
            if d.size and np.median(d) > YLIM[1]:
                clipped.append((pos[k], np.median(d), colour))
        if shipped:
            means = [(r[r.metabolite == m][shipped] - r[r.metabolite == m].truth).mean() for m in MET]
            ax.plot(pos, np.clip(means, *YLIM), "D", mfc="none", mec=colour, ms=5.5, mew=1.2)
    ax.plot([], [], "D", mfc="none", mec="#495057", ms=5.5, mew=1.2,
            label="the same Osprey arm as shipped (removal on): mean")
    for x, v, colour in clipped:
        ax.annotate(f"{v:+.1f}", (x, YLIM[1]), xytext=(0, -10), textcoords="offset points", ha="center",
                    fontsize=7, color=colour)
    ax.axhline(0, color="#212529", lw=1)
    ax.axhspan(-0.1, 0.1, color="#e9ecef", zorder=0)
    ax.set_ylim(*YLIM)
    ax.set_xticks(range(len(MET)), [f"{SHOWN.get(m, m)}\n{truth[m]:.2f}" for m in MET])
    ax.set_ylabel("estimate − truth (ratio to tCr)")
    ax.grid(axis="y", color="#dee2e6", lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.set_title("Six simulated cortical MRSI grids (ground truth from measured spectra), 34 region estimates "
                 "each: SpectroSurfer vs Osprey-MRSI without its water/lipid removal", fontsize=9.5, pad=62)
    fig.text(0.01, 0.01, "x labels: truth (ratio to tCr). Boxes: 5-95 % whiskers over regions and series; grey band "
             "±0.1. Osprey per-voxel fits weighted with the same tissue fractions as SpectroSurfer's. Values beyond "
             "the axis are printed at the top. Truth = LCModel decomposition of measured regional spectra "
             "(an LCModel home advantage).", fontsize=7, color="#5c6773", wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(D / f"osprey_no_removal_vs_spectrosurfer.{ext}", dpi=150)
    print("wrote", D / "osprey_no_removal_vs_spectrosurfer.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
