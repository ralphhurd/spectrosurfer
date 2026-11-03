"""Score Osprey-MRSI's native MRSI fits of the sim_cortical grids against LCModel (2026-11-02).

Inputs per series ``s``:
* Osprey: ``<osprey-dir>/sim_cortical_<s>_mrsi_box_osprey_voxels.csv`` from
  ``osprey_mrsi_grids.m`` (Osprey's x, y indices, amplitude, relCRLB per metabolite,
  and each voxel's raw first FID point);
* LCModel: the per-sub-voxel fits ``GUI_output/sim_cortical_<s>_fits/*_cCC_rRR.tab``
  and the regional fits ``sim_cortical_<s>_regional_results_all.csv``, with the
  ideal-sim truth in ``ref_mM``;
* the exported grid ``sim_cortical_<s>_mrsi_box.nii.gz``, to match Osprey's voxel
  indices to our cells by first FID point (Osprey holds the FID-A conjugate).

Scores, per metabolite as ratio to tCr:
* **per voxel:** Osprey against LCModel on the same voxel (median difference, r);
* **per region:** both fitters' per-voxel ratios averaged with the pipeline's tissue
  weights (``<scan>_percentages_<region>.txt``; wm75 = cells with WM fraction >= 0.75,
  weighted by it), LCModel's own regional-sum fit, and the truth.

    uv run --extra imaging python scripts/benchmark/score_sim_grids.py --series 8 9 10 11 12 13 \
        --osprey "Osprey default=<nii>/osprey" --osprey "Osprey, our basis=<nii>/osprey_ourbasis"

Each ``--osprey`` is ``label=dir`` (repeatable; default: the default-model run). Writes
``sim_grids_osprey_vs_lcmodel_{voxels,regions}.csv`` and a figure in --out.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mrsi_pipeline.io.nifti_mrs import read_mrsi  # noqa: E402
from mrsi_pipeline.lcmodel.tab import parse_tab  # noqa: E402

GUI = Path("~/Desktop/GUI_output").expanduser()
NII = Path("~/Desktop/ideal_ref/sim_cortical_nifti").expanduser()
#: shown -> (LCModel parts, Osprey parts, regional-table name)
SHOW = {
    "tNAA": (("NAA", "NAAG"), ("NAA", "NAAG"), "NAA+NAAG"),
    "tCho": (("GPC", "Pch"), ("GPC", "PCh"), "GPC+Pch"),
    "Glu": (("Glu",), ("Glu",), "Glu"),
    "Gln": (("Gln",), ("Gln",), "Gln"),
    "Glx": (("Glu", "Gln"), ("Glu", "Gln"), "Glu+Gln"),
    "mI": (("MYO",), ("mI",), "MYO"),
    "Gly+mI": (("Gly", "MYO"), ("Gly", "mI"), "Gly+MYO"),
    "GABA": (("GABA",), ("GABA",), "GABA"),
    "GSH": (("GSH",), ("GSH",), "GSH"),
    "PE": (("PE",), ("PE",), "PE"),
}
TCR = {"lcmodel": ("Cre", "PCr"), "osprey": ("Cr", "PCr")}
REGIONS = ("acc", "cmidfront", "rmidfront", "supfront", "pcc", "wm75")


def _weights(scan: str, region: str, n: int) -> np.ndarray:
    def read(tok):
        lines = (GUI / f"{scan}_percentages_{tok}.txt").read_text().splitlines()[1:]
        return np.array([float(x.split()[1]) for x in lines if x.strip()])[:n]
    if region == "wm75":
        wm = read("wm")
        return np.where(wm >= 0.75, wm, 0.0)
    return read(region)


def _voxel_map(scan: str, o: pd.DataFrame, box, c0, r0) -> dict:
    """Osprey voxel (x, y) -> our (col, row), by the first FID point (FID-A = conjugate).

    ``o`` holds x, y, raw_fid0_re, raw_fid0_im (an osprey_mrsi_grids.m / osprey_qm.m table).
    """
    nr, nc = box.shape[:2]
    f0 = o.groupby(["x", "y"])[["raw_fid0_re", "raw_fid0_im"]].first()
    keys = [(j, i) for j in range(nr) for i in range(nc)]
    vals = np.array([box[j, i, 0] for j, i in keys])
    vmap = {}
    for (x, y), r in f0.iterrows():
        z = r.raw_fid0_re + 1j * r.raw_fid0_im
        d = np.minimum(np.abs(vals - z), np.abs(vals - np.conj(z)))
        k = int(np.argmin(d))
        if d[k] > 1e-4 * np.abs(z):
            raise SystemExit(f"{scan}: Osprey voxel {x},{y} matches no cell (min |d| {d[k]:.3g})")
        j, i = keys[k]
        vmap[(x, y)] = (i + c0, j + r0)
    return vmap


def series_scores(s: int, arms: list[tuple[str, Path]]):
    scan = f"sim_cortical_{s}"
    box, _aff, info = read_mrsi(NII / f"{scan}_mrsi_box.nii.gz")      # (rows, cols, n)
    c0, r0 = info["geometry"]["first_cell_col_row"]
    nr, nc = box.shape[:2]
    cells = [(i + c0, j + r0) for j in range(nr) for i in range(nc)]
    vox = pd.DataFrame([dict(series=s, col=c, row=r, mask=(r - r0) * nc + (c - c0) + 1, metabolite=name)
                        for c, r in cells for name in SHOW])
    lcv = {}
    for c, r in cells:
        tab = GUI / f"{scan}_fits" / f"{scan}_c{c:02d}_r{r:02d}.tab"
        if tab.is_file():
            lc = {x.metabolite: x.concentration for x in parse_tab(tab).concentrations}
            tl = sum(lc.get(p, 0.0) for p in TCR["lcmodel"])
            for name, (lp, _, _) in SHOW.items():
                lcv[(c, r, name)] = sum(lc.get(p, 0.0) for p in lp) / tl if tl else np.nan
    vox["lcmodel"] = [lcv.get(k, np.nan) for k in zip(vox.col, vox.row, vox.metabolite)]
    for label, d in arms:
        o = pd.read_csv(d / f"{scan}_mrsi_box_osprey_voxels.csv")
        vmap = _voxel_map(scan, o, box, c0, r0)
        amp = o.pivot_table(index=["x", "y"], columns="metabolite", values="amplitude")
        ov = {}
        for (x, y), a in amp.iterrows():
            c, r = vmap[(x, y)]
            to = sum(a.get(p, 0.0) for p in TCR["osprey"])
            for name, (_, op, _) in SHOW.items():
                ov[(c, r, name)] = sum(a.get(p, 0.0) for p in op) / to if to else np.nan
        vox[label] = [ov.get(k, np.nan) for k in zip(vox.col, vox.row, vox.metabolite)]
    vox = vox.dropna(subset=["lcmodel"] + [lab for lab, _ in arms], how="all")
    reg = pd.read_csv(GUI / f"{scan}_regional_results_all.csv")
    rrows = []
    for region in REGIONS:
        w = _weights(scan, region, nr * nc)
        r = reg[reg.structure == region].set_index("metabolite")
        if "Cre+PCr" not in r.index:                    # region absent in this series (e.g. no pcc)
            continue
        truth_tcr = r.loc["Cre+PCr", "ref_mM"]
        for name, (_, _, rname) in SHOW.items():
            sub = vox[vox.metabolite == name].sort_values("mask")
            ww = w[sub["mask"].to_numpy() - 1]

            def mean(v):
                ok = ~np.isnan(v)
                return float(np.sum(ww[ok] * v[ok]) / np.sum(ww[ok])) if np.sum(ww[ok]) else np.nan
            truth = (r.loc[rname, "ref_mM"] / truth_tcr if rname in r.index and pd.notna(r.loc[rname, "ref_mM"])
                     else np.nan)
            row = dict(series=s, region=region, metabolite=name, truth=truth,
                       **{"LCModel regional-sum fit": r.loc[rname, "ratio_af"] if rname in r.index else np.nan,
                          "LCModel per-voxel mean": mean(sub.lcmodel.to_numpy())})
            for label, _ in arms:
                row[f"{label} per-voxel mean"] = mean(sub[label].to_numpy())
            rrows.append(row)
    return vox, pd.DataFrame(rrows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", type=int, nargs="+", default=[8, 9, 10, 11, 12, 13])
    ap.add_argument("--osprey", action="append", help="label=dir of an osprey_mrsi_grids.m run (repeatable)")
    ap.add_argument("--out", type=Path, default=NII)
    a = ap.parse_args()
    arms = []
    for item in a.osprey or [f"Osprey default={NII / 'osprey'}"]:
        label, _, d = item.rpartition("=")
        arms.append((label or "Osprey", Path(d).expanduser()))
    vs, rs = zip(*[series_scores(s, arms) for s in a.series])
    vox, reg = pd.concat(vs), pd.concat(rs)
    vox.to_csv(a.out / "sim_grids_osprey_vs_lcmodel_voxels.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    for label, _ in arms:
        agree = vox.groupby("metabolite").apply(lambda g, lab=label: pd.Series(dict(
            median_diff=float(np.nanmedian(g[lab] - g.lcmodel)),
            r=float(g[["lcmodel", lab]].corr().iloc[0, 1]),
            n=int(g[lab].notna().sum()))))
        print(f"\nper voxel, {label} − LCModel (ratio to tCr):")
        print(agree.round(3).to_string())
    ests = ["LCModel regional-sum fit", "LCModel per-voxel mean"] + [f"{lab} per-voxel mean" for lab, _ in arms]
    for e in ests:
        reg[f"err: {e}"] = reg[e] - reg["truth"]
    reg.to_csv(a.out / "sim_grids_osprey_vs_lcmodel_regions.csv", index=False, float_format="%.4f")
    summ = reg.groupby("metabolite")[[f"err: {e}" for e in ests]].mean()
    summ.insert(0, "truth", reg.groupby("metabolite").truth.mean())
    print("\nper region (mean over regions and series), estimate − truth:")
    print(summ.loc[list(SHOW)].round(3).to_string())
    names = list(SHOW)
    palette = ("#2b6cb0", "#90cdf4", "#dd6b20", "#2f855a", "#805ad5", "#d53f8c", "#718096")
    fig, ax = plt.subplots(figsize=(14, 4.8))
    width = 0.84 / len(ests)
    for j, e in enumerate(ests):
        data = [reg[reg.metabolite == m][f"err: {e}"].dropna().to_numpy() for m in names]
        pos = np.arange(len(names)) + (j - (len(ests) - 1) / 2) * width
        bp = ax.boxplot(data, positions=pos, widths=width * 0.88, patch_artist=True, manage_ticks=False,
                        medianprops=dict(color="white"), flierprops=dict(marker=".", markersize=3))
        for b in bp["boxes"]:
            b.set(facecolor=palette[j], edgecolor=palette[j])
        ax.plot([], [], "s", color=palette[j], label=e)
    ax.axhline(0, color="#343a40", lw=1)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("estimate − truth (ratio to tCr)")
    ax.legend(frameon=False, fontsize=8.5, ncol=min(4, len(ests)), loc="upper center",
              bbox_to_anchor=(0.5, 1.12 + 0.06 * ((len(ests) - 1) // 4)))
    ax.set_title(f"sim_cortical series {', '.join(map(str, a.series))}: {len(REGIONS)} regions each; "
                 "Osprey-MRSI native per-voxel MRSI path vs LCModel (SpectroSurfer)", fontsize=9.5,
                 pad=30 + 18 * ((len(ests) - 1) // 4))
    ax.grid(axis="y", color="#dee2e6", lw=0.6)
    fig.tight_layout()
    out = a.out / "sim_grids_osprey_vs_lcmodel.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
