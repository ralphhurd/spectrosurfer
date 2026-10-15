"""Accuracy and precision of the ideal ACC / wm75 simulations, with and without
their non-metabolite part (RH, 2026-10-14).

Run ``ideal_reference.py`` first: it writes the noiseless simulated FIDs
(``ideal_<region>_clean.npy``, and ``_metabolites_only.npy``: the same truth
with its spline + MM + lipid part removed, carried through every step
identically) and the noise sigma that gives the in vivo median LCModel S/N.

Each variant gets the same N seeded noise draws (draw k uses one seed for both
variants), each fitted by LCModel with the real regional control. The figure is
estimate − truth in mM, as ``scripts/multicoil/method_boxplot.py``: truth = the
averaged fit's own concentrations (``ideal_<region>_avg.COORD``) as ratios to
tCr, put in mM with the shown session's SVS-anchored tCr; each draw scaled by
its variant's noiseless tCr. A cross marks the noiseless fit, i.e. the bias with
no noise at all. Without the non-metabolite part the fit should be bias-free.

    uv run python scripts/ideal_ref/ideal_mc.py [--draws 100] [--workers 12]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multicoil"))
import ideal_reference as ir  # noqa: E402
from method_boxplot import COMBOS, ROW1, ROW2  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lcmodel.raw import write_raw  # noqa: E402

from mrsi_pipeline.sim.truth import truth_from_coord  # noqa: E402

VARIANTS = {"with": ("clean", "with non-metabolite part", "#D55E00"),
            "without": ("metabolites_only", "metabolites only (no non-metabolite part)",
                        "#0072B2")}


def anchor_tcr_mm(scan: str, region: str) -> float:
    for r in csv.DictReader((ir.GUI / f"{scan}_regional_results_all.csv").open()):
        if r["structure"] == region and r["metabolite"] == "Cre+PCr" and r["anchor_tCr_mM"]:
            return float(r["anchor_tCr_mM"])
    raise SystemExit(f"no tCr anchor for {scan} {region}")


def fit(fid, stem: Path, tmpl: str) -> dict[str, float]:
    write_raw(f"{stem}.RAW", fid, stem.name)
    tab = ir.run(ir.edit(tmpl, stem, stem.name, truth=False), stem, pdf=False)
    conc = {c.metabolite: c.concentration for c in tab.concentrations}
    for c, (a, b) in COMBOS.items():
        if c not in conc and a in conc and b in conc:
            conc[c] = conc[a] + conc[b]
    return conc


def region(name: str, draws: int, workers: int) -> dict:
    tmpl = ir.control_text(ir.SHOWN[name], name)
    info = json.loads((ir.OUT / f"ideal_{name}_avg.json").read_text())
    sigma = info["sigma"]
    tcr_mm = anchor_tcr_mm(ir.SHOWN[name], name)
    amp = truth_from_coord(read_coord(ir.OUT / f"ideal_{name}_avg.COORD")).amplitudes
    truth = {m: amp.get(m, 0.0) / (amp["Cre"] + amp["PCr"]) * tcr_mm for m in ROW1 + ROW2}
    for c, (a, b) in COMBOS.items():
        truth[c] = truth[a] + truth[b]
    out = {"truth": truth, "tcr_mm": tcr_mm, "sigma": sigma}
    for key, (suffix, _, _) in VARIANTS.items():
        clean = np.load(ir.OUT / f"ideal_{name}_{suffix}.npy")
        work = ir.OUT / "mc" / f"{name}_{key}"
        work.mkdir(parents=True, exist_ok=True)
        nl = fit(clean, work / "noiseless", tmpl)
        scale = tcr_mm / nl["Cre+PCr"]

        def one(k):
            rng = np.random.default_rng(ir.SEED * 1000 + k)
            noise = (rng.standard_normal(len(clean))
                     + 1j * rng.standard_normal(len(clean))) / np.sqrt(2)
            return fit(clean + sigma * noise, work / f"r{k:03d}", tmpl)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, range(draws)))
        out[key] = dict(
            noiseless={m: nl.get(m, 0.0) * scale for m in truth},
            draws={m: np.array([r.get(m, 0.0) for r in results]) * scale for m in truth})
        print(f"{name} {key}: {draws} draws done", flush=True)
    return out


def figure(name: str, r: dict, ylim) -> Path:
    T = r["truth"]
    err = {k: {m: r[k]["draws"][m] - T[m] for m in T} for k in VARIANTS}
    present = [m for m in ROW1 + ROW2 if T[m] > 0 and m not in COMBOS]
    band = float(np.median([err["with"][m].std(ddof=1) for m in present]))
    fig, axes = plt.subplots(2, 1, figsize=(15, 8.6))
    for ax, mets in zip(axes, (ROW1, ROW2)):
        ax.axhspan(-band, band, color="#e9ecef", zorder=0)
        ax.axhline(0, color="#343a40", lw=1.1, zorder=1)
        for i, m in enumerate(mets):
            if m in COMBOS or T[m] == 0:
                ax.axvspan(i - 0.45, i + 0.45, color="#fff3cd" if T[m] == 0 else "#e7f1ff",
                           zorder=0, alpha=0.7)
            for j, (k, (_, _, col)) in enumerate(VARIANTS.items()):
                x = i + (j - 0.5) * 0.38
                e = err[k][m]
                bp = ax.boxplot([e], positions=[x], widths=0.3, whis=(2.5, 97.5),
                                patch_artist=True, manage_ticks=False,
                                flierprops=dict(marker=".", markersize=2.5,
                                                markeredgecolor=col, alpha=0.5),
                                medianprops=dict(color="white", lw=1.4),
                                whiskerprops=dict(color=col, lw=1), capprops=dict(color=col, lw=1))
                bp["boxes"][0].set(facecolor=col, edgecolor=col, alpha=0.85)
                ax.plot(x, e.mean(), marker="D", ms=3.5, color="black", zorder=4)
                ax.plot(x, r[k]["noiseless"][m] - T[m], marker="x", ms=6, mew=1.6,
                        color="#212529", zorder=5)
        ax.set_xticks(range(len(mets)))
        ax.set_xticklabels([f"{m}\n{T[m]:.2f}" for m in mets], fontsize=8.5)
        ax.set_xlim(-0.6, len(mets) - 0.4)
        ax.set_ylim(*ylim)
        ax.set_ylabel("estimate − truth (mM)")
        ax.grid(axis="y", color="#dee2e6", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("metabolite, with true concentration (mM) — blue: sums; yellow: absent "
                       "from the truth", fontsize=9)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in VARIANTS.values()]
    lab = [d for _, d, _ in VARIANTS.values()]
    h += [plt.Line2D([], [], marker="D", ls="", color="black", ms=4),
          plt.Line2D([], [], marker="x", ls="", color="#212529", ms=6, mew=1.6),
          plt.Rectangle((0, 0), 1, 1, color="#e9ecef")]
    lab += ["mean (bias)", "noiseless fit", f"± median SD of present metabolites ({band:.2f} mM)"]
    fig.legend(h, lab, ncol=3, fontsize=8.5, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 0.975))
    n = len(next(iter(err["with"].values())))
    fig.suptitle(f"Ideal {ir.REGION_NAME[name]} simulation — accuracy and precision, {n} noise "
                 f"draws at regional LCModel S/N {ir.TARGET_SNR[name]} (in vivo median), "
                 f"tCr = {r['tcr_mm']:.2f} mM", fontsize=11, y=0.995)
    fig.text(0.01, 0.004, "Truth = LCModel fit of the aligned sum of five sessions (testcsi26_8, "
             "29_12, 35_8, 36_8, 39_8); simulation = that truth at a single session's linewidth "
             "and tCr plus white noise; each fitted with the real regional control (default "
             "recon, per-coil ECC off, no HSVD). The metabolites-only variant removes the spline "
             "+ MM + lipid part and uses the same noise draws. Box: IQR; whiskers 2.5–97.5 %; "
             f"axis fixed at {ylim[0]:g} to {ylim[1]:g} mM (beyond clipped). Undefined fits kept "
             "at the reported concentration.", fontsize=7.5, color="#5c6773", wrap=True,
             va="bottom")
    fig.tight_layout(rect=(0, 0.045, 1, 0.94))
    path = ir.OUT / f"ideal_{name}_accuracy_precision.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    rows = [dict(region=name, variant=k, metabolite=m, truth_mM=round(T[m], 3),
                 noiseless_bias_mM=round(r[k]["noiseless"][m] - T[m], 3),
                 bias_mM=round(float(err[k][m].mean()), 3),
                 sd_mM=round(float(err[k][m].std(ddof=1)), 3))
            for k in VARIANTS for m in ROW1 + ROW2]
    with (ir.OUT / f"ideal_{name}_accuracy_precision.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--ylim", type=float, nargs=2, default=(-3.0, 4.0))
    a = ap.parse_args()
    for name in ("acc", "wm75"):
        print(figure(name, region(name, a.draws, a.workers), a.ylim))


if __name__ == "__main__":
    main()
