"""Does LCModel's spline solution, and so the bias, depend on S/N as well as FWHM?
(RH, 2026-10-15.)

Run ``ideal_reference.py`` first. For each region (ACC, wm75), the noiseless
simulated FID is taken at two linewidths: the five-session average's own
(``*_avglw.npy``) and one session's (``*_clean.npy``, broadened to the shown
session's NAA width), each with and without its non-metabolite part. Each is
fitted noiseless and at several noise levels (seeded draws; sigma scaled from the
calibrated in vivo one, S/N ~ 1/sigma). Recorded per fit: concentrations, and
LCModel's spline solution (number of knots, alpha_B: the baseline smoothness
regularizer it chose).

Also the comparison RH asked for: the real five-session average beside a
simulation at the average's own linewidth and noise level.

    uv run python scripts/ideal_ref/ideal_snr.py [--draws 40] [--workers 14]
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
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multicoil"))
import ideal_reference as ir  # noqa: E402
from ideal_mc import anchor_tcr_mm  # noqa: E402
from method_boxplot import COMBOS, ROW1, ROW2  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lcmodel.raw import write_raw  # noqa: E402

from mrsi_pipeline.sim.truth import truth_from_coord  # noqa: E402

AVG_SNR = {"acc": 69, "wm75": 95}           # LCModel S/N of the five-session average fit
LEVELS = {"acc": (20, 37, 69, 150), "wm75": (20, 56, 95, 150)}
CASES = {  # key -> (npy suffix, label, color, linestyle)
    "with_session": ("clean", "with non-metabolite part, single-session width", "#D55E00", "-"),
    "with_average": ("clean_avglw", "with non-metabolite part, average's width", "#D55E00", "--"),
    "without_session": ("metabolites_only", "metabolites only, single-session width",
                        "#0072B2", "-"),
    "without_average": ("metabolites_only_avglw", "metabolites only, average's width",
                        "#0072B2", "--"),
}
KEY_METS = ("NAA+NAAG", "Glu", "Gln", "Glu+Gln", "MYO", "Gly+MYO", "GABA", "GSH")


def fit(fid, stem: Path, tmpl: str):
    write_raw(f"{stem}.RAW", fid, stem.name)
    tab = ir.run(ir.edit(tmpl, stem, stem.name, truth=False), stem, pdf=False)
    conc = {c.metabolite: c.concentration for c in tab.concentrations}
    for c, (a, b) in COMBOS.items():
        if c not in conc and a in conc and b in conc:
            conc[c] = conc[a] + conc[b]
    return conc, tab


def sweep(name: str, draws: int, workers: int) -> list[dict]:
    tmpl = ir.control_text(ir.SHOWN[name], name)
    sigma_ref = json.loads((ir.OUT / f"ideal_{name}_avg.json").read_text())["sigma"]
    tcr_mm = anchor_tcr_mm(ir.SHOWN[name], name)
    amp = truth_from_coord(read_coord(ir.OUT / f"ideal_{name}_avg.COORD")).amplitudes
    truth = {m: amp.get(m, 0.0) / (amp["Cre"] + amp["PCr"]) * tcr_mm for m in ROW1 + ROW2}
    for c, (a, b) in COMBOS.items():
        truth[c] = truth[a] + truth[b]
    present = [m for m in ROW1 + ROW2 if truth[m] > 0 and m not in COMBOS]
    rows = []
    for case, (suffix, *_) in CASES.items():
        clean = np.load(ir.OUT / f"ideal_{name}_{suffix}.npy")
        work = ir.OUT / "snr" / f"{name}_{case}"
        work.mkdir(parents=True, exist_ok=True)
        nl, nl_tab = fit(clean, work / "noiseless", tmpl)
        scale = tcr_mm / nl["Cre+PCr"]

        def summarise(concs, tabs, level):
            est = {m: np.array([c.get(m, 0.0) for c in concs]) * scale for m in truth}
            bias = {m: float(est[m].mean() - truth[m]) for m in truth}
            sd = {m: float(est[m].std(ddof=1)) if len(concs) > 1 else 0.0 for m in truth}
            return dict(region=name, case=case, level=level,
                        snr=float(np.mean([t.snr for t in tabs])),
                        knots=float(np.median([t.n_knots or np.nan for t in tabs])),
                        alpha_b=float(np.median([t.alpha_b for t in tabs])),
                        mean_abs_bias=float(np.mean([abs(bias[m]) for m in present])),
                        median_sd=float(np.median([sd[m] for m in present])),
                        **{f"bias_{m}": bias[m] for m in KEY_METS})

        rows.append(summarise([nl], [nl_tab], "noiseless"))
        for level in LEVELS[name]:
            sigma = sigma_ref * ir.TARGET_SNR[name] / level

            def one(k):
                rng = np.random.default_rng(ir.SEED * 1000 + k)
                noise = (rng.standard_normal(len(clean))
                         + 1j * rng.standard_normal(len(clean))) / np.sqrt(2)
                return fit(clean + sigma * noise, work / f"s{level}_r{k:03d}", tmpl)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                res = list(pool.map(one, range(draws)))
            rows.append(summarise([c for c, _ in res], [t for _, t in res], level))
        print(f"{name} {case}: done", flush=True)
    return rows


def sweep_figure(name: str, rows: list[dict]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for case, (_, label, col, ls) in CASES.items():
        rr = [r for r in rows if r["case"] == case]
        noisy = [r for r in rr if r["level"] != "noiseless"]
        nl = next(r for r in rr if r["level"] == "noiseless")
        x = [r["snr"] for r in noisy]
        for ax, keyname in zip(axes, ("mean_abs_bias", "knots", "alpha_b")):
            ax.plot(x, [r[keyname] for r in noisy], color=col, ls=ls, marker="o", ms=4,
                    label=label)
            ax.plot([300], [nl[keyname]], color=col, marker="x" if ls == "-" else "+", ms=8,
                    mew=1.6)
    titles = ("mean |bias| over present metabolites (mM)", "spline knots (median)",
              "alpha_B, baseline regularizer (median)")
    for ax, t in zip(axes, titles):
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([20, 40, 80, 150, 300])
        ax.set_xticklabels(["20", "40", "80", "150", "noiseless"])
        ax.set_xlabel("regional-fit LCModel S/N")
        ax.set_title(t, fontsize=9.5, loc="left")
        ax.grid(color="#dee2e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].set_yscale("log")
    axes[0].axvline(ir.TARGET_SNR[name], color="#adb5bd", lw=0.8, ls=":")
    axes[0].axvline(AVG_SNR[name], color="#adb5bd", lw=0.8, ls=":")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle(f"Ideal {ir.REGION_NAME[name]}: bias and LCModel's spline solution vs S/N "
                 f"and linewidth (dotted: in vivo median S/N {ir.TARGET_SNR[name]}, "
                 f"five-session average {AVG_SNR[name]})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = ir.OUT / f"ideal_{name}_snr_sweep.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def average_comparison(name: str) -> Path:
    """The real five-session average beside a simulation at its own width and S/N."""
    tmpl = ir.control_text(ir.SHOWN[name], name)
    clean = np.load(ir.OUT / f"ideal_{name}_clean_avglw.npy")
    sigma = json.loads((ir.OUT / f"ideal_{name}_avg.json").read_text())["sigma"]
    sigma *= ir.TARGET_SNR[name] / AVG_SNR[name]
    rng = np.random.default_rng(ir.SEED + 7)
    unit = (rng.standard_normal(len(clean)) + 1j * rng.standard_normal(len(clean))) / np.sqrt(2)
    stem = ir.OUT / f"ideal_{name}_sim_avgmatched"
    for _ in range(8):
        _, tab = fit(clean + sigma * unit, stem, tmpl)
        if abs(tab.snr - AVG_SNR[name]) <= 3:
            break
        sigma *= tab.snr / AVG_SNR[name]
    # the real average refit with the same (single-session) control, CHCOMB kept
    real_stem = ir.OUT / f"real_average_{name}"
    avg, _ = ir.read_raw(ir.OUT / f"ideal_{name}_avg.RAW")
    _, real_tab = fit(avg, real_stem, tmpl)
    real, sim = read_coord(f"{real_stem}.COORD"), read_coord(f"{stem}.COORD")
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.6, 3], hspace=0.08, wspace=0.12)
    for j, (lab, c, t) in enumerate((("REAL five-session average", real, real_tab),
                                     ("SIMULATED, average's width and S/N", sim, tab))):
        top = c.data.max() * 1.05
        res = fig.add_subplot(gs[0, j])
        res.plot(c.ppm, c.data - c.fit, color="#212529", lw=0.6)
        res.axhline(0, color="#adb5bd", lw=0.6)
        res.set_xlim(4.3, 0.1)
        res.set_ylim(-0.15 * top, 0.15 * top)
        res.set_xticks([]); res.set_yticks([])
        res.set_title(f"{lab}\nLCModel S/N {t.snr:.0f}, FWHM {t.fwhm_ppm:.3f} ppm, "
                      f"{t.n_knots} spline knots, alpha_B {t.alpha_b:.3g}", fontsize=9.5,
                      loc="left")
        ax = fig.add_subplot(gs[1, j])
        ax.plot(c.ppm, c.data, color="#212529", lw=0.7, label="data")
        ax.plot(c.ppm, c.fit, color="#C92A2A", lw=1.0, label="fit")
        ax.plot(c.ppm, c.composite(), color="#868e96", lw=0.9,
                label="non-metabolite part (spline + MM + lipid)")
        ax.set_xlim(4.3, 0.1)
        ax.set_ylim(-0.05 * top, top)
        ax.set_yticks([]); ax.set_xlabel("ppm")
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle(f"{ir.REGION_NAME[name]}: real five-session average vs simulation from its "
                 "own truth at the same linewidth and noise level", fontsize=11.5, y=0.99)
    path = ir.OUT / f"ideal_{name}_average_vs_sim.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=40)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--plot-only", action="store_true",
                    help="Redraw the sweep figures from ideal_snr_sweep.csv.")
    a = ap.parse_args()
    if a.plot_only:
        rows = list(csv.DictReader((ir.OUT / "ideal_snr_sweep.csv").open()))
        for r in rows:
            for k in ("snr", "knots", "alpha_b", "mean_abs_bias", "median_sd"):
                r[k] = float(r[k])
        for name in ("acc", "wm75"):
            print(sweep_figure(name, [r for r in rows if r["region"] == name]))
            print(average_comparison(name))
        return
    allrows = []
    for name in ("acc", "wm75"):
        print(average_comparison(name))
        rows = sweep(name, a.draws, a.workers)
        allrows += rows
        print(sweep_figure(name, rows))
    with (ir.OUT / "ideal_snr_sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)


if __name__ == "__main__":
    main()
