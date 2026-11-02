"""Accuracy and precision of the ideal ACC / wm75 regional simulation under six
conditions (RH, 2026-10-16).

The regional concept of ``ideal_reference.py``: the five-session average's own
fit (default recon, per-coil ECC off, HSVD off) as truth, rebuilt as an FID with
its non-metabolite part continued past the window, plus white noise, fitted by
LCModel with the real regional control. Six conditions per region:

* S/N = the average's own LCModel S/N, half of it and a third of it
  (ACC 69 / 35 / 23, wm75 95 / 48 / 32);
* at the average's own linewidth, and broadened (common T2* Gaussian,
  mrs_core.lineshape) to an LCModel FWHM of 0.05 ppm.

``--set subcort`` (RH, 2026-10-30): the putamen of the left-BG-slab average
(testcsi26_6, 28_6, 29_10, 35_6, 39_6) at its own linewidth (~0.04 ppm) and at
0.06 ppm, as the sim_subcort conditions; S/N = the average's own, half and a
third; tCr = the sim_subcort truth (10.0 mM; in vivo subcortical is unanchored).

Linewidth and noise are both calibrated on LCModel's own report (FWHM of the
noiseless fit; mean S/N of three calibration draws), since those are the numbers
in vivo results are quoted in. Estimate − truth in mM as ``ideal_mc.py``: truth
ratios to tCr in mM with the shown session's SVS-anchored tCr, each condition's
draws scaled by its own noiseless tCr.

    uv run python scripts/ideal_ref/ideal_conditions.py [--draws 100] [--workers 14]
    uv run python scripts/ideal_ref/ideal_conditions.py --set subcort      # putamen
"""
from __future__ import annotations

import argparse
import csv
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
from ideal_mc import anchor_tcr_mm  # noqa: E402
from ideal_snr import AVG_SNR, fit  # noqa: E402
from method_boxplot import COMBOS, ROW1, ROW2  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lineshape import gaussian_weights  # noqa: E402

from mrsi_pipeline.sim.truth import truth_from_coord  # noqa: E402

TARGET_FWHM = 0.05
#: Broadened linewidth per region set (subcort: the sim_subcort 0.06 ppm condition).
SET_FWHM = {"cortical": 0.05, "subcort": 0.06}
FRACTIONS = (1.0, 0.5, 1 / 3)
#: (linewidth key, S/N fraction) -> color: hue = linewidth, shade = S/N.
COLORS = {("own", 1.0): "#08306B", ("own", 0.5): "#2171B5", ("own", 1 / 3): "#6BAED6",
          ("0.05", 1.0): "#7F2704", ("0.05", 0.5): "#D94801", ("0.05", 1 / 3): "#FD8D3C"}


def noise(n, k):
    rng = np.random.default_rng(ir.SEED * 1000 + k)
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)


def broaden_to(clean, target, tmpl, dwell, work):
    """Gaussian broadening giving an LCModel FWHM of ``target`` (noiseless fit)."""
    lo, hi = 0.0, 30.0                                    # Hz
    best = None                                           # (|error|, g, fwhm)
    for i in range(12):
        g = 0.5 * (lo + hi)
        _, tab = fit(clean * gaussian_weights(len(clean), dwell, gaussian_hz=g),
                     work / f"fwhm{i:02d}", tmpl)
        if best is None or abs(tab.fwhm_ppm - target) < best[0]:
            best = (abs(tab.fwhm_ppm - target), g, tab.fwhm_ppm)
        if abs(tab.fwhm_ppm - target) < 0.0025:
            break
        lo, hi = (g, hi) if tab.fwhm_ppm < target else (lo, g)
    # LCModel reports FWHM in ~0.005 ppm steps, so the tolerance can be unreachable:
    # keep the closest width tried, not the last.
    _, g, fwhm = best
    return clean * gaussian_weights(len(clean), dwell, gaussian_hz=g), fwhm, g


def calibrate_sigma(clean, target_snr, tmpl, work, sigma):
    for i in range(8):
        snrs = [fit(clean + sigma * noise(len(clean), 900 + j), work / f"cal{i}_{j}",
                    tmpl)[1].snr for j in range(3)]
        snr = float(np.mean(snrs))
        if abs(snr - target_snr) <= max(1.0, 0.04 * target_snr):
            break
        sigma *= snr / target_snr
    return sigma, snr


def color(k) -> str:
    """Hue = linewidth (own: blue, broadened: orange), shade = S/N."""
    return COLORS[("own" if k[0] == "own" else "0.05", k[1])]


def region(name: str, draws: int, workers: int, target_fwhm: float = TARGET_FWHM,
           tcr_mm: float | None = None, avg_snr: float | None = None):
    tmpl = ir.control_text(ir.SHOWN[name], name)
    dwell = float(ir.key(tmpl, "DELTAT"))
    tcr_mm = anchor_tcr_mm(ir.SHOWN[name], name) if tcr_mm is None else tcr_mm
    avg_snr = AVG_SNR[name] if avg_snr is None else avg_snr
    amp = truth_from_coord(read_coord(ir.OUT / f"ideal_{name}_avg.COORD")).amplitudes
    truth = {m: amp.get(m, 0.0) / (amp["Cre"] + amp["PCr"]) * tcr_mm for m in ROW1 + ROW2}
    for c, (a, b) in COMBOS.items():
        truth[c] = truth[a] + truth[b]
    base = np.load(ir.OUT / f"ideal_{name}_clean_avglw.npy")
    work = ir.OUT / "conditions" / name
    work.mkdir(parents=True, exist_ok=True)
    wide, wide_fwhm, g_hz = broaden_to(base, target_fwhm, tmpl, dwell, work)
    _, own_tab = fit(base, work / "own_noiseless", tmpl)
    widths = {"own": (base, own_tab.fwhm_ppm), f"{target_fwhm:g}": (wide, wide_fwhm)}
    print(f"{name}: own FWHM {own_tab.fwhm_ppm:.3f}; broadened {wide_fwhm:.3f} ppm "
          f"(Gaussian {g_hz:.1f} Hz)", flush=True)
    out = dict(truth=truth, tcr_mm=tcr_mm, cond={}, target_fwhm=target_fwhm)
    sigma = 1e-3 * np.abs(base[:64]).mean()
    for wkey, (clean, fwhm) in widths.items():
        nl, _ = fit(clean, work / f"{wkey}_noiseless", tmpl)
        scale = tcr_mm / nl["Cre+PCr"]
        for frac in FRACTIONS:
            target = avg_snr * frac
            sub = work / f"{wkey}_{frac:.2f}"
            sub.mkdir(exist_ok=True)
            sigma, snr = calibrate_sigma(clean, target, tmpl, sub, sigma)

            def one(k):
                return fit(clean + sigma * noise(len(clean), k), sub / f"r{k:03d}", tmpl)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                res = list(pool.map(one, range(draws)))
            est = {m: np.array([c.get(m, 0.0) for c, _ in res]) * scale for m in truth}
            out["cond"][(wkey, frac)] = dict(
                fwhm=fwhm, snr=float(np.mean([t.snr for _, t in res])), err={
                    m: est[m] - truth[m] for m in truth},
                noiseless={m: nl.get(m, 0.0) * scale - truth[m] for m in truth})
            print(f"  {wkey} S/N target {target:.0f}: realized {out['cond'][(wkey, frac)]['snr']:.0f}",
                  flush=True)
    return out


def figure(name: str, r: dict, ylim, colors: dict | None = None, labels: dict | None = None,
           title: str | None = None, note: str | None = None, path: Path | None = None,
           ylabel: str = "estimate − truth (mM)", unit: str = "mM") -> Path:
    """The six-condition box plot. ``colors`` / ``labels`` (per condition key), ``title``,
    ``note`` and ``path`` override the linewidth x S/N defaults (background_six_ways.py)."""
    T, cond = r["truth"], r["cond"]
    col_of = (lambda k: colors[k]) if colors else color  # noqa: E731
    keys = list(cond)
    n = len(keys)
    fig, axes = plt.subplots(2, 1, figsize=(17, 9))
    for ax, mets in zip(axes, (ROW1, ROW2)):
        ax.axhline(0, color="#343a40", lw=1.1, zorder=1)
        for i, m in enumerate(mets):
            if m in COMBOS or T[m] == 0:
                ax.axvspan(i - 0.46, i + 0.46, color="#fff3cd" if T[m] == 0 else "#e7f1ff",
                           zorder=0, alpha=0.7)
            for j, k in enumerate(keys):
                x = i + (j - (n - 1) / 2) * (0.88 / n)
                e = cond[k]["err"][m]
                col = col_of(k)
                bp = ax.boxplot([e], positions=[x], widths=0.75 / n, whis=(2.5, 97.5),
                                patch_artist=True, manage_ticks=False,
                                flierprops=dict(marker=".", markersize=2, markeredgecolor=col,
                                                alpha=0.5),
                                medianprops=dict(color="white", lw=1.1),
                                whiskerprops=dict(color=col, lw=0.9),
                                capprops=dict(color=col, lw=0.9))
                bp["boxes"][0].set(facecolor=col, edgecolor=col, alpha=0.9)
                ax.plot(x, e.mean(), marker="D", ms=2.8, color="black", zorder=4)
        ax.set_xticks(range(len(mets)))
        ax.set_xticklabels([f"{m}\n{T[m]:.2f}" for m in mets], fontsize=8.5)
        ax.set_xlim(-0.6, len(mets) - 0.4)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#dee2e6", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel(f"metabolite, with true value ({unit}) — blue: sums; yellow: absent "
                       "from the truth", fontsize=9)
    h, lab = [], []
    for k in keys:
        c = cond[k]
        h.append(plt.Rectangle((0, 0), 1, 1, color=col_of(k)))
        lab.append((labels[k] + ", " if labels else "") + f"FWHM {c['fwhm']:.3f} ppm, S/N {c['snr']:.0f}")
    h.append(plt.Line2D([], [], marker="D", ls="", color="black", ms=4))
    lab.append("mean (bias)")
    fig.legend(h, lab, ncol=3 if labels else 4, fontsize=8.5, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 0.97))
    nd = len(next(iter(cond.values()))["err"]["NAA"])
    wide_fwhm = next(c["fwhm"] for k, c in cond.items() if k[0] != "own")
    fig.suptitle(title or f"Ideal {ir.REGION_NAME[name]} regional simulation — accuracy and precision "
                 f"at the five-session average's S/N, half and a third, at its own linewidth "
                 f"(blue) and broadened to {wide_fwhm:.3f} ppm (orange); {nd} draws each, "
                 f"tCr = {r['tcr_mm']:.2f} mM",
                 fontsize=10.5, y=0.997)
    sess = ", ".join([ir.SESSIONS[0]] + [x.replace("testcsi", "") for x in ir.SESSIONS[1:]])
    fig.text(0.01, 0.004, note or f"Truth = LCModel fit of the aligned sum of {sess} "
             "(default recon, per-coil ECC off, no HSVD); simulation = that truth "
             "(non-metabolite part included) + white noise, fitted with the real regional control. "
             "FWHM and S/N are LCModel's own (noiseless-fit FWHM; mean S/N of the draws). Box: "
             f"IQR; whiskers 2.5–97.5 %; axis fixed at {ylim[0]:g} to {ylim[1]:g} mM (beyond "
             "clipped). Undefined fits kept at the reported concentration.", fontsize=7.5,
             color="#5c6773", wrap=True, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.935))
    path = path or ir.OUT / f"ideal_{name}_six_conditions.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    rows = [dict(region=name, fwhm_ppm=round(cond[k]["fwhm"], 4), snr=round(cond[k]["snr"], 1),
                 metabolite=m, truth_mM=round(T[m], 3),
                 bias_mM=round(float(cond[k]["err"][m].mean()), 3),
                 sd_mM=round(float(cond[k]["err"][m].std(ddof=1)), 3),
                 noiseless_bias_mM=round(float(cond[k]["noiseless"][m]), 3))
            for k in keys for m in ROW1 + ROW2]
    if labels:
        for row, k in zip(rows, [k for k in keys for _ in ROW1 + ROW2]):
            row["condition"] = labels[k]
    with path.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--ylim", type=float, nargs=2, default=(-3.0, 4.0))
    ap.add_argument("--set", default="cortical", choices=tuple(ir.SETS))
    ap.add_argument("--regions", nargs="+", default=None,
                    help="default: acc wm75 (cortical), put (subcort)")
    a = ap.parse_args()
    if a.set == "cortical":
        for name in a.regions or ("acc", "wm75"):
            print(figure(name, region(name, a.draws, a.workers), a.ylim))
        return
    from mrsi_pipeline.lcmodel.tab import parse_tab
    from mrsi_pipeline.synthetic.study import SUBCORT_REGIONS
    ir.configure(a.set)
    for name in a.regions or ("put",):
        snr = parse_tab(ir.OUT / f"ideal_{name}_avg.tab").snr
        r = region(name, a.draws, a.workers, target_fwhm=SET_FWHM[a.set],
                   tcr_mm=SUBCORT_REGIONS[name]["tcr_mm"], avg_snr=snr)
        print(figure(name, r, a.ylim))


if __name__ == "__main__":
    main()
