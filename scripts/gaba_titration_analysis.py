"""Analyse a GABA titration (``mrsi-bias arm2 --metabolite GABA``).

Compares the two region estimators on the GABA response:

* ``fit_of_avg``  (the ``sum5x5`` column) -- average-then-fit: sum the region's
  sub-voxel spectra, fit once. High per-fit SNR. What you do for an ACC ROI.
* ``avg_of_fits`` -- fit-then-average: fit each sub-voxel (low per-fit SNR) and
  average. Prefers the true within-acquisition ``avg25`` column (25 sub-voxels
  fitted then averaged, from ``mrsi-bias arm2 --avg-subvoxels``) when the run has
  it; otherwise falls back to the ``voxel`` column, whose replicate ensemble
  estimates the same per-sub-voxel bias.

🔑 The finding this script is built to show: **GABA bias is a universal function
of per-fit SNR.** Slope (measured-vs-true) and the non-negativity floor at true
GABA = 0 collapse onto one curve against per-fit SNR regardless of estimator, so
``fit_of_avg`` beats ``avg_of_fits`` *entirely by raising per-fit SNR* (a region
sum of N sub-voxels buys ~sqrt(N)). At usable SNR the residual bias is mild
**underestimation** (slope < 1), not the real-world MM-driven overestimation --
the stiff LCModel baseline (DKNTMN) absorbs the unmodelled MM instead of GABA
inflating. At low SNR GABA collapses to a ~0.08/tCr non-negativity floor and is
undetectable. Medians are used throughout: the estimates are right-skewed at low
SNR (bounded at zero, unbounded above).

Usage::

    uv run --extra imaging python scripts/gaba_titration_analysis.py \\
        ~/Desktop/gaba_titration/arm2_results.csv \\
        --out ~/Desktop/gaba_titration/gaba_titration_analysis.png
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

#: The reference GABA/tCr (scale 1.0) at the testcsi53 truth; the bias is read
#: here as well as via the slope. Overridable on the command line.
DEFAULT_REF = 0.14096

def resolve_estimators(g):
    """Display label -> (csv estimator name, colour).

    fit_of_avg is always ``sum5x5`` (average-then-fit). For avg_of_fits, prefer
    the true within-acquisition ``avg25`` (25 sub-voxels fitted then averaged,
    from ``--avg-subvoxels``) if the run has it; otherwise fall back to the
    ``voxel`` proxy (the replicate ensemble of the centre sub-voxel).
    """
    names = {est for est, _, _ in g}
    if "avg25" in names:
        avg = ("avg_of_fits (25 sub-voxels)", "avg25")
    else:
        avg = ("avg_of_fits (per sub-voxel)", "voxel")
    return {"fit_of_avg (region sum)": ("sum5x5", "#1f77b4"),
            avg[0]: (avg[1], "#e6550d")}


def load(path: Path):
    """``(estimator, linewidth, sigma) -> {truth: [measured]}`` plus SNR lists."""
    g: dict = defaultdict(lambda: defaultdict(list))
    snr: dict = defaultdict(list)
    for r in csv.DictReader(path.open()):
        if r["metabolite"] != "GABA":
            continue
        k = (r["estimator"], float(r["linewidth_ppm"]), float(r["sigma"]))
        g[k][float(r["truth"])].append(float(r["measured"]))
        snr[k].append(float(r["snr"]))
    if not g:
        raise SystemExit(f"error: no GABA rows in {path} (was --metabolite GABA?)")
    return g, snr


def curve(g, snr, est, lw, sig):
    """Median response at ``(est, lw, sig)``: ``(x, y, slope, intercept, snr)``."""
    d = g[(est, lw, sig)]
    xs = sorted(d)
    x = np.array(xs)
    y = np.array([st.median(d[t]) for t in xs])
    slope, intercept = np.polyfit(x, y, 1)
    return x, y, float(slope), float(intercept), st.median(snr[(est, lw, sig)])


def _axes_dims(g):
    lws = sorted({lw for _, lw, _ in g})
    sigs = sorted({s for _, _, s in g})
    return lws, sigs


def med_at(g, est, lw, sig, truth):
    """Median measured value at one truth rung, or NaN if that rung is absent."""
    vals = g[(est, lw, sig)].get(truth)
    return st.median(vals) if vals else float("nan")


def render(g, snr, out: Path, ref: float, est_map) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lws, sigs = _axes_dims(g)
    markers = ("o", "s", "^", "v", "D")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))

    # (0,0) response at the lowest-but-one SNR (a mid rung of the noise ladder)
    lw0 = lws[len(lws) // 2]
    sig0 = sigs[-2] if len(sigs) > 1 else sigs[-1]
    ax = axes[0, 0]
    ax.plot([0, ref * 3], [0, ref * 3], "k--", lw=1, alpha=0.6, label="identity")
    for lab, (est, c) in est_map.items():
        d = g[(est, lw0, sig0)]
        for t in sorted(d):
            ax.plot([t] * len(d[t]), d[t], ".", color=c, alpha=0.22, ms=4)
        x, y, sl, _, s = curve(g, snr, est, lw0, sig0)
        ax.plot(x, y, "-o", color=c, lw=2.2, label=f"{lab}  (SNR {s:.0f}, slope {sl:.2f})")
    ax.set_title(f"Response at low SNR (lw {lw0}, σ {sig0})", fontweight="bold")
    ax.set_xlabel("true GABA / tCr")
    ax.set_ylabel("measured GABA / tCr")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    def _sweep(ax, value_fn, title, ylabel, hline=None):
        for lab, (est, c) in est_map.items():
            for lw, mk in zip(lws, markers):
                xs = [curve(g, snr, est, lw, s)[4] for s in sigs]
                ys = [value_fn(est, lw, s) for s in sigs]
                ax.plot(xs, ys, mk + "-", color=c, alpha=0.85, ms=5,
                        label=f"{lab.split()[0]} lw{lw}")
        if hline is not None:
            ax.axhline(hline, color="0.5", ls=":", lw=1)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("per-fit SNR")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.grid(alpha=0.25)

    _sweep(axes[0, 1], lambda e, lw, s: curve(g, snr, e, lw, s)[2],
           "Response slope vs per-fit SNR", "measured-vs-true slope", hline=1.0)
    axes[0, 1].legend(fontsize=6, ncol=2)
    _sweep(axes[1, 0], lambda e, lw, s: med_at(g, e, lw, s, 0.0),
           "Non-negativity floor at true GABA = 0", "measured GABA / tCr at truth 0")
    _sweep(axes[1, 1], lambda e, lw, s: med_at(g, e, lw, s, ref) - ref,
           f"Bias at reference GABA ({ref:.2f}/tCr)", "measured − true (/tCr)", hline=0.0)

    fig.suptitle("GABA titration — fit-of-average (region sum) vs average-of-fits (per sub-voxel)\n"
                 "blue = fit_of_avg (ACC-like region), orange = avg_of_fits (individual sub-voxels)",
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=135)
    return out


def print_table(g, snr, ref: float, est_map) -> None:
    lws, sigs = _axes_dims(g)
    print(f"{'lw':>5}{'sigma':>8}{'estimator':>13}{'SNR':>5}  slope  floor@0  bias@ref")
    for lw in lws:
        for sig in sigs:
            for lab, (est, c) in est_map.items():
                x, y, sl, ic, s = curve(g, snr, est, lw, sig)
                floor = med_at(g, est, lw, sig, 0.0)
                bias = med_at(g, est, lw, sig, ref) - ref
                print(f"{lw:>5}{sig:>8}{est:>13}{s:>5.0f}  {sl:5.2f}  {floor:+.3f}   {bias:+.3f}")
            print()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", type=Path, help="arm2_results.csv from a GABA arm-2 run.")
    p.add_argument("--out", type=Path, default=None,
                   help="Output PNG (default: gaba_titration_analysis.png beside the CSV).")
    p.add_argument("--ref", type=float, default=DEFAULT_REF,
                   help="Reference GABA/tCr to read the bias at (default 0.14096).")
    args = p.parse_args(argv)

    g, snr = load(args.results.expanduser())
    est_map = resolve_estimators(g)
    print_table(g, snr, args.ref, est_map)
    out = args.out or args.results.expanduser().with_name("gaba_titration_analysis.png")
    wrote = render(g, snr, out.expanduser(), args.ref, est_map)
    print(f"wrote {wrote}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
