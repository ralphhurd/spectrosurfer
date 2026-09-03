"""Condition a GABA titration on a real region and plot both estimators.

Given a GABA ``arm2_results.csv`` (ideally from ``mrsi-bias arm2 --avg-subvoxels``
run near the region's linewidth) and the region's own fit parameters, this places
the region on the measured-vs-true GABA response for the two estimators:

* **fit-of-average** -- fit the region-summed spectrum once, at the region S/N.
  This is what an LCModel region fit reports.
* **average-of-fits** -- fit each voxel and average, at the *extrapolated*
  per-voxel S/N = ``region S/N / sqrt(n_eff)``.

Because GABA bias is a universal function of per-fit S/N (see
``gaba_titration_analysis.py``), each curve is read from the titration by
interpolating the per-truth median in log-S/N to the target per-fit S/N, pooling
every (estimator, sigma) cell -- so the run only has to *bracket* the two target
S/Ns, not hit them exactly.

It then back-maps the region's measured value through the fit-of-average response
to an implied true GABA, and shows what average-of-fits would have read at that
truth. ``--crlb`` adds the second figure with the region's CRLB band (and its
propagation to the true axis) plus the sim's replicate-spread bands.

Example (the testcsi39_8 ACC: 11.36 eff voxels, S/N 38, GABA 0.082/tCr, 27% CRLB)::

    uv run --extra imaging python scripts/gaba_region_estimators.py \\
        ~/Desktop/gaba_acc_targeted/arm2_results.csv \\
        --region-snr 38 --n-eff 11.36 --measured 0.082 --crlb 0.27 \\
        --label "testcsi39_8 ACC" --out-prefix ~/Desktop/gaba_acc_targeted/acc

``--overview`` batches a whole study into one forest figure (measured → de-biased
true per region) from a manifest CSV whose columns are ``label, results,
region_snr, n_eff, measured, crlb`` — ``results`` the arm2 CSV whose linewidth
matches that region's FWHM::

    uv run --extra imaging python scripts/gaba_region_estimators.py \\
        --overview study_manifest.csv --out overview.png
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

BLUE, ORANGE = "#1f77b4", "#e6550d"


def load(path: Path, metabolite: str):
    """``(est, sigma) -> {truth: [measured]}`` and ``-> [snr]`` for one metabolite."""
    meas: dict = defaultdict(lambda: defaultdict(list))
    snr: dict = defaultdict(list)
    for r in csv.DictReader(path.open()):
        if r["metabolite"] != metabolite or r["measured"] == "":
            continue
        k = (r["estimator"], float(r["sigma"]))
        meas[k][float(r["truth"])].append(float(r["measured"]))
        snr[k].append(float(r["snr"]))
    if not meas:
        raise SystemExit(f"error: no {metabolite} rows in {path}")
    return meas, snr


def curve_at_snr(meas, snr, truths, target_snr):
    """Median (and replicate-SD) response at a target per-fit S/N.

    Pools every (estimator, sigma) cell: at each truth, interpolate the cells'
    median measured value in log-S/N to ``target_snr``. Bias is a universal
    function of per-fit S/N, so the cell's estimator does not matter -- only its
    S/N. ``np.interp`` clamps outside the run's S/N range.
    """
    cells = sorted(meas, key=lambda k: st.median(snr[k]))
    logs = np.array([np.log(st.median(snr[k])) for k in cells])
    med = np.empty(len(truths))
    sd = np.empty(len(truths))
    for i, t in enumerate(truths):
        ys = np.array([st.median(meas[k][t]) if meas[k].get(t) else np.nan for k in cells])
        ss = np.array([st.pstdev(meas[k][t]) if meas[k].get(t) else np.nan for k in cells])
        ok = ~np.isnan(ys)
        med[i] = np.interp(np.log(target_snr), logs[ok], ys[ok])
        sd[i] = np.interp(np.log(target_snr), logs[ok], ss[ok])
    return med, sd


def _line(truths, y):
    slope, intercept = np.polyfit(truths, y, 1)
    return float(slope), float(intercept)


def render(truths, foa, foa_sd, aof, aof_sd, region_snr, voxel_snr, measured,
           crlb, label, out: Path, with_crlb: bool, foa_only: bool = False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    slf, icf = _line(truths, foa)
    sla, ica = _line(truths, aof)
    true = (measured - icf) / slf
    aof_at = sla * true + ica
    xx = np.array([0.0, truths.max() * 1.06])

    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    ax.plot(xx, xx, "k--", lw=1, alpha=0.55, label="identity (unbiased)")
    ax.plot(xx, slf * xx + icf, "-", color=BLUE, lw=2.4,
            label=f"fit-of-average (S/N {region_snr:.0f})  slope {slf:.2f}")
    ax.plot(truths, foa, "o", color=BLUE, ms=5)
    if not foa_only:
        ax.plot(xx, sla * xx + ica, "-", color=ORANGE, lw=2.4,
                label=f"average-of-fits (S/N {voxel_snr:.1f})  slope {sla:.2f}")
        ax.plot(truths, aof, "s", color=ORANGE, ms=5)

    if with_crlb:
        dM = measured * crlb
        dtrue = dM / slf
        ax.fill_between(truths, foa - foa_sd, foa + foa_sd, color=BLUE, alpha=0.15)
        ax.axhspan(measured - dM, measured + dM, color=BLUE, alpha=0.12,
                   label=f"region {crlb:.0%} CRLB band")
        ax.axvspan(true - dtrue, true + dtrue, color="0.5", alpha=0.10)
        ax.errorbar([true], [measured], yerr=dM, fmt="*", color=BLUE, ms=16,
                    capsize=5, zorder=6)
        if not foa_only:
            ax.fill_between(truths, aof - aof_sd, aof + aof_sd, color=ORANGE, alpha=0.15)
            outside = "above" if aof_at > measured + dM else "within"
            ax.annotate(f"average-of-fits: {aof_at:.3f}/tCr\n({outside} the CRLB band)",
                        xy=(true, aof_at), xytext=(true + 0.12, xx[1] * 0.80),
                        ha="left", va="top", fontsize=9, color=ORANGE,
                        arrowprops=dict(arrowstyle="->", color=ORANGE))
        ax.annotate(f"implied true GABA\n{true:.3f} ± {dtrue:.3f}/tCr",
                    xy=(true, -0.005), xytext=(true + 0.012, -0.017), fontsize=9, color="0.3")
        sub = "shaded = sim replicate spread; horizontal = region CRLB; grey = propagated true"
    else:
        ax.axhline(measured, color=BLUE, ls=":", lw=1.1)
        ax.axvline(true, color="0.4", ls=":", lw=1.1)
        ax.plot([true], [measured], "*", color=BLUE, ms=16, zorder=6)
        if not foa_only:
            ax.plot([true], [aof_at], "*", color=ORANGE, ms=16, zorder=6)
            ax.annotate(f"average-of-fits would read\n{aof_at:.3f}/tCr",
                        xy=(true, aof_at), xytext=(true + 0.12, xx[1] * 0.80),
                        ha="left", va="top", fontsize=9, color=ORANGE,
                        arrowprops=dict(arrowstyle="->", color=ORANGE))
        ax.annotate(f"implied true GABA {true:.3f}/tCr", xy=(true, -0.005),
                    xytext=(true + 0.012, -0.017), fontsize=9, color="0.3")
        sub = "region measurement back-mapped through the fit-of-average response"

    ax.annotate(f"{label} fit-of-average\nmeasured {measured:.3f}/tCr",
                xy=(true, measured), xytext=(true + 0.11, measured - 0.05),
                fontsize=9, color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE))
    headline = ("GABA/tCr: fit-of-average (average-then-fit)" if foa_only
                else "GABA/tCr: fit-of-average vs average-of-fits")
    ax.set_title(f"{label} — {headline}\n{sub}", fontsize=11, fontweight="bold")
    ax.set_xlabel("true GABA / tCr")
    ax.set_ylabel("measured GABA / tCr")
    ax.set_xlim(-0.005, xx[1])
    ax.set_ylim(-0.02, xx[1])
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    return slf, icf, sla, ica, true, aof_at


def _debias(results: Path, region_snr, n_eff, measured, crlb, metabolite):
    """Fit-of-average slope/intercept at ``region_snr`` and the implied true value."""
    meas, snr = load(results.expanduser(), metabolite)
    truths = np.array(sorted({t for cell in meas.values() for t in cell}))
    foa, _ = curve_at_snr(meas, snr, truths, region_snr)
    slope, intercept = _line(truths, foa)
    true = (measured - intercept) / slope
    dM = measured * crlb
    return {"slope": slope, "intercept": intercept, "true": true,
            "dM": dM, "dtrue": dM / slope}


def render_overview(rows, out: Path, metabolite: str):
    """One forest plot: per region, measured (fit-of-average) → de-biased true."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda r: r["true"])
    xmax = max(r["true"] + r["dtrue"] for r in rows) * 1.06
    fig, ax = plt.subplots(figsize=(9.6, 1.4 + 0.9 * len(rows)))
    for i, r in enumerate(rows):
        ax.plot([r["measured"], r["true"]], [i, i], "-", color="0.65", lw=2, zorder=1)
        ax.errorbar([r["measured"]], [i], xerr=r["dM"], fmt="o", color=BLUE, ms=9,
                    capsize=4, zorder=3,
                    label="measured (fit-of-average) ± CRLB" if i == 0 else None)
        ax.errorbar([r["true"]], [i], xerr=r["dtrue"], fmt="D", color="#238b45", ms=9,
                    capsize=4, zorder=3,
                    label=f"implied true {metabolite} (de-biased)" if i == 0 else None)
        bracket = f"S/N {r['region_snr']:.0f}, n_eff {r['n_eff']:.1f}"
        if r.get("fwhm"):
            bracket += f", FWHM {r['fwhm']:.3f}"
        ax.text(xmax * 0.015, i + 0.30, f"{r['label']}  ({bracket})",
                fontsize=9, color="0.2")
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) + 0.05)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(f"{metabolite} / tCr")
    ax.set_title(f"{metabolite}/tCr across regions: measured (fit-of-average) → de-biased true\n"
                 "the region-summed fit under-reads modestly; the bar is the de-bias correction",
                 fontweight="bold", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)


def run_overview(manifest: Path, out: Path, metabolite: str) -> int:
    """Batch a per-region manifest CSV into one overview figure.

    Manifest columns: ``label, results, region_snr, n_eff, measured, crlb`` — one
    row per region, ``results`` being the arm2 CSV whose linewidth matches that
    region's FWHM (so mixed-linewidth studies list different CSVs per row).
    """
    rows = []
    for r in csv.DictReader(manifest.expanduser().open()):
        crlb = float(r.get("crlb") or 0.27)
        d = _debias(Path(r["results"]), float(r["region_snr"]), float(r["n_eff"]),
                    float(r["measured"]), crlb, metabolite)
        rows.append({"label": r["label"], "measured": float(r["measured"]),
                     "crlb": crlb, "region_snr": float(r["region_snr"]),
                     "n_eff": float(r["n_eff"]),
                     "fwhm": float(r["fwhm"]) if r.get("fwhm") else None, **d})
    if not rows:
        raise SystemExit(f"error: no rows in {manifest}")
    render_overview(rows, out.expanduser(), metabolite)
    for r in sorted(rows, key=lambda x: x["true"]):
        print(f"  {r['label']:14} S/N {r['region_snr']:.0f}  measured {r['measured']:.3f} "
              f"-> true {r['true']:.3f} ± {r['dtrue']:.3f}/tCr")
    print(f"  wrote {out}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", type=Path, nargs="?",
                   help="arm2_results.csv (GABA arm-2 run). Omit in --overview mode.")
    p.add_argument("--overview", type=Path, default=None,
                   help="Batch a per-region manifest CSV (columns: label, results, "
                        "region_snr, n_eff, measured, crlb) into one forest figure "
                        "of measured → de-biased true; requires --out.")
    p.add_argument("--out", type=Path, default=None, help="Output PNG for --overview.")
    p.add_argument("--region-snr", type=float,
                   help="The region fit's own S/N (fit-of-average).")
    p.add_argument("--n-eff", type=float,
                   help="Effective voxels in the region; per-voxel S/N = region/sqrt(n_eff).")
    p.add_argument("--measured", type=float,
                   help="The region's measured GABA/tCr (fit-of-average).")
    p.add_argument("--crlb", type=float, default=0.27,
                   help="Region GABA CRLB as a fraction (e.g. 0.27 for 27%%).")
    p.add_argument("--metabolite", default="GABA")
    p.add_argument("--label", default="region")
    p.add_argument("--out-prefix", type=Path, default=None,
                   help="Writes <prefix>_estimators.png and <prefix>_estimators_crlb.png "
                        "(default: beside the CSV).")
    p.add_argument("--fit-of-avg-only", action="store_true",
                   help="Plot only the fit-of-average (average-then-fit) curve — the "
                        "region measurement de-biased against its own response, with the "
                        "CRLB band. Omits the average-of-fits comparison curve.")
    args = p.parse_args(argv)

    if args.overview is not None:
        if args.out is None:
            p.error("--overview requires --out")
        return run_overview(args.overview, args.out, args.metabolite)

    missing = [n for n, v in (("results", args.results), ("--region-snr", args.region_snr),
                              ("--n-eff", args.n_eff), ("--measured", args.measured)) if v is None]
    if missing:
        p.error(f"single-region mode needs {', '.join(missing)} (or use --overview)")

    meas, snr = load(args.results.expanduser(), args.metabolite)
    truths = np.array(sorted({t for cell in meas.values() for t in cell}))
    voxel_snr = args.region_snr / np.sqrt(args.n_eff)
    foa, foa_sd = curve_at_snr(meas, snr, truths, args.region_snr)
    aof, aof_sd = curve_at_snr(meas, snr, truths, voxel_snr)

    prefix = args.out_prefix or args.results.expanduser().with_suffix("")
    prefix = prefix.expanduser()
    r1 = render(truths, foa, foa_sd, aof, aof_sd, args.region_snr, voxel_snr,
                args.measured, args.crlb, args.label,
                prefix.with_name(prefix.name + "_estimators.png"), with_crlb=False,
                foa_only=args.fit_of_avg_only)
    render(truths, foa, foa_sd, aof, aof_sd, args.region_snr, voxel_snr,
           args.measured, args.crlb, args.label,
           prefix.with_name(prefix.name + "_estimators_crlb.png"), with_crlb=True,
           foa_only=args.fit_of_avg_only)

    slf, icf, sla, ica, true, aof_at = r1
    print(f"{args.label}: region S/N {args.region_snr:.0f}, per-voxel S/N "
          f"{voxel_snr:.1f} (n_eff {args.n_eff})")
    print(f"  fit-of-average : slope {slf:.2f}, intercept {icf:+.3f}")
    print(f"  average-of-fits: slope {sla:.2f}, intercept {ica:+.3f}")
    print(f"  measured {args.measured:.3f}/tCr -> implied true {true:.3f}/tCr; "
          f"average-of-fits would read {aof_at:.3f}/tCr")
    print(f"  wrote {prefix.name}_estimators.png and {prefix.name}_estimators_crlb.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
