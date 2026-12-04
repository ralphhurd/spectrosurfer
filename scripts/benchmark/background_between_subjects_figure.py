"""Between-subject vs within-subject background, one row per fitter (RH, 2026-12-04).

Two volunteers, each scanned twice (test-retest sets from ``invivo_testretest_set.py``,
fitted by all four fitters). If the non-metabolite background were a fixed shape, a
fixed prior (a measured MM spectrum, a stiff spline) would do; if it differs between
people by more than it differs between one person's two sessions, the fitter has to
estimate it per spectrum -- the case for a flexible background model.

Columns:
* a, the four backgrounds (spline + MM/lipid) overlaid: one colour per volunteer, solid
  test, dashed retest;
* b, differences: between volunteers (mean of B minus mean of A) and, for reference, each
  volunteer's own retest - test.

Scale: each fitter's curves are put back on the .RAW's amplitude scale (``align`` gain),
then each session divided by its tCr area (SpectroSurfer's Cre+PCr / FCALIB), in units of
the first set's test-session tCr peak height -- one unit for all fitters and sessions.
Axis: NAA peak at 2.008 ppm per session. rms over 1.8-3.6 ppm (3.6-4.2, the residual-water wings, left out) (and 0.5-1.8 ppm, where the
MM/lipid differences sit; not for Osprey, which fits 1.8-4.0 only).

    uv run --extra imaging python scripts/benchmark/background_between_subjects_figure.py \\
        --sets ~/Desktop/ideal_ref/testretest_acc_testcsi26_8_testcsi35_8:V4 \\
               ~/Desktop/ideal_ref/testretest_acc_testcsi25_14_testcsi30_8:V3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

BANDS = {"1.8–3.6": (1.8, 3.6), "0.5–1.8": (0.5, 1.8)}
WING = (3.6, 4.2)     # residual-water wings: shown hatched, left out of every rms (RH, 12-04)
VCOL = ("#2a78d6", "#d9480f")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", nargs="+", required=True, metavar="DIR:LABEL",
                    help="two sets: differences figure; three or more: SD between vs within volunteers")
    ap.add_argument("--pinned", nargs="+", metavar="DIR",
                    help="the same pairs refitted by LCModel with the first-order phase fixed at one "
                         "protocol-wide value (invivo_testretest_set.py --pin-degppm; in --sets order); "
                         "adds a SpectroSurfer row")
    ap.add_argument("--pinned-label", default="first-order phase fixed, all sessions")
    ap.add_argument("--unit", metavar="LABEL",
                    help="scale to this volunteer's test-session tCr peak height (default: tCr area only)")
    ap.add_argument("--out", type=Path, default=Path("~/Desktop/ideal_ref/testretest_between_subjects").expanduser())
    a = ap.parse_args()
    sets = [(Path(s.rsplit(":", 1)[0]).expanduser(), s.rsplit(":", 1)[1]) for s in a.sets]
    os.environ["SIX_WAYS_SET"] = str(sets[0][0])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    import background_residual_figure as brf
    import testretest_decomposition_figure as trf

    grid = np.arange(0.2, 4.2001, 0.002)
    rows = [(k, t) for k, t in trf.ROWS]
    pinned = [Path(x).expanduser() for x in (a.pinned or [])]
    if pinned:
        rows.insert(1, ("lcm_pinned", f"SpectroSurfer (LCModel), {a.pinned_label}"))
    # one unit: tCr height per tCr area, from SpectroSurfer on the first set's test session
    unit = None
    data = {}          # (fitter, volunteer, role) -> background on grid, per unit tCr area
    meta = {}
    for j, (d, vol) in enumerate(sets):
        man = json.loads((d / "benchmark_manifest.json").read_text())
        for c in man["conditions"]:
            meta[(vol, c["role"])] = c
            for k, _t in rows:
                # the phase-pinned row reads LCModel from its own set, scaled by that fit's tCr area
                sd, fk = (pinned[j], "lcm") if k == "lcm_pinned" else (d, k)
                brf.SET, brf.COMP = sd, sd / "components"
                if not brf.available(fk):
                    continue
                area = trf.tcr_area(sd, c["folder"])
                p, cur, h = trf.session(brf, fk, c["condition"], c["folder"])
                if a.unit and unit is None and k == "lcm" and c["role"] == "test" and vol == a.unit:
                    unit = area / h
                data[(k, vol, c["role"])] = np.interp(grid, p, cur["nonmet"] / area, left=np.nan, right=np.nan)
    if a.unit and unit is None:
        raise SystemExit(f"--unit {a.unit}: no such volunteer")
    data = {key: v * (unit or 1.0) for key, v in data.items()}
    exp = 0
    if not a.unit:                        # basis units are arbitrary: show them as a power of ten
        exp = int(np.floor(np.log10(np.nanmedian(np.abs(np.concatenate(list(data.values())))))))
        data = {key: v / 10.0 ** exp for key, v in data.items()}
    YLAB = "× tCr height\n(per unit tCr area)" if a.unit else f"background ÷ tCr area\n(× 10$^{{{exp}}}$, basis units)"
    SCALE = (f"divided by its tCr area (SpectroSurfer's fitted Cre+PCr), in units of the {a.unit} test "
             "session's tCr peak height" if a.unit else
             "divided by its tCr area (SpectroSurfer's fitted Cre+PCr amplitude, LCModel basis units; "
             "no reference session)")
    vols = [v for _d, v in sets]
    if len(sets) > 2:
        return many(a, sets, rows, data, meta, grid, pinned, brf, plt, np, pd, YLAB, SCALE)

    def rms(x, lo, hi):
        """rms over the band, or NaN when the fitter covers under half of it (Osprey below 1.8)."""
        x = x[(grid > lo) & (grid < hi)]
        return float(np.sqrt(np.nanmean(x ** 2))) if np.isfinite(x).mean() >= 0.5 else float("nan")

    fig = plt.figure(figsize=(11, 2.9 * len(rows) + 1.0))
    outer = fig.add_gridspec(len(rows), 2, hspace=0.45, wspace=0.18, width_ratios=[1.25, 1])
    scores = []
    for i, (k, title) in enumerate(rows):
        if (k, vols[0], "test") not in data:
            continue
        ax, dx = fig.add_subplot(outer[i, 0]), fig.add_subplot(outer[i, 1])
        for v, col in zip(vols, VCOL):
            for role, ls in (("test", "-"), ("retest", (0, (3, 1.5)))):
                ax.plot(grid, data[(k, v, role)], color=col, lw=1.1, ls=ls,
                        label=f"{v} {role} ({meta[(v, role)]['scan']})")
        mean = {v: (data[(k, v, "test")] + data[(k, v, "retest")]) / 2 for v in vols}
        between = mean[vols[1]] - mean[vols[0]]
        dx.plot(grid, between, color=brf.INK, lw=1.4, label=f"between: {vols[1]} − {vols[0]} (session means)")
        row = dict(fitter=title)
        for b, (lo, hi) in BANDS.items():
            row[f"between_rms_{b}"] = rms(between, lo, hi)
        for v, col in zip(vols, VCOL):
            w = data[(k, v, "retest")] - data[(k, v, "test")]
            dx.plot(grid, w, color=col, lw=0.9, ls=(0, (3, 1.5)), label=f"within {v}: retest − test")
            for b, (lo, hi) in BANDS.items():
                row[f"within_{v}_rms_{b}"] = rms(w, lo, hi)
        scores.append(row)
        txt = "\n".join(f"rms {b} ppm: between {row[f'between_rms_{b}']:.3f}, within "
                         + " / ".join(f"{row[f'within_{v}_rms_{b}']:.3f}" for v in vols)
                         for b in BANDS if np.isfinite(row[f"between_rms_{b}"]))
        dx.text(0.01, 0.03, txt, transform=dx.transAxes, fontsize=6.6, color=brf.MUTED, va="bottom")
        dx.axhline(0, color=brf.INK, lw=0.6)
        for x in (ax, dx):
            for lo, hi in brf.GLX_BAND:
                x.axvspan(lo, hi, color="#eef1f4", zorder=0)
            x.axvspan(*WING, facecolor="none", edgecolor="#c9ced6", hatch="////", lw=0, zorder=0)
            x.set_xlim(4.2, 0.2)
            brf._style(x)
        lim = 1.25 * max(float(np.nanmax(np.abs(c.get_ydata()))) for c in dx.lines)
        dx.set_ylim(-lim, lim)
        ax.set_title(f"{title}\na{i + 1}  background (spline + MM/lipid), four sessions", loc="left",
                     fontsize=8.5, color=brf.INK)
        dx.set_title(f"\nb{i + 1}  between vs within volunteer", loc="left", fontsize=8.5, color=brf.INK)
        ax.set_ylabel(YLAB, fontsize=7.5, color=brf.INK)
        if i == 0:
            ax.legend(loc="upper right", fontsize=6.8, frameon=False, labelcolor=brf.INK, ncol=2)
            dx.legend(loc="upper right", fontsize=6.8, frameon=False, labelcolor=brf.INK)
        if i == len(rows) - 1:
            for x in (ax, dx):
                x.set_xlabel("ppm", fontsize=8.5, color=brf.INK)
    desc = "; ".join(f"{v}: {meta[(v, 'test')]['scan']} / {meta[(v, 'retest')]['scan']} (FWHM "
                     f"{meta[(v, 'test')]['lcmodel_fwhm_ppm']} / {meta[(v, 'retest')]['lcmodel_fwhm_ppm']} ppm)"
                     for v in vols)
    fig.text(0.01, 0.004,
             f"ACC regional spectra, two volunteers each scanned twice ({desc}).\nEach session's background is "
             f"{SCALE}; one scale for all fitters. NAA at 2.008 ppm.\nOsprey fits 1.8–4.0 "
             "ppm only. Gray bands: Glu/Gln. Hatched: residual-water wings, left out of the rms."
             + (f" {a.pinned_label}: LCModel's DEGPPM fixed at one value for every session, DEGZER free." if pinned else ""), fontsize=7.5, color=brf.MUTED, va="bottom")
    fig.subplots_adjust(top=0.95, bottom=0.08, left=0.08, right=0.99)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.out / f"background_between_subjects_{'_'.join(vols)}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=170)
    plt.close(fig)
    t = pd.DataFrame(scores)
    t.to_csv(f"{stem}.csv", index=False, float_format="%.4f")
    print("wrote", f"{stem}.png")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t.round(3).to_string(index=False))
    return 0


MANY = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#17becf")


def many(a, sets, rows, data, meta, grid, pinned, brf, plt, np, pd, YLAB, SCALE) -> int:
    """Three or more volunteers: (a) each volunteer's session mean; (b) the background's
    between-volunteer SD vs its within-volunteer (test-retest) SD at each ppm.

    Within: sigma_w^2 = mean over volunteers of (retest - test)^2 / 2.
    Between: the variance of the volunteers' two-session means, less sigma_w^2 / 2 (what
    the session noise alone contributes to it), floored at 0 -- the one-way random-effects
    split, so sigma_b^2 / (sigma_b^2 + sigma_w^2) is the background's ICC."""
    vols = [v for _d, v in sets]
    fig = plt.figure(figsize=(11, 2.7 * len(rows) + 1.0))
    outer = fig.add_gridspec(len(rows), 2, hspace=0.5, wspace=0.18, width_ratios=[1.25, 1])
    scores = []
    for i, (k, title) in enumerate(rows):
        have = [v for v in vols if (k, v, "test") in data and (k, v, "retest") in data]
        if len(have) < 3:
            continue
        ax, dx = fig.add_subplot(outer[i, 0]), fig.add_subplot(outer[i, 1])
        T = np.array([data[(k, v, "test")] for v in have])
        R = np.array([data[(k, v, "retest")] for v in have])
        M = (T + R) / 2
        for v, m in zip(have, M):
            ax.plot(grid, m, color=MANY[vols.index(v) % len(MANY)], lw=1.0, label=v)
        with np.errstate(invalid="ignore"):
            w2 = np.nanmean((R - T) ** 2 / 2, axis=0)
            b2 = np.clip(np.nanvar(M, axis=0, ddof=1) - w2 / 2, 0, None)
        sw, sb = np.sqrt(w2), np.sqrt(b2)
        dx.plot(grid, sb, color=brf.INK, lw=1.4, label="between volunteers (SD)")
        dx.plot(grid, sw, color=brf.MUTED, lw=1.1, ls=(0, (3, 1.5)), label="within volunteer, test-retest (SD)")
        row = dict(fitter=title, n_volunteers=len(have))
        lines = []
        for b, (lo, hi) in BANDS.items():
            sel = (grid > lo) & (grid < hi)
            if np.isfinite(w2[sel]).mean() < 0.5:
                continue
            B, W = np.nanmean(b2[sel]), np.nanmean(w2[sel])
            row[f"between_sd_{b}"], row[f"within_sd_{b}"] = np.sqrt(B), np.sqrt(W)
            row[f"icc_{b}"] = B / (B + W)
            lines.append(f"{b} ppm: between {np.sqrt(B):.3g}, within {np.sqrt(W):.3g}, ICC {B / (B + W):.2f}")
        lines[0] = "rms " + lines[0]
        scores.append(row)
        dx.text(0.01, 0.97, "\nrms ".join(lines), transform=dx.transAxes, fontsize=6.6,
                color=brf.MUTED, va="top")
        for x in (ax, dx):
            for lo, hi in brf.GLX_BAND:
                x.axvspan(lo, hi, color="#eef1f4", zorder=0)
            x.axvspan(*WING, facecolor="none", edgecolor="#c9ced6", hatch="////", lw=0, zorder=0)
            x.set_xlim(4.2, 0.2)
            brf._style(x)
        dx.set_ylim(0, 1.6 * float(np.nanmax(np.r_[sb, sw])))
        ax.set_title(f"{title}\na{i + 1}  background (spline + MM/lipid), mean of each volunteer's two sessions",
                     loc="left", fontsize=8.5, color=brf.INK)
        dx.set_title(f"\nb{i + 1}  between vs within volunteer", loc="left", fontsize=8.5, color=brf.INK)
        ax.set_ylabel(YLAB, fontsize=7.5, color=brf.INK)
        if i == 0:
            ax.legend(loc="upper right", fontsize=6.8, frameon=False, labelcolor=brf.INK, ncol=4)
            dx.legend(loc="upper right", bbox_to_anchor=(1.0, 0.8), fontsize=6.8, frameon=False,
                      labelcolor=brf.INK)
        if i == len(rows) - 1:
            for x in (ax, dx):
                x.set_xlabel("ppm", fontsize=8.5, color=brf.INK)
    unit_vol = a.unit or vols[0]
    pairs = ", ".join(f"{v} {meta[(v, 'test')]['scan'].replace('testcsi', '')}/"
                      f"{meta[(v, 'retest')]['scan'].replace('testcsi', '')}" for v in vols)
    fig.text(0.01, 0.004,
             f"ACC regional spectra, {len(vols)} volunteers each scanned twice ({pairs}).\nEach session's "
             f"background is {SCALE}. NAA at 2.008 ppm.\nBetween-volunteer SD is the "
             "random-effects component (variance of session means less half the within variance).\n"
             "Osprey fits 1.8–4.0 ppm only. Gray bands: Glu/Gln. Hatched: residual-water wings, left out of the rms."
             + (f"\n{a.pinned_label}: LCModel's DEGPPM fixed at one value for every session (the cohort mean), DEGZER free." if pinned else ""),
             fontsize=7.5, color=brf.MUTED, va="bottom")
    fig.subplots_adjust(top=0.96, bottom=0.085, left=0.08, right=0.99)
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.out / f"background_between_subjects_{len(vols)}volunteers"
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=170)
    plt.close(fig)
    t = pd.DataFrame(scores)
    t.to_csv(f"{stem}.csv", index=False, float_format="%.4f")
    print("wrote", f"{stem}.png")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(t.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
