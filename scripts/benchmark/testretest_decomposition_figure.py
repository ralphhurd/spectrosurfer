"""Test vs retest: complete fit, background and metabolites, one row per fitter (RH, 2026-12-04).

The in-vivo counterpart of ``fit_decomposition_figure.py`` (Figs 1-2 of the separation
report). There is no truth, so each fitter is judged by how well it repeats itself on the
same volunteer scanned twice: the background is anatomy and shim, and should repeat; a
fitter whose split between background and metabolites is unstable shows it here even
when both fits look good.

Input: a set from ``invivo_testretest_set.py`` (two conditions, test and retest), fitted by
SpectroSurfer (its .COORD), MRSpecLAB (``mrspeclab_run.py six-ways --arm ourbasis``),
Osprey-MRSI (``osprey_six_ways_components.m`` with our basis, its own 1.8-4.0 ppm window) and
ABfit (``abfit_six_ways.R`` + ``abfit_curves.R``, our basis).

Columns:
* a, complete fit: data (thin) and fit (thick) of each session; residual (data - fit) below;
* b, background (spline + the fitter's MM/lipid): test and retest; retest - test below;
* c, metabolites (sum of the metabolite components): test and retest; retest - test below.

Scale (RH, 2026-12-04: area, not height): each fitter's curves are first put back on the
amplitude scale of the measured spectrum (the fitter's data matched to the .RAW by
``background_residual_figure.align``: gain, shift, phase), then each session is divided by
its tCr AREA -- SpectroSurfer's fitted Cre+PCr over the control's FCALIB, one factor per
session for all four fitters -- and the whole set is expressed in units of the test
session's data tCr peak height. A peak height would make a broader-lined session's broad
background look taller (testcsi25_14 0.029 vs 30_8 0.038 ppm). Axis: each
session's curves are shifted so its data's NAA peak sits at 2.008 ppm (LCModel's), so
test and retest share one axis per fitter. Writes ``<set>/testretest_decomposition.{png,pdf}``
and ``<set>/testretest_scores.csv``.

    uv run --extra imaging python scripts/benchmark/testretest_decomposition_figure.py \\
        --set ~/Desktop/ideal_ref/testretest_acc_testcsi26_8_testcsi35_8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROWS = [("lcm", "SpectroSurfer (LCModel), our basis + our control"),
        ("msl_ourbasis", "MRSpecLAB, our basis + its control"),
        ("osp_ourbasis", "Osprey-MRSI, our basis, its window 1.8–4.0 ppm"),
        ("abf_ourbasis", "ABfit (spant), our basis + its simulated MM/lipids")]
#: ratio to tCr: name -> components, in each fitter's vocabulary (LCModel's .tab, the others' CSVs)
SUMS = {"tNAA": ({"NAA", "NAAG"}, {"NAA", "NAAG"}),
        "Glx": ({"Glu", "Gln"}, {"Glu", "Gln"}),
        "mI": ({"MYO"}, {"mI"}),
        "tCho": ({"GPC", "Pch"}, {"GPC", "PCh"}),
        "GABA": ({"GABA"}, {"GABA"}),
        "GSH": ({"GSH"}, {"GSH"})}
TCR = ({"Cre", "PCr"}, {"Cr", "PCr"})
WINDOW = (1.8, 3.6)      # rms window; 3.6-4.2 (residual-water wings) left out (RH, 12-04)
TCR_BAND, NAA_BAND, NAA_PPM = (2.95, 3.10), (1.90, 2.12), 2.008


def ratios(brf, SET, key, cond, folder) -> dict:
    """Metabolite / tCr from each fitter's own amplitudes (the measured spectrum, draw 0)."""
    import pandas as pd
    if key == "lcm":
        from mrsi_pipeline.lcmodel.tab import parse_tab
        amp = {c.metabolite: c.concentration for c in parse_tab(SET / folder / "noiseless.tab").concentrations}
        vocab = 0
    else:
        src, arm = key.split("_", 1)
        f = {"msl": SET / "mrspeclab" / f"mrspeclab_{arm}_fits.csv",
             "osp": SET / f"osprey_{arm}" / f"osprey_{arm}_fits.csv",
             "abf": SET / "abfit" / f"abfit_{arm}_fits.csv"}[src]
        t = pd.read_csv(f)
        t = t[(t.condition == cond) & (t.draw == 0)]
        amp = dict(zip(t.metabolite.astype(str).str.strip('"'), t.amplitude))
        vocab = 1
    tcr = sum(amp.get(m, 0.0) for m in TCR[vocab])
    return {n: sum(amp.get(m, 0.0) for m in comps[vocab]) / tcr for n, comps in SUMS.items()}


def tcr_area(SET, folder) -> float:
    """SpectroSurfer's tCr area for a session, in the .RAW's amplitude units: LCModel reports
    area x FCALIB as the concentration, and FCALIB differs per session (its SVS anchor)."""
    import re
    from mrsi_pipeline.lcmodel.tab import parse_tab
    c = parse_tab(SET / folder / "noiseless.tab").by_metabolite()
    ctl = (SET / folder / "noiseless.CONTROL").read_text()
    m = re.search(r"^\s*FCALIB\s*=\s*(\S+)", ctl, re.M | re.I)
    return (c["Cre"].concentration + c["PCr"].concentration) / (float(m.group(1)) if m else 1.0)


def session(brf, key, cond, folder):
    """One session's curves on a common axis, in the .RAW's amplitude units, and the data's
    tCr peak height in those units."""
    import numpy as np
    from mrs_core.lcmodel.raw import read_raw
    nl, _ = brf.curves(key, cond, 1)
    p = np.asarray(nl["ppm"], float)
    get = {f: np.asarray(nl[f], float)[0] for f in ("data", "fit", "nonmet", "met")}
    to_f, misfit, _info = brf.align(p, get["data"], brf._spec(read_raw(brf.SET / folder / "noiseless.RAW")[0]))
    if misfit > 0.02:
        raise SystemExit(f"{key} {cond}: its data does not match the .RAW (misfit {misfit:.3f})")
    get = {f: v / to_f.gain for f, v in get.items()}
    w = np.flatnonzero((p > NAA_BAND[0]) & (p < NAA_BAND[1]))
    i = w[np.argmax(get["data"][w])]
    # sub-point peak position (parabola through the top three points): the points are
    # ~0.01 ppm apart, and a half-point offset between sessions leaves derivative-shaped
    # spikes at every sharp peak in retest - test
    y0, y1, y2 = get["data"][i - 1:i + 2]
    frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    peak = p[i] + frac * (p[i + 1] - p[i - 1]) / 2
    p = p + (NAA_PPM - peak)
    w = (p > TCR_BAND[0]) & (p < TCR_BAND[1])
    h = np.nanmax(get["data"][w])
    o = np.argsort(p)
    return p[o], {f: v[o] for f, v in get.items()}, h


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--rows", nargs="+", metavar="KEY", help="fitter keys; default the four above")
    ap.add_argument("--note", default="", help="appended to each row title and the caption, e.g. a fixed phase")
    a = ap.parse_args()
    os.environ["SIX_WAYS_SET"] = str(a.set.expanduser())      # before the import: it fixes SET
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    import background_residual_figure as brf

    SET = brf.SET
    man = json.loads((SET / "benchmark_manifest.json").read_text())
    test, retest = (next(c for c in man["conditions"] if c["role"] == r) for r in ("test", "retest"))
    rows = [(k, t) for k, t in ROWS if (not a.rows or k in a.rows) and brf.available(k)]
    colour = {k: c for k, _b, _l, c, _s in brf.FITTERS}
    region = test["condition"].split("_")[0].rstrip("0123456789").upper()
    grid = np.arange(0.2, 4.2001, 0.002)
    cols = [("fit", "complete fit (metabolites + background)"),
            ("nonmet", "background alone (spline + MM/lipid)"),
            ("met", "metabolites alone")]
    scores = []
    area = {c["role"]: tcr_area(SET, c["folder"]) for c in (test, retest)}
    fig = plt.figure(figsize=(13, 3.1 * len(rows) + 1.0))
    outer = fig.add_gridspec(len(rows), 3, hspace=0.42, wspace=0.22)
    for i, (k, title) in enumerate(rows):
        S, H = {}, {}
        for c in (test, retest):
            p, cur, H[c["role"]] = session(brf, k, c["condition"], c["folder"])
            f_area = area["test"] / area[c["role"]]            # tCr area matched to the test session
            S[c["role"]] = {f: np.interp(grid, p, v * f_area, left=np.nan, right=np.nan)
                            for f, v in cur.items()}
        unit = H["test"]                                        # test data's tCr height (this fitter)
        S = {r: {f: v / unit for f, v in d.items()} for r, d in S.items()}
        inwin = (grid > WINDOW[0]) & (grid < WINDOW[1])
        row = dict(fitter=title)
        for j, (f, ctitle) in enumerate(cols):
            g = outer[i, j].subgridspec(2, 1, height_ratios=[2.6, 1], hspace=0.06)
            ax, dx = fig.add_subplot(g[0]), fig.add_subplot(g[1])
            for role, ls, alpha in (("test", "-", 1.0), ("retest", (0, (3, 1.5)), 0.85)):
                lab = f"{role} ({(test if role == 'test' else retest)['scan']})"
                if f == "fit":
                    ax.plot(grid, S[role]["data"], color=brf.MUTED, lw=0.6, ls=ls, alpha=0.7, zorder=2)
                ax.plot(grid, S[role][f], color=colour[k] if role == "test" else brf.INK, lw=1.1,
                        ls=ls, alpha=alpha, label=lab, zorder=3)
            if f == "fit":                                  # residual of each session
                for role, ls in (("test", "-"), ("retest", (0, (3, 1.5)))):
                    r = S[role]["data"] - S[role]["fit"]
                    dx.plot(grid, r, color=colour[k] if role == "test" else brf.INK, lw=0.8, ls=ls)
                    row[f"rms_residual_{role}"] = float(np.sqrt(np.nanmean(r[inwin] ** 2)))
                d = S["retest"]["fit"] - S["test"]["fit"]
                dlab = "data − fit"
            else:
                d = S["retest"][f] - S["test"][f]
                dx.plot(grid, d, color=colour[k], lw=1.0)
                dlab = "retest − test"
            rms = float(np.sqrt(np.nanmean(d[inwin] ** 2)))
            row[f"rms_retest_minus_test_{f}"] = rms
            if f != "fit":
                dx.text(0.99, 0.92, f"rms {rms:.3f}", transform=dx.transAxes, ha="right", va="top",
                        fontsize=7, color=brf.MUTED)
            else:
                dx.text(0.99, 0.92, f"rms {row['rms_residual_test']:.3f} / {row['rms_residual_retest']:.3f}",
                        transform=dx.transAxes, ha="right", va="top", fontsize=7, color=brf.MUTED)
            dx.axhline(0, color=brf.INK, lw=0.7)
            for x in (ax, dx):
                for lo, hi in brf.GLX_BAND:
                    x.axvspan(lo, hi, color="#eef1f4", zorder=0)
                x.axvspan(WINDOW[1], 4.2, facecolor="none", edgecolor="#c9ced6", hatch="////", lw=0, zorder=0)
                x.set_xlim(4.2, 0.2)
                brf._style(x)
            ax.tick_params(labelbottom=False)
            dx.set_ylim(-0.25, 0.25)
            if j == 0:
                ax.set_ylabel("× test tCr height", fontsize=7.5, color=brf.INK)
            dx.set_ylabel(dlab, fontsize=7.5, color=brf.INK) if j in (0, 1) else None
            if i == len(rows) - 1:
                dx.set_xlabel("ppm", fontsize=8.5, color=brf.INK)
            head = f"{title}{', ' + a.note if a.note else ''}\n" if j == 0 else "\n"
            ax.set_title(head + f"{'abc'[j]}{i + 1}  {ctitle}", loc="left", fontsize=8.5, color=brf.INK)
            if j == 0:
                ax.legend(loc="upper right", fontsize=7, frameon=False, labelcolor=brf.INK)
        for c in (test, retest):
            r = ratios(brf, SET, k, c["condition"], c["folder"])
            row.update({f"{m}_{c['role']}": v for m, v in r.items()})
        scores.append(row)
    fig.text(0.01, 0.004,
             f"{region} regional spectra of one volunteer scanned twice: test {test['scan']} (LCModel FWHM "
             f"{test['lcmodel_fwhm_ppm']} ppm, S/N {test['mean_lcmodel_snr']:g}), retest {retest['scan']} "
             f"(FWHM {retest['lcmodel_fwhm_ppm']} ppm, S/N {retest['mean_lcmodel_snr']:g}). Every fitter was "
             "given the identical summed spectra.\nSessions matched on tCr AREA (SpectroSurfer's fitted Cre+PCr, "
             f"retest/test {area['retest'] / area['test']:.3f}), in units of the test data's tCr peak height in each "
             "fitter's frame; each re-referenced so its NAA peak sits at 2.008 ppm. "
             "Osprey curves cover its fit window only.\nrms over 1.8–3.6 ppm (hatched 3.6–4.2: residual-water wings, "
             "left out). Gray bands: Glu/Gln (2.05–2.50, 3.70–3.80 ppm)." + (f" {a.note}." if a.note else ""), fontsize=7.5, color=brf.MUTED, va="bottom")
    h = fig.get_figheight()                               # fixed margins in inches, so one row fits too
    fig.subplots_adjust(top=1 - 0.5 / h, bottom=0.95 / h, left=0.06, right=0.99)
    for ext in ("png", "pdf"):
        fig.savefig(SET / f"testretest_decomposition.{ext}", dpi=170)
    plt.close(fig)
    t = pd.DataFrame(scores)
    for m in SUMS:
        t[f"{m}_diff"] = t[f"{m}_retest"] - t[f"{m}_test"]
    t.to_csv(SET / "testretest_scores.csv", index=False, float_format="%.4f")
    print("wrote", SET / "testretest_decomposition.png")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(t[["fitter"] + [c for c in t.columns if c.startswith("rms_")]].to_string(index=False))
        print(t[["fitter"] + [f"{m}_{s}" for m in SUMS for s in ("test", "retest")]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
