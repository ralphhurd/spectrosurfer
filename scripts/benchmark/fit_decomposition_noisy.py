"""Fit vs separation, drawn the way readers know from LCModel's .PS: WITH the noise (RH, 2026-11-29).

The companion of ``fit_decomposition_figure.py``, which shows noiseless means and
fitted − true. Here every row is ONE noise draw of one fitter (our basis):

* a: the data (truth + noise, gray) with the complete fit over it, and the residual
  (data − fit, noise included) offset above, as LCModel prints it;
* b: the fitted background (spline + the fitter's MM/lipid) over the TRUE background
  (dashed) -- the part no real data set can show;
* c: the "metabolite data" (data − fitted background, gray) with the fitted
  metabolites over it and the true metabolites dashed.

Same truth mapping into each fitter's frame as the noiseless figure (scale, ppm shift,
phase; ``background_residual_figure.align``), units of the noiseless tCr peak height.

    uv run python scripts/benchmark/fit_decomposition_noisy.py [--set DIR] [--fwhm 0.045] [--draw 0]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_SET = Path("~/Desktop/ideal_ref/background_six_ways_G3.85w25+G2.10w50").expanduser()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", type=Path, default=Path(os.environ.get("SIX_WAYS_SET", DEFAULT_SET)))
    ap.add_argument("--fwhm", default="0.045")
    ap.add_argument("--draw", type=int, default=0, help="which noise draw (0-based) to show")
    ap.add_argument("--rows", nargs="+", metavar="KEY", help="fitter keys (background_residual_figure.FITTERS)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--errors", type=int, default=0, metavar="N",
                    help="also draw fitted - true below the background and metabolite panels: this draw "
                         "(fitter colour) and the mean of the first N draws (black); 0 = off")
    ap.add_argument("--align", choices=("noiseless", "draws"), default="noiseless",
                    help="map the truth into each fitter's frame on its noiseless fit, or on the mean of its "
                         "first --align-draws draws (paper_tables.draw_aligned; immune to the noiseless fit "
                         "settling at another phase than the noisy draws)")
    ap.add_argument("--align-draws", type=int, default=30)
    a = ap.parse_args()
    os.environ["SIX_WAYS_SET"] = str(a.set.expanduser())
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import json

    import matplotlib
    matplotlib.use("Agg")
    import background_residual_figure as brf

    man = json.loads((brf.SET / "benchmark_manifest.json").read_text())
    conds = [c for c in man["conditions"] if c["condition"].endswith(f"_fwhm{a.fwhm}")]
    for c in conds:
        figure(brf, c["condition"], c["background"], a, single=len(conds) == 1)
    return 0


def figure(brf, cond, label, a, single) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    rows = [("lcm", "SpectroSurfer (LCModel), our basis + our control"),
            ("msl_ourbasis", "MRSpecLAB, our basis + its control"),
            ("osp_ourbasis", "Osprey-MRSI, our basis, its window 1.8–4.0 ppm")]
    if a.rows:
        long = {k: lab for k, _b, lab, _c, _s in brf.FITTERS}
        rows = [(k, long[k]) for k in a.rows]
    rows = [(k, t) for k, t in rows if brf.available(k)]
    colour = {k: c for k, _b, _l, c, _s in brf.FITTERS}
    bg, fw = cond.split("_fwhm")
    metab, back = brf.truth_parts(bg, fw)

    fig = plt.figure(figsize=(13, 3.0 * len(rows) + 0.9))
    gs = fig.add_gridspec(len(rows), 3, hspace=0.42, wspace=0.18)
    for i, (k, title) in enumerate(rows):
        nd_load = max(a.draw + 1, a.errors, a.align_draws if a.align == "draws" else 0)
        nl, dr = brf.curves(k, cond, nd_load)
        p = nl["ppm"]
        o = np.argsort(p)
        p = p[o]
        ref = (nl["data"][0][o] if a.align == "noiseless"
               else dr["data"][: a.align_draws].mean(axis=0)[o])
        to_f, _m, _ph = brf.align(p, ref, brf._spec(metab + back))
        norm = ref[(p > 2.95) & (p < 3.10)].max()
        g = lambda key: dr[key][a.draw][o] / norm            # noqa: E731
        data, fit, fbg, fmet = g("data"), g("fit"), g("nonmet"), g("met")
        tbg, tmet = to_f(brf._spec(back)) / norm, to_f(brf._spec(metab)) / norm
        resid = data - fit
        if a.errors:
            nd = min(a.errors, len(dr["nonmet"]))
            ebg = (fbg - tbg, np.nanmean([dr["nonmet"][j][o] / norm - tbg for j in range(nd)], axis=0))
            emet = (fmet - tmet, np.nanmean([dr["met"][j][o] / norm - tmet for j in range(nd)], axis=0))
        win = (p > 0.2) & (p < 4.2)
        top = np.nanmax(data[win])
        c = colour[k]

        ax = fig.add_subplot(gs[i, 0])
        ax.plot(p, data, color="#9aa3ad", lw=0.7, label="data (truth + noise)")
        ax.plot(p, fit, color=c, lw=1.1, label="fit")
        off = top * 1.12 - np.nanmin(resid[win])
        ax.plot(p, resid + off, color=brf.INK, lw=0.6)
        ax.axhline(off, color=brf.MUTED, lw=0.4)
        ax.text(4.15, off + 0.02, "residual (data − fit)", fontsize=7, color=brf.MUTED, va="bottom")
        ax.set_title(f"{title}\na{i + 1}  data, fit and residual", loc="left", fontsize=8.5, color=brf.INK)

        bx = fig.add_subplot(gs[i, 1])
        bx.plot(p, tbg, color=brf.INK, lw=1.0, ls=(0, (3, 2)), label="true background")
        bx.plot(p, fbg, color=c, lw=1.2, label="fitted background")
        bx.set_title((f"{label}\n" if i == 0 else "\n") + f"b{i + 1}  background (spline + MM/lipid)",
                     loc="left", fontsize=8.5, color=brf.INK)

        cx = fig.add_subplot(gs[i, 2])
        cx.plot(p, data - fbg, color="#9aa3ad", lw=0.7, label="data − fitted background")
        cx.plot(p, tmet, color=brf.INK, lw=1.0, ls=(0, (3, 2)), label="true metabolites")
        cx.plot(p, fmet, color=c, lw=1.1, label="fitted metabolites")
        cx.set_title(f"\nc{i + 1}  metabolites", loc="left", fontsize=8.5, color=brf.INK)

        for x in (ax, bx, cx):
            for lo, hi in brf.GLX_BAND:
                x.axvspan(lo, hi, color="#eef1f4", zorder=0)
            x.set_xlim(4.2, 0.2)
            brf._style(x)
            if i == len(rows) - 1:
                x.set_xlabel("ppm", fontsize=8.5, color=brf.INK)
        ax.set_ylim(np.nanmin(data[win]) - 0.1 * top, off + np.nanmax(resid[win]) + 0.15 * top)
        lo_b = np.nanmin(np.r_[tbg[win], fbg[win]])
        hi_b = np.nanmax(np.r_[tbg[win], fbg[win]])
        bx.set_ylim(lo_b - 0.15 * (hi_b - lo_b) - 0.02, hi_b + 0.25 * (hi_b - lo_b) + 0.02)
        cx.set_ylim(np.nanmin((data - fbg)[win]) - 0.05, top * 1.1)
        if a.errors:
            for x, err, base in ((bx, ebg, lo_b), (cx, emet, np.nanmin((data - fbg)[win]))):
                span = np.nanmax(np.abs(np.r_[err[0][win], err[1][win]]))
                off = base - 0.06 - span
                x.axhline(off, color=brf.MUTED, lw=0.4)
                x.plot(p, err[0] + off, color=c, lw=0.9)
                x.plot(p, err[1] + off, color=brf.INK, lw=0.9)
                x.text(4.15, off + span + 0.005, "fitted − true", fontsize=7, color=brf.MUTED, va="bottom")
                x.set_ylim(off - span - 0.03, x.get_ylim()[1])
        if i == 0:
            ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.82), fontsize=7, frameon=False, labelcolor=brf.INK)
            for x in (bx, cx):
                x.legend(loc="upper right", fontsize=7, frameon=False, labelcolor=brf.INK)
        if True:
            ax.set_ylabel("× noiseless tCr height" if a.align == "noiseless" else "× tCr height (mean of draws)",
                          fontsize=7.5, color=brf.INK)
    fig.text(0.01, 0.004, f"{label}, FWHM {a.fwhm} ppm, S/N 35, ACC metabolites; noise draw {a.draw} "
             "(same draw for every fitter). Truth mapped into each fitter's frame (scale, ppm shift, "
             "phase)" + (f" on its {a.align_draws}-draw mean" if a.align == "draws" else "")
             + ".\nOsprey curves are drawn over its fit window only. Gray bands: Glu/Gln (2.05–2.50, "
             "3.70–3.80 ppm)." + (f" Below b and c: fitted − true, this draw (color) and the mean of {a.errors} "
             "draws (black)." if a.errors else " Companion of the noiseless-mean figure (fit_decomposition_figure.py)."),
             fontsize=7.5, color=brf.MUTED, va="bottom")
    fig.subplots_adjust(top=0.95, bottom=0.08, left=0.06, right=0.99)
    out = brf.SET / "mrspeclab"
    name = (f"fit_decomposition_noisy{a.suffix}_fwhm{a.fwhm}_draw{a.draw}" if single else
            f"fit_decomposition_noisy{a.suffix}_{cond.split('_fwhm')[0]}_fwhm{a.fwhm}_draw{a.draw}")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=170)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


if __name__ == "__main__":
    raise SystemExit(main())
