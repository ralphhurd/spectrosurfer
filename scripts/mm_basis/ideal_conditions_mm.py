"""Six-condition accuracy/precision for three MM models (RH, 2026-10-17).

``scripts/ideal_ref/ideal_conditions.py`` (ACC / wm75; S/N = the five-session
average's, half and a third; at its own FWHM and at 0.05 ppm) run with:

* ``default`` -- LCModel's simulated MM09-MM20 + lipids;
* ``nomm``    -- every MM and lipid term omitted (``ideal_ref/background_nomm``);
* ``split4``  -- MM20 split into 2.08 / 2.25 / 1.95 / 3.0 terms;
* ``mmexp``   -- the measured inversion-nulled MM basis (``build_mm_basis.py``),
  rejected on ground-truth bias, shown to tell the story.

Spectra, broadening, noise level and noise draws are identical for the three
(calibrated once with the default control); only the fitting model changes.

**Scoring differs from ideal_conditions.py on purpose**: each draw is scored as
the pipeline reports it -- ratio to that fit's OWN tCr, times the shown
session's SVS-anchored tCr (mM). ``ideal_conditions.py`` scaled draws by the
condition's NOISELESS tCr, which hides LCModel's noise-driven tCr overestimate
(``ideal_ref/tcr_snr.py``). tCr itself is therefore exact by construction here.

    uv run --extra imaging python scripts/mm_basis/ideal_conditions_mm.py [--draws 100]

Outputs ~/Desktop/mm_conditions/: per region and model the six-condition figure
and CSV (``<model>/ideal_<region>_six_conditions.{png,csv}``), and per region a
summary figure comparing the models (``summary_<region>.png``) + ``summary.csv``.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ideal_ref"))
sys.path.insert(0, str(HERE.parent / "multicoil"))
import background_nomm  # noqa: E402
import compare_mm  # noqa: E402
import ideal_conditions as ic  # noqa: E402
import ideal_reference as ir  # noqa: E402
from ideal_mc import anchor_tcr_mm  # noqa: E402
from ideal_snr import AVG_SNR, fit  # noqa: E402
from method_boxplot import COMBOS, ROW1, ROW2  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lcmodel.tab import NoConcentrations  # noqa: E402

from mrsi_pipeline.sim.truth import truth_from_coord  # noqa: E402

OUT = Path("~/Desktop/mm_conditions").expanduser()
MODELS = {"default": "LCModel simulated MM (default)", "nomm": "no MM/lipid basis",
          "split4": "split MM20", "mmexp": "measured MM, Landheer 2020 (rejected)",
          "nogly": "default with Gly omitted"}
MODEL_COLORS = {"default": "#000000", "nomm": "#0072B2", "split4": "#D55E00",
                "mmexp": "#CC79A7", "nogly": "#009E73"}                      # Okabe-Ito
KEY_METS = ("GABA", "Glu", "Gln", "Glu+Gln", "GSH", "NAA+NAAG", "MYO", "GPC+Pch")


def control(text: str, model: str) -> str:
    if model == "nogly":
        # RH, 2026-10-18: Gly sits under the MYO singlet at 3.55 ppm; omitted, MYO
        # takes its signal -- compare MYO alone with Gly+MYO from the default fit.
        return text.replace(" $END", " NOMIT = 1\n CHOMIT(1) = 'Gly'\n $END")
    return background_nomm.no_mm(text) if model == "nomm" else compare_mm.variant(text, model)


def region(name: str, draws: int, workers: int, background: str = "own",
           models=None) -> dict:
    tmpl0 = ir.control_text(ir.SHOWN[name], name)
    dwell = float(ir.key(tmpl0, "DELTAT"))
    tcr_mm = anchor_tcr_mm(ir.SHOWN[name], name)
    amp = truth_from_coord(read_coord(ir.OUT / f"ideal_{name}_avg.COORD")).amplitudes
    truth = {m: amp.get(m, 0.0) / (amp["Cre"] + amp["PCr"]) * tcr_mm for m in ROW1 + ROW2}
    for c, (a, b) in COMBOS.items():
        truth[c] = truth[a] + truth[b]
    if background == "own":
        base = np.load(ir.OUT / f"ideal_{name}_clean_avglw.npy")
    else:
        # A peak-matched 25 Hz Gaussian in place of the measured background
        # (dkntmn_mm.gaussian_fids), on the same metabolites.
        import dkntmn_mm
        base = (np.load(ir.OUT / f"ideal_{name}_metabolites_only_avglw.npy")
                + dkntmn_mm.gaussian_fids(name)[background])
    work = OUT / "work" / (name if background == "own" else f"{name}_{background}")
    work.mkdir(parents=True, exist_ok=True)
    wide, wide_fwhm, _ = ic.broaden_to(base, ic.TARGET_FWHM, tmpl0, dwell, work)
    _, own_tab = fit(base, work / "own_noiseless", tmpl0)
    widths = {"own": (base, own_tab.fwhm_ppm), "0.05": (wide, wide_fwhm)}
    sigma = 1e-3 * np.abs(base[:64]).mean()
    conditions = []
    for wkey, (clean, fwhm) in widths.items():
        for frac in ic.FRACTIONS:
            sub = work / f"{wkey}_{frac:.2f}"
            sub.mkdir(exist_ok=True)
            sigma, _ = ic.calibrate_sigma(clean, AVG_SNR[name] * frac, tmpl0, sub, sigma)
            conditions.append((wkey, frac, clean, fwhm, sigma))
    out = {}
    for model in (models or MODELS):
        tmpl = control(tmpl0, model)
        cond = {}
        for wkey, frac, clean, fwhm, sigma in conditions:
            sub = work / model / f"{wkey}_{frac:.2f}"
            sub.mkdir(parents=True, exist_ok=True)
            nl, _ = fit(clean, sub / "noiseless", tmpl)

            def one(k):
                try:
                    return fit(clean + sigma * ic.noise(len(clean), k), sub / f"r{k:03d}", tmpl)
                except NoConcentrations:
                    # An LCModel FATAL (e.g. TWOREG 4) on one draw: drop it, as
                    # the calibration does, and count it.
                    return None

            with ThreadPoolExecutor(max_workers=workers) as pool:
                res = [x for x in pool.map(one, range(draws)) if x is not None]
            if len(res) < draws:
                print(f"  {name} {model} {wkey} x{frac:.2f}: {draws - len(res)} failed fits "
                      f"dropped", flush=True)
            # Pipeline-like: ratio to each fit's own tCr x the anchor tCr.
            est = {m: np.array([c.get(m, 0.0) / c["Cre+PCr"] for c, _ in res]) * tcr_mm
                   for m in truth}
            cond[(wkey, frac)] = dict(
                fwhm=fwhm, snr=float(np.mean([t.snr for _, t in res])),
                err={m: est[m] - truth[m] for m in truth},
                noiseless={m: nl.get(m, 0.0) / nl["Cre+PCr"] * tcr_mm - truth[m] for m in truth})
            print(f"  {name} {model:8s} {wkey:4s} S/N x{frac:.2f}: realized "
                  f"{cond[(wkey, frac)]['snr']:.0f}", flush=True)
        out[model] = dict(truth=truth, tcr_mm=tcr_mm, cond=cond)
    return out


def summary_figure(name: str, res: dict) -> Path:
    keys = list(next(iter(res.values()))["cond"])
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharex=True)
    x = np.arange(len(keys))
    for ax, m in zip(axes.ravel(), KEY_METS):
        for j, (model, r) in enumerate(res.items()):
            err = [r["cond"][k]["err"][m] for k in keys]
            mean = [e.mean() for e in err]
            sd = [e.std(ddof=1) for e in err]
            off = (j - (len(res) - 1) / 2) * 0.1
            ax.errorbar(x + off, mean, yerr=sd, marker="o", ms=4, lw=1.3, capsize=2,
                        color=MODEL_COLORS[model], label=MODELS[model])
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title(f"{m} (truth {res['default']['truth'][m]:.2f} mM)", fontsize=9.5)
        ax.grid(axis="y", color="#e9ecef", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    c0 = res["default"]["cond"]
    labels = [f"{c0[k]['fwhm']:.3f} ppm\nS/N {c0[k]['snr']:.0f}" for k in keys]
    for ax in axes[1]:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("estimate − truth (mM)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Ideal {ir.REGION_NAME[name]} — bias (mean) and precision (± SD) by MM model "
                 f"at the six conditions; ratio to each fit's own tCr × anchor tCr "
                 f"{res['default']['tcr_mm']:.2f} mM", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = OUT / f"summary_{name}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--ylim", type=float, nargs=2, default=(-3.0, 4.0))
    ap.add_argument("--background", default="own", choices=("own", "G2.10", "G3.85", "G2.50", "G1.50", "G2.10w50",
                             "G2.10w75"),
                    help="the measured non-metabolite background, or a peak-matched "
                         "25 Hz Gaussian at 2.10 / 3.85 ppm in its place")
    ap.add_argument("--models", nargs="+", choices=tuple(MODELS))
    ap.add_argument("--out", type=Path, help="output folder (default ~/Desktop/mm_conditions)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = a.out.expanduser()
    if a.background != "own":
        OUT = OUT / a.background
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    out0, names0 = ir.OUT, dict(ir.REGION_NAME)
    bg_label = ("" if a.background == "own" else
                f" (background: {a.background.split('w')[1] if 'w' in a.background else 25} Hz "
                f"Gaussian at {a.background[1:].split('w')[0]} ppm)")
    for name in ("acc", "wm75"):
        res = region(name, a.draws, a.workers, a.background, a.models)
        for model, r in res.items():
            ir.OUT = OUT / model                       # figure() writes under ir.OUT
            ir.OUT.mkdir(exist_ok=True)
            ir.REGION_NAME[name] = f"{names0[name]}{bg_label}, {MODELS[model]}"
            print(ic.figure(name, r, tuple(a.ylim)))
            ir.OUT, ir.REGION_NAME[name] = out0, names0[name]
            for k, c in r["cond"].items():
                for m in ROW1 + ROW2:
                    e = c["err"][m]
                    rows.append(dict(region=name, model=model, fwhm_ppm=round(c["fwhm"], 4),
                                     snr=round(c["snr"], 1), metabolite=m,
                                     truth_mM=round(r["truth"][m], 3),
                                     bias_mM=round(float(e.mean()), 3),
                                     sd_mM=round(float(e.std(ddof=1)), 3),
                                     noiseless_bias_mM=round(float(c["noiseless"][m]), 3)))
        ir.REGION_NAME[name] = f"{names0[name]}{bg_label}"
        print(summary_figure(name, res))
        ir.REGION_NAME[name] = names0[name]
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("mean |bias| (mM) over the six conditions, key metabolites:")
    for name in ("acc", "wm75"):
        for model in (a.models or MODELS):
            sel = [x for x in rows if x["region"] == name and x["model"] == model]
            vals = {m: np.mean([abs(x["bias_mM"]) for x in sel if x["metabolite"] == m])
                    for m in KEY_METS}
            print(f"  {name:5s} {model:8s} " + "  ".join(f"{m} {v:.2f}" for m, v in vals.items()))


if __name__ == "__main__":
    main()
