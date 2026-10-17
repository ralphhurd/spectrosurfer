"""LCModel's tCr overestimate as a function of S/N (RH, 2026-10-17).

The synthetic study found ratios to tCr biased low at in vivo S/N (wm75
NAA+NAAG -7 %), and the regional Monte Carlo's own spectrum confirmed why: under
noise LCModel overestimates tCr, so every ratio to tCr reads low on top of each
metabolite's own bias. The Monte Carlo had scored against the NOISELESS fit's
tCr and so never saw it.

This measures it. Each noiseless regional spectrum is fitted with its own control
at a ladder of noise levels (white complex noise, ``DRAWS`` seeds per level);
every concentration is compared with the noiseless fit's, so the result is the
noise-driven part only (the noiseless fit bias is separate and printed).

Spectra: the Monte Carlo's ACC and wm75 (``ideal_{acc,wm75}_clean_avglw.npy``,
fitted curves of the five-session averages) and the synthetic study's
near-noiseless full-path wm75 (knock-out ladder ``R0_full``).

    uv run --extra imaging python scripts/ideal_ref/tcr_snr.py

Outputs go to ~/Desktop/tcr_snr/: draws.csv, summary.csv, tcr_vs_snr.png.
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ideal_reference as ir  # noqa: E402
from mrs_core.lcmodel.raw import read_raw, write_raw  # noqa: E402

OUT = Path("~/Desktop/tcr_snr").expanduser()
IDEAL = Path("~/Desktop/ideal_ref").expanduser()
LADDER = Path("~/Desktop/synthetic_ladder_out/R0_full_regions").expanduser()
TARGETS = (12, 16, 20, 25, 30, 40, 50, 60, 80, 100, 150, 250)
DRAWS = 16
METS = ("Cre+PCr", "NAA+NAAG", "Glu", "GPC+Pch", "MYO")
#: Okabe-Ito, colorblind-safe, one per spectrum (fixed order).
COLORS = {"MC ACC": "#0072B2", "MC wm75": "#D55E00", "synthetic wm75": "#009E73"}


def spectra():
    def ctl(region):
        return (IDEAL / "conditions" / region / "own_1.00" / "r000.CONTROL").read_text()
    out = {"MC ACC": (np.load(IDEAL / "ideal_acc_clean_avglw.npy"), ctl("acc")),
           "MC wm75": (np.load(IDEAL / "ideal_wm75_clean_avglw.npy"), ctl("wm75"))}
    out["synthetic wm75"] = (read_raw(LADDER / "R0_full_wm75.RAW")[0],
                             (LADDER / "R0_full_wm75.CONTROL").read_text())
    return out


def fit(fid, stem: Path, tmpl: str):
    write_raw(f"{stem}.RAW", fid, stem.name)
    tab = ir.run(ir.edit(tmpl, stem, stem.name, truth=False), stem, pdf=False)
    return tab, {c.metabolite: c.concentration for c in tab.concentrations}


def noise(n: int, seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    return (g.standard_normal(n) + 1j * g.standard_normal(n)) / np.sqrt(2)


def run() -> list[dict]:
    rows = []
    for name, (clean, tmpl) in spectra().items():
        work = OUT / name.replace(" ", "_")
        work.mkdir(parents=True, exist_ok=True)
        t0, c0 = fit(clean, work / "noiseless", tmpl)
        # One calibration: LCModel S/N is close to inverse in the noise SD.
        sigma = 0.01 * np.abs(clean).max()
        for i in range(4):
            s = np.mean([fit(clean + sigma * noise(len(clean), 900 + j), work / f"cal{i}{j}",
                             tmpl)[0].snr for j in range(3)])
            sigma *= s / 40.0
        print(f"{name}: noiseless S/N {t0.snr:g}, FWHM {t0.fwhm_ppm:.3f}; "
              f"sigma for S/N 40 = {sigma:.4g}", flush=True)
        jobs = [(t, k) for t in TARGETS for k in range(DRAWS)]

        def one(job):
            t, k = job
            tab, c = fit(clean + sigma * 40.0 / t * noise(len(clean), 1000 * t + k),
                         work / f"s{t:03d}_{k:02d}", tmpl)
            return dict(spectrum=name, target_snr=t, seed=k, snr=tab.snr, fwhm=tab.fwhm_ppm,
                        **{f"rel_{m}": c.get(m, np.nan) / c0[m] - 1 for m in METS},
                        **{f"ratio_rel_{m}": (c.get(m, np.nan) / c["Cre+PCr"])
                           / (c0[m] / c0["Cre+PCr"]) - 1 for m in METS if m != "Cre+PCr"})

        with ThreadPoolExecutor(max_workers=16) as pool:
            rows += list(pool.map(one, jobs))
    return rows


def summarise(rows):
    summ = []
    for name in COLORS:
        for t in TARGETS:
            sel = [r for r in rows if r["spectrum"] == name and r["target_snr"] == t]
            if not sel:
                continue
            d = dict(spectrum=name, target_snr=t, snr=float(np.mean([r["snr"] for r in sel])))
            for k in [k for k in sel[0] if k.startswith(("rel_", "ratio_rel_"))]:
                v = np.array([r[k] for r in sel], float)
                d[k] = float(np.nanmean(v))
                d[k + "_se"] = float(np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum()))
            summ.append(d)
    return summ


def model_fits(summ):
    """tCr bias = a / S/N and = b / S/N^2, least squares, per spectrum."""
    out = {}
    for name in COLORS:
        s = [x for x in summ if x["spectrum"] == name]
        x = np.array([v["snr"] for v in s])
        y = np.array([v["rel_Cre+PCr"] for v in s])
        a = float((y / x).sum() / (1 / x ** 2).sum())
        b = float((y / x ** 2).sum() / (1 / x ** 4).sum())
        rms = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))  # noqa: E731
        out[name] = dict(a=a, rms_a=rms(a / x), b=b, rms_b=rms(b / x ** 2))
    return out


def figure(summ, fits):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharex=True)
    panels = (("rel_Cre+PCr", "tCr concentration"), ("ratio_rel_NAA+NAAG", "NAA+NAAG / tCr"),
              ("ratio_rel_Glu", "Glu / tCr"))
    grid = np.linspace(10, 260, 200)
    for ax, (key, title) in zip(axes, panels):
        for name, col in COLORS.items():
            s = [x for x in summ if x["spectrum"] == name]
            ax.errorbar([v["snr"] for v in s], [100 * v[key] for v in s],
                        yerr=[100 * v[key + "_se"] for v in s], fmt="o", ms=4, color=col,
                        label=name, capsize=2, lw=1)
            if key == "rel_Cre+PCr":
                ax.plot(grid, 100 * fits[name]["a"] / grid, color=col, lw=1, alpha=0.7)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([12, 20, 30, 50, 80, 150, 250])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("regional LCModel S/N")
        ax.set_title(title)
    axes[0].set_ylabel("change from the noiseless fit (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Noise-driven bias: tCr and ratios to tCr vs S/N (16 draws per level, "
                 "mean ± SE; line: a / S/N)", fontsize=10)
    fig.tight_layout()
    path = OUT / "tcr_vs_snr.png"
    fig.savefig(path, dpi=130)
    return path


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = run()
    _write(OUT / "draws.csv", rows)
    summ = summarise(rows)
    _write(OUT / "summary.csv", summ)
    fits = model_fits(summ)
    for name, f in fits.items():
        print(f"{name}: tCr bias = {100 * f['a']:.0f}% / S/N (rms {100 * f['rms_a']:.2f} %) "
              f"| = {100 * f['b']:.0f}% / S/N^2 (rms {100 * f['rms_b']:.2f} %)")
    print(f"{'spectrum':15s} {'S/N':>5s} {'tCr':>7s} {'NAA/tCr':>8s} {'Glu/tCr':>8s} "
          f"{'GPC/tCr':>8s} {'MYO/tCr':>8s}   (% vs noiseless)")
    for s in summ:
        print(f"{s['spectrum']:15s} {s['snr']:5.0f} {100 * s['rel_Cre+PCr']:+7.1f} "
              f"{100 * s['ratio_rel_NAA+NAAG']:+8.1f} {100 * s['ratio_rel_Glu']:+8.1f} "
              f"{100 * s['ratio_rel_GPC+Pch']:+8.1f} {100 * s['ratio_rel_MYO']:+8.1f}")
    print(f"wrote {figure(summ, fits)}")


if __name__ == "__main__":
    main()
