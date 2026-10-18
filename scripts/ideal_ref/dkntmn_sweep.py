"""Does a stiffer spline remove the baseline-driven Glu/Gln bias? (RH, 2026-10-17)

``background_split.py``: the region-specific sign of the Glu/Gln bias comes from
the spline baseline (wm75's pushes them down, ACC's up), and MM20 adds an upward
push in both; ``background_nomm.py``: dropping the MM basis makes it worse. Here
the baseline's flexibility is varied -- DKNTMN, LCModel's minimum knot spacing
(the pipeline's default 0.02 ppm) -- with the MM basis kept, on the same spectra.

    uv run --extra imaging python scripts/ideal_ref/dkntmn_sweep.py

Outputs ~/Desktop/dkntmn_sweep/: dkntmn_sweep.csv, dkntmn_sweep.png.
"""
from __future__ import annotations

import csv
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import background_split as split  # noqa: E402
import background_swap as bs  # noqa: E402

OUT = Path("~/Desktop/dkntmn_sweep").expanduser()
DKNTMN = (0.02, 0.05, 0.1, 0.15, 0.25, 0.5)
SHOW = ("Glu", "Gln", "NAA+NAAG", "MYO", "GABA", "GSH")
#: Okabe-Ito, fixed order by case.
COLORS = {"full": "#000000", "baseline only": "#0072B2", "MM20 only": "#D55E00",
          "other full background": "#009E73", "no background": "#999999"}


def with_dkntmn(text: str, value: float) -> str:
    return re.sub(r"^\s*DKNTMN\s*=.*$", f" DKNTMN={value:9.2f}", text, flags=re.M | re.I)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bs.OUT = OUT
    metab = {r: np.load(bs.IDEAL / f"ideal_{r}_metabolites_only_avglw.npy") for r in bs.SNR}
    pp = {r: split.parts(r)[0] for r in bs.SNR}
    tcr = {r: bs.fit(metab[r], OUT / f"{r}_metab_tcr", bs.control(r))[1]["Cre+PCr"].concentration
           for r in bs.SNR}
    other = {"acc": "wm75", "wm75": "acc"}
    cases = {}
    for r in bs.SNR:
        k = tcr[r] / tcr[other[r]]
        cases[(r, "full")] = metab[r] + sum(pp[r].values())
        cases[(r, "baseline only")] = metab[r] + pp[r]["baseline"]
        cases[(r, "MM20 only")] = metab[r] + pp[r]["MM20"]
        cases[(r, "other full background")] = metab[r] + k * sum(pp[other[r]].values())
        cases[(r, "no background")] = metab[r]
    rows = []
    for (r, label), fid in cases.items():
        tr = bs.truth(r)
        # Noise fixed per case at the default DKNTMN, so every knot spacing sees
        # the same draws.
        base = bs.control(r)
        work0 = OUT / f"{r}_{label.replace(' ', '_')}"
        work0.mkdir(exist_ok=True)
        sigma = 0.01 * np.abs(fid).max()
        for i in range(4):
            s = np.mean([bs.fit(fid + sigma * bs.noise(len(fid), 900 + j), work0 / f"cal{i}{j}",
                                base)[0].snr for j in range(3)])
            sigma *= s / bs.SNR[r]
        for d in DKNTMN:
            tmpl = with_dkntmn(base, d)
            work = work0 / f"d{d:.2f}"
            work.mkdir(exist_ok=True)
            _, c0 = bs.fit(fid, work / "noiseless", tmpl)

            def one(k):
                return bs.fit(fid + sigma * bs.noise(len(fid), 100 + k), work / f"s{k:02d}", tmpl)

            with ThreadPoolExecutor(max_workers=16) as pool:
                res = list(pool.map(one, range(bs.DRAWS)))
            snr = float(np.mean([t.snr for t, _ in res]))
            for m in bs.METS:
                est = np.array([c[m].ratio if m in c else 0.0 for _, c in res])
                rows.append(dict(region=r, case=label, dkntmn=d, metabolite=m, truth=tr[m],
                                 noiseless_bias=(c0[m].ratio if m in c0 else 0.0) - tr[m],
                                 bias=float(est.mean() - tr[m]),
                                 sd=float(est.std(ddof=1)),
                                 se=float(est.std(ddof=1) / np.sqrt(len(est))), snr=snr))
            sel = {x["metabolite"]: x for x in rows[-len(bs.METS):]}
            print(f"{r:5s} {label:22s} DKNTMN {d:4.2f} S/N {snr:3.0f}  " + "  ".join(
                f"{m} {sel[m]['bias']:+.3f}±{sel[m]['se']:.3f}" for m in SHOW), flush=True)
    with open(OUT / "dkntmn_sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    figure(rows)


def figure(rows):
    fig, axes = plt.subplots(2, len(SHOW), figsize=(19, 6.5), sharex=True)
    for i, r in enumerate(("acc", "wm75")):
        for j, m in enumerate(SHOW):
            ax = axes[i, j]
            for label, col in COLORS.items():
                s = sorted((x for x in rows if x["region"] == r and x["case"] == label
                            and x["metabolite"] == m), key=lambda x: x["dkntmn"])
                if not s:
                    continue
                ax.errorbar([x["dkntmn"] for x in s], [x["bias"] for x in s],
                            yerr=[x["se"] for x in s], marker="o", ms=4, lw=1.2, capsize=2,
                            color=col, label=label)
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_xscale("log")
            ax.set_xticks(DKNTMN)
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{'ACC' if r == 'acc' else 'wm75'} (S/N {bs.SNR[r]}): {m}", fontsize=9)
            if j == 0:
                ax.set_ylabel("bias, ratio to tCr")
            if i == 1:
                ax.set_xlabel("DKNTMN (ppm)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Spline stiffness vs bias (MM basis in; 16 draws, mean ± SE)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "dkntmn_sweep.png", dpi=120)


if __name__ == "__main__":
    main()
