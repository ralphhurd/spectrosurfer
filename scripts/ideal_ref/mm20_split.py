"""Split LCModel's MM20 into independently scaled components (RH, 2026-10-17).

``background_split.py`` / ``dkntmn_sweep.py``: MM20 alone pushes NAA, Glu and Gln
up in both regions, even with the MM20 term in the fit, and a stiffer spline
helps MM20 but hurts the real baseline. LCModel's built-in MM20 (its compiled
CHSIMU, slot 8) is one term with fixed proportions:

    MM20 @2.08 (AMP 1.33)  @2.25 (.33)  @1.95 (.33)  @3.0 (.4)

so the fit can only scale the whole multi-peak shape. Here MM20's slot is
replaced by its main peak and the others become terms of their own (appended
after the defaults: slot 12 is -CrCH2, so NSIMUL >= 15 keeps every default):

* ``default``  -- LCModel's MM20;
* ``split3``   -- MM20a (2.08 with the 3.0 peak tied), MM20b (2.25), MM20c (1.95);
* ``split4``   -- as split3, with the 3.0 peak its own term (MM30).

Same spectra and noise as the DKNTMN sweep (DKNTMN 0.02). The truth backgrounds
contain LCModel's own MM20 shape, so this tests whether freedom between its
components helps or hurts under noise -- not whether that shape is right.

    uv run --extra imaging python scripts/ideal_ref/mm20_split.py
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import background_split as split  # noqa: E402
import background_swap as bs  # noqa: E402

OUT = Path("~/Desktop/mm20_split").expanduser()
SHOW = ("Glu", "Gln", "NAA+NAAG", "MYO", "GABA", "GSH")
A = "MM20a @ 2.08 +- .005 FWHM=.05 < .06 +- .01 AMP=1.33"
VARIANTS = {
    "default": [],
    "split3": [(8, A + " @ 3. FWHM=.07 AMP=.4"),
               (14, "MM20b @ 2.25 +- .01 FWHM=.07 < .08 +- .01 AMP=.33"),
               (15, "MM20c @ 1.95 +- .01 FWHM=.05 < .06 +- .01 AMP=.33")],
    "split4": [(8, A),
               (14, "MM20b @ 2.25 +- .01 FWHM=.07 < .08 +- .01 AMP=.33"),
               (15, "MM20c @ 1.95 +- .01 FWHM=.05 < .06 +- .01 AMP=.33"),
               (16, "MM30 @ 3.00 +- .01 FWHM=.07 < .08 +- .01 AMP=.4")],
}


def control(region: str, variant: str) -> str:
    text = bs.control(region)
    sims = VARIANTS[variant]
    if not sims:
        return text
    lines = [f" NSIMUL = {max(k for k, _ in sims)}"] + [f" CHSIMU({k}) = '{s}'" for k, s in sims]
    # The default 'MM20+Lip20' sum names a term that no longer exists.
    text = text.replace("'MM20+Lip20'", "'MM20a+Lip20'")
    return text.replace(" $END", "\n".join(lines) + "\n $END")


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
        cases[(r, "MM20 only")] = metab[r] + pp[r]["MM20"]
        cases[(r, "other full background")] = metab[r] + k * sum(pp[other[r]].values())
        cases[(r, "no background")] = metab[r]
    rows = []
    for (r, label), fid in cases.items():
        tr = bs.truth(r)
        work0 = OUT / f"{r}_{label.replace(' ', '_')}"
        work0.mkdir(exist_ok=True)
        sigma = 0.01 * np.abs(fid).max()
        for i in range(4):
            s = np.mean([bs.fit(fid + sigma * bs.noise(len(fid), 900 + j), work0 / f"cal{i}{j}",
                                bs.control(r))[0].snr for j in range(3)])
            sigma *= s / bs.SNR[r]
        for v in VARIANTS:
            tmpl = control(r, v)
            work = work0 / v
            work.mkdir(exist_ok=True)
            _, c0 = bs.fit(fid, work / "noiseless", tmpl)

            def one(k):
                return bs.fit(fid + sigma * bs.noise(len(fid), 100 + k), work / f"s{k:02d}", tmpl)

            with ThreadPoolExecutor(max_workers=16) as pool:
                res = list(pool.map(one, range(bs.DRAWS)))
            snr = float(np.mean([t.snr for t, _ in res]))
            for m in bs.METS:
                est = np.array([c[m].ratio if m in c else 0.0 for _, c in res])
                crlb = np.array([c[m].pct_sd if m in c else np.nan for _, c in res], float)
                rows.append(dict(region=r, case=label, variant=v, metabolite=m, truth=tr[m],
                                 noiseless_bias=(c0[m].ratio if m in c0 else 0.0) - tr[m],
                                 bias=float(est.mean() - tr[m]), sd=float(est.std(ddof=1)),
                                 se=float(est.std(ddof=1) / np.sqrt(len(est))),
                                 mean_crlb_pct=float(np.nanmean(np.where(crlb < 999, crlb, np.nan))),
                                 snr=snr))
            sel = {x["metabolite"]: x for x in rows[-len(bs.METS):]}
            print(f"{r:5s} {label:22s} {v:8s} S/N {snr:3.0f}  " + "  ".join(
                f"{m} {sel[m]['bias']:+.3f}" for m in SHOW) + "   SD Glu "
                f"{sel['Glu']['sd']:.3f}", flush=True)
    with open(OUT / "mm20_split.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
