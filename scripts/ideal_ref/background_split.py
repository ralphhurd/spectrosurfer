"""Which part of the non-metabolite background drives the Glu/Gln bias? (RH, 2026-10-17)

``background_swap.py`` showed the Glu/Gln/Glx biases follow the background (ACC's
pushes them up, wm75's down; none -> ~0). The background is LCModel's composite:
the spline baseline plus the MM09/MM12/MM14/MM17/MM20 and Lip13a curves. RH:
"MM20 may be the culprit as it is not a single peak -- adds more work for the
spline."

Each part is rebuilt as an FID exactly as ``ideal_reference`` built the whole
(``extended`` edge continuation, ``_analytic_fid``, / sessions); the gain and
frequency shift that took the whole onto the saved ``*_avglw.npy`` are recovered
by matching the rebuilt total to the saved background (residual printed), and
applied to every part. Then each region's metabolites get: the full background,
baseline only, MM+lipid only, MM20 only, everything but MM20, and the two cross
swaps (own MM + other baseline, other MM + own baseline).

    uv run --extra imaging python scripts/ideal_ref/background_split.py
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import background_swap as bs  # noqa: E402
import ideal_reference as ir  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402

from mrsi_pipeline.sim.phantom import _analytic_fid  # noqa: E402

OUT = Path("~/Desktop/background_split").expanduser()
SHOW = ("Glu", "Gln", "Glu+Gln", "NAA+NAAG", "MYO", "GABA")


def parts(region: str):
    """{part: FID} on the saved avglw spectrum's scale and frequency, and the
    relative residual of the rebuilt total against the saved background."""
    coord = read_coord(bs.IDEAL / f"ideal_{region}_avg.COORD")
    ppm = coord.ppm
    pieces = {"baseline": coord.background}
    for n in coord.non_metabolites:
        pieces[n] = coord.contribution(n)
    saved = (np.load(bs.IDEAL / f"ideal_{region}_clean_avglw.npy")
             - np.load(bs.IDEAL / f"ideal_{region}_metabolites_only_avglw.npy"))
    n, dwell, hzppm = len(saved), float(ir.key(bs.control(region), "DELTAT")), \
        float(ir.key(bs.control(region), "HZPPPM"))

    def fid(curve):
        P, S = ir.extended(ppm, curve, curve)
        return _analytic_fid(S, P, points=n, dwell=dwell, hzppm=hzppm) / len(ir.SESSIONS)

    raw = {k: fid(v) for k, v in pieces.items()}
    total = sum(raw.values())
    best = None
    for df in np.arange(-8.0, 8.0001, 0.02):
        x = ir.apply(total, df, 0.0, 0.0, dwell, hzppm)
        a = np.vdot(x, saved) / np.vdot(x, x)
        r = np.linalg.norm(saved - a * x) / np.linalg.norm(saved)
        if best is None or r < best[0]:
            best = (r, df, a)
    r, df, a = best
    out = {k: a * ir.apply(v, df, 0.0, 0.0, dwell, hzppm) for k, v in raw.items()}
    return out, r, df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bs.OUT = OUT
    metab = {r: np.load(bs.IDEAL / f"ideal_{r}_metabolites_only_avglw.npy") for r in bs.SNR}
    tcr = {r: bs.fit(metab[r], OUT / f"{r}_metab_tcr", bs.control(r))[1]["Cre+PCr"].concentration
           for r in bs.SNR}
    pp = {}
    for r in bs.SNR:
        pp[r], resid, df = parts(r)
        print(f"{r}: rebuilt background vs saved: relative residual {resid:.4f} "
              f"(shift {df:+.2f} Hz); parts {list(pp[r])}", flush=True)
    other = {"acc": "wm75", "wm75": "acc"}
    mm = lambda r: sum(v for k, v in pp[r].items() if k != "baseline")  # noqa: E731
    cases = {}
    for r in bs.SNR:
        o, k = other[r], tcr[r] / tcr[other[r]]
        base, full = pp[r]["baseline"], sum(pp[r].values())
        cases[(r, "full")] = metab[r] + full
        cases[(r, "baseline only")] = metab[r] + base
        cases[(r, "MM+Lip only")] = metab[r] + mm(r)
        cases[(r, "MM20 only")] = metab[r] + pp[r]["MM20"]
        cases[(r, "full minus MM20")] = metab[r] + full - pp[r]["MM20"]
        cases[(r, f"own MM + {o} baseline")] = metab[r] + mm(r) + k * pp[o]["baseline"]
        cases[(r, f"{o} MM + own baseline")] = metab[r] + k * mm(o) + base
    rows = []
    for (r, label), fid in cases.items():
        tmpl, tr = bs.control(r), bs.truth(r)
        work = OUT / f"{r}_{label.replace(' ', '_').replace('+', 'p')}"
        work.mkdir(exist_ok=True)
        _, c0 = bs.fit(fid, work / "noiseless", tmpl)
        sigma = 0.01 * np.abs(fid).max()
        for i in range(4):
            s = np.mean([bs.fit(fid + sigma * bs.noise(len(fid), 900 + j), work / f"cal{i}{j}",
                                tmpl)[0].snr for j in range(3)])
            sigma *= s / bs.SNR[r]

        def one(k):
            return bs.fit(fid + sigma * bs.noise(len(fid), 100 + k), work / f"s{k:02d}", tmpl)

        with ThreadPoolExecutor(max_workers=16) as pool:
            res = list(pool.map(one, range(bs.DRAWS)))
        snr = float(np.mean([t.snr for t, _ in res]))
        for m in bs.METS:
            est = np.array([c[m].ratio if m in c else 0.0 for _, c in res])
            rows.append(dict(region=r, case=label, metabolite=m, truth=tr[m],
                             noiseless_bias=(c0[m].ratio if m in c0 else 0.0) - tr[m],
                             bias=float(est.mean() - tr[m]),
                             se=float(est.std(ddof=1) / np.sqrt(len(est))), snr=snr))
        sel = {x["metabolite"]: x for x in rows[-len(bs.METS):]}
        print(f"{r:5s} {label:26s} S/N {snr:3.0f}  " + "  ".join(
            f"{m} {sel[m]['bias']:+.3f}±{sel[m]['se']:.3f}" for m in SHOW), flush=True)
    with open(OUT / "background_split.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
