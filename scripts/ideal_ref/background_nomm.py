"""Can the spline carry the whole non-metabolite part alone? (RH, 2026-10-17)

RH: "with DKNTMN 0.02, spline may be able to estimate non-metabolite contribution
alone". ``background_split.py`` found MM20 pushes Glu/Gln up in both regions and
wm75's spline baseline pushes them down. Here the same spectra (metabolites +
background parts, from ``background_split.parts``) are fitted with every MM and
lipid basis term OMITTED (CHOMIT; their CHCOMB sums dropped), so the 0.02 ppm
spline must absorb MMs and lipids too. Compare with background_split.csv, which
fitted them with the MM/lipid basis in.

    uv run --extra imaging python scripts/ideal_ref/background_nomm.py
"""
from __future__ import annotations

import csv
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import background_split as split  # noqa: E402
import background_swap as bs  # noqa: E402

OUT = Path("~/Desktop/background_nomm").expanduser()
MM_LIP = ("MM09", "MM12", "MM14", "MM17", "MM20", "Lip09", "Lip13a", "Lip13b", "Lip20")


def no_mm(text: str) -> str:
    """The control with every MM/lipid term omitted and their sums dropped."""
    keep, combos = [], []
    for line in text.splitlines():
        k = line.strip().split("=")[0].strip().upper()
        if k in ("NOMIT",) or k.startswith("CHOMIT"):
            continue
        if k.startswith("CHCOMB"):
            if not any(t in line for t in MM_LIP):
                combos.append(line.split("=", 1)[1].strip())
            continue
        if k == "NCOMBI":
            continue
        keep.append(line)
    extra = [f" NCOMBI = {len(combos)}"] + [f" CHCOMB({i + 1}) = {c}" for i, c in enumerate(combos)]
    extra += [f" NOMIT = {len(MM_LIP)}"] + [f" CHOMIT({i + 1}) = '{m}'" for i, m in enumerate(MM_LIP)]
    end = next(i for i in range(len(keep) - 1, -1, -1) if re.match(r"\s*\$END", keep[i]))
    return "\n".join(keep[:end] + extra + keep[end:]) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bs.OUT = OUT
    metab = {r: np.load(bs.IDEAL / f"ideal_{r}_metabolites_only_avglw.npy") for r in bs.SNR}
    pp = {r: split.parts(r)[0] for r in bs.SNR}
    tcr = {r: bs.fit(metab[r], OUT / f"{r}_metab_tcr", bs.control(r))[1]["Cre+PCr"].concentration
           for r in bs.SNR}
    other = {"acc": "wm75", "wm75": "acc"}
    mm = lambda r: sum(v for k, v in pp[r].items() if k != "baseline")  # noqa: E731
    cases = {}
    for r in bs.SNR:
        o, k = other[r], tcr[r] / tcr[other[r]]
        cases[(r, "full")] = metab[r] + sum(pp[r].values())
        cases[(r, "baseline only")] = metab[r] + pp[r]["baseline"]
        cases[(r, "MM+Lip only")] = metab[r] + mm(r)
        cases[(r, "MM20 only")] = metab[r] + pp[r]["MM20"]
        cases[(r, f"{o} full background")] = metab[r] + k * sum(pp[o].values())
        cases[(r, "no background")] = metab[r]
    rows = []
    for (r, label), fid in cases.items():
        tmpl, tr = no_mm(bs.control(r)), bs.truth(r)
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
        print(f"{r:5s} {label:22s} S/N {snr:3.0f}  " + "  ".join(
            f"{m} {sel[m]['bias']:+.3f}±{sel[m]['se']:.3f}" for m in split.SHOW), flush=True)
    with open(OUT / "background_nomm.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
