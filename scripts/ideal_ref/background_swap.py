"""Do the Glu/Gln biases follow the non-metabolite background? (RH, 2026-10-17)

Glu and Gln (hence Glx) both read HIGH in ACC and both LOW in wm75. Swap the
two regions' non-metabolite parts (background = clean - metabolites-only, from
``ideal_reference``) between their metabolite sets and refit at in vivo S/N: if
the biases switch sign with the background, the background is the cause.

Each background is rescaled to the receiving region's tCr (noiseless fit of
its metabolites-only spectrum), so it keeps its size relative to the
metabolites. Fitted with the receiving region's own control; ratios to each
fit's own tCr, against the truth amplitudes of ``ideal_{region}_avg.COORD``.

    uv run --extra imaging python scripts/ideal_ref/background_swap.py
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ideal_reference as ir  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lcmodel.raw import write_raw  # noqa: E402

from mrsi_pipeline.sim.truth import truth_from_coord  # noqa: E402

IDEAL = Path("~/Desktop/ideal_ref").expanduser()
OUT = Path("~/Desktop/background_swap").expanduser()
SNR = {"acc": 40, "wm75": 60}
DRAWS = 16
METS = {"Glu": ("Glu",), "Gln": ("Gln",), "Glu+Gln": ("Glu", "Gln"), "NAA+NAAG": ("NAA", "NAAG"),
        "MYO": ("MYO",), "GPC+Pch": ("GPC", "PCh"), "GABA": ("GABA",), "GSH": ("GSH",)}


def control(region):
    return (IDEAL / "conditions" / region / "own_1.00" / "r000.CONTROL").read_text()


def truth(region):
    a = truth_from_coord(read_coord(IDEAL / f"ideal_{region}_avg.COORD")).amplitudes
    tcr = a["Cre"] + a["PCr"]
    return {m: sum(a.get(c, 0.0) for c in cs) / tcr for m, cs in METS.items()}


def fit(fid, stem: Path, tmpl: str):
    write_raw(f"{stem}.RAW", fid, stem.name)
    tab = ir.run(ir.edit(tmpl, stem, stem.name, truth=False), stem, pdf=False)
    return tab, {c.metabolite: c for c in tab.concentrations}


def noise(n, seed):
    g = np.random.default_rng(seed)
    return (g.standard_normal(n) + 1j * g.standard_normal(n)) / np.sqrt(2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clean = {r: np.load(IDEAL / f"ideal_{r}_clean_avglw.npy") for r in SNR}
    metab = {r: np.load(IDEAL / f"ideal_{r}_metabolites_only_avglw.npy") for r in SNR}
    back = {r: clean[r] - metab[r] for r in SNR}
    tcr = {r: fit(metab[r], OUT / f"{r}_metab_tcr", control(r))[1]["Cre+PCr"].concentration
           for r in SNR}
    other = {"acc": "wm75", "wm75": "acc"}
    cases = {}
    for r in SNR:
        o = other[r]
        cases[(r, f"own ({r}) background")] = clean[r]
        cases[(r, f"{o} background")] = metab[r] + back[o] * tcr[r] / tcr[o]
        cases[(r, "no background")] = metab[r]
    rows = []
    for (r, label), fid in cases.items():
        tmpl, tr = control(r), truth(r)
        tag = f"{r}_{label.split()[0]}"
        work = OUT / tag
        work.mkdir(exist_ok=True)
        t0, c0 = fit(fid, work / "noiseless", tmpl)
        sigma = 0.01 * np.abs(fid).max()
        for i in range(4):
            s = np.mean([fit(fid + sigma * noise(len(fid), 900 + j), work / f"cal{i}{j}",
                             tmpl)[0].snr for j in range(3)])
            sigma *= s / SNR[r]

        def one(k):
            return fit(fid + sigma * noise(len(fid), 100 + k), work / f"s{k:02d}", tmpl)

        with ThreadPoolExecutor(max_workers=16) as pool:
            res = list(pool.map(one, range(DRAWS)))
        snr = float(np.mean([t.snr for t, _ in res]))
        for m in METS:
            est = np.array([c[m].ratio if m in c else 0.0 for _, c in res])
            rows.append(dict(region=r, background=label, metabolite=m, truth=tr[m],
                             noiseless_bias=(c0[m].ratio if m in c0 else 0.0) - tr[m],
                             bias=float(est.mean() - tr[m]),
                             se=float(est.std(ddof=1) / np.sqrt(len(est))), snr=snr))
        print(f"{r:5s} {label:22s} S/N {snr:3.0f}  " + "  ".join(
            f"{x['metabolite']} {x['bias']:+.3f}" for x in rows[-len(METS):]), flush=True)
    with open(OUT / "background_swap.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'region':6s} {'background':22s} " + " ".join(
        f"{m:>21s}" for m in ("Glu", "Gln", "Glu+Gln", "NAA+NAAG", "MYO")) + "   (bias, ratio to tCr; [noiseless])")
    for (r, label) in cases:
        sel = {x["metabolite"]: x for x in rows if x["region"] == r and x["background"] == label}
        print(f"{r:6s} {label:22s} " + " ".join(
            f"{sel[m]['bias']:+.3f}±{sel[m]['se']:.3f} [{sel[m]['noiseless_bias']:+.3f}]".rjust(21)
            for m in ("Glu", "Gln", "Glu+Gln", "NAA+NAAG", "MYO")))


if __name__ == "__main__":
    main()
