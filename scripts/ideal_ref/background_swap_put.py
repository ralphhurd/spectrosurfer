"""How much does the putamen truth's metabolite / background split matter? (RH, 2026-10-23)

The putamen average (FWHM 0.043 ppm, S/N 37) resolves its metabolites less well
than the ACC average (0.029, S/N 69), so how LCModel split it into metabolites and
non-metabolite background (spline + MM + lipid) is less certain -- the noiseless
round trip already misses MYO by +0.09. As ``background_swap.py`` did for ACC /
wm75: the putamen metabolites-only spectrum under each of

* its own background (the truth as built);
* the ACC truth's background (the better-resolved split);
* the cortical-slab and the L-BG-slab wm75 backgrounds;
* no background,

each donor rescaled to the putamen's tCr (noiseless fits of the metabolites-only
spectra, each with its own control), fitted with the putamen's control noiseless
and at S/N 37 (the average's) and 17 (the in vivo median), against the putamen
truth's own amplitudes. If a bias moves with the background, the split is the
cause; the spread across backgrounds bounds what the uncertain split can do to
the sim's putamen results. Donor backgrounds sit in their own real session's
frame (shifts within ~0.01 ppm): broad, so that is second order.

    uv run --extra imaging python scripts/ideal_ref/background_swap_put.py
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
OUT = Path("~/Desktop/background_swap_put").expanduser()
#: (directory, file tag, the real session whose control fits it)
SOURCES = {"put": (IDEAL / "subcort", "put", "testcsi39_6"),
           "acc": (IDEAL, "acc", "testcsi36_8"),
           "wm75 (cortical slab)": (IDEAL, "wm75", "testcsi35_8"),
           "wm75 (L-BG slab)": (IDEAL / "subcort", "wm75", "testcsi29_10")}
SNRS = (37, 17)
DRAWS = 16
METS = {"NAA+NAAG": ("NAA", "NAAG"), "Glu": ("Glu",), "Gln": ("Gln",), "Glu+Gln": ("Glu", "Gln"),
        "MYO": ("MYO",), "Gly": ("Gly",), "Gly+MYO": ("Gly", "MYO"), "GPC+Pch": ("GPC", "PCh"),
        "GABA": ("GABA",), "GSH": ("GSH",)}
SHOW = ("NAA+NAAG", "Glu", "Gln", "MYO", "Gly", "Gly+MYO", "GPC+Pch")


def control(name: str) -> str:
    _d, tag, scan = SOURCES[name]
    return ir.control_text(scan, tag)


def load(name: str, kind: str) -> np.ndarray:
    d, tag, _ = SOURCES[name]
    return np.load(d / f"ideal_{tag}_{kind}_avglw.npy")


def truth() -> dict[str, float]:
    a = truth_from_coord(read_coord(IDEAL / "subcort" / "ideal_put_avg.COORD")).amplitudes
    tcr = a["Cre"] + a["PCr"]
    return {m: sum(a.get(c, 0.0) for c in cs) / tcr for m, cs in METS.items()}


def fit(fid, stem: Path, tmpl: str):
    write_raw(f"{stem}.RAW", fid, stem.name)
    tab = ir.run(ir.edit(tmpl, stem, stem.name, truth=False), stem, pdf=False)
    return tab, {c.metabolite: c for c in tab.concentrations}


def ratio(c: dict, m: str) -> float:
    if m in c:
        return c[m].ratio
    parts = [c[p].ratio for p in METS[m] if p in c]      # a sum the control does not report
    return float(sum(parts)) if parts else 0.0


def noise(n, seed):
    g = np.random.default_rng(seed)
    return (g.standard_normal(n) + 1j * g.standard_normal(n)) / np.sqrt(2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metab = {n: load(n, "metabolites_only") for n in SOURCES}
    back = {n: load(n, "clean") - metab[n] for n in SOURCES}
    tcr = {n: fit(metab[n], OUT / f"tcr_{n.split()[0]}_{i}", control(n))[1]["Cre+PCr"].concentration
           for i, n in enumerate(SOURCES)}
    cases = {f"{n} background": metab["put"] + back[n] * tcr["put"] / tcr[n] for n in SOURCES}
    cases["no background"] = metab["put"]
    tmpl, tr = control("put"), truth()
    rows = []
    for ci, (label, fid) in enumerate(cases.items()):
        work = OUT / f"case{ci}"
        work.mkdir(exist_ok=True)
        _t0, c0 = fit(fid, work / "noiseless", tmpl)
        for snr_goal in SNRS:
            sigma = 0.01 * np.abs(fid).max()
            for i in range(4):
                s = np.mean([fit(fid + sigma * noise(len(fid), 900 + j), work / f"cal{snr_goal}_{i}{j}",
                                 tmpl)[0].snr for j in range(3)])
                sigma *= s / snr_goal

            def one(k, sigma=sigma, snr_goal=snr_goal):
                return fit(fid + sigma * noise(len(fid), 100 + k), work / f"s{snr_goal}_{k:02d}", tmpl)

            with ThreadPoolExecutor(max_workers=16) as pool:
                res = list(pool.map(one, range(DRAWS)))
            snr = float(np.mean([t.snr for t, _ in res]))
            for m in METS:
                est = np.array([ratio(c, m) for _, c in res])
                rows.append(dict(background=label, target_snr=snr_goal, snr=snr, metabolite=m,
                                 truth=tr[m], noiseless_bias=ratio(c0, m) - tr[m],
                                 bias=float(est.mean() - tr[m]),
                                 se=float(est.std(ddof=1) / np.sqrt(len(est)))))
            print(f"{label:30s} S/N {snr:3.0f}  " + "  ".join(
                f"{x['metabolite']} {x['bias']:+.3f}" for x in rows[-len(METS):] if x["metabolite"] in SHOW),
                flush=True)
    with open(OUT / "background_swap_put.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nputamen ratio-to-tCr bias, noiseless [then S/N 37 | S/N 17, mean of 16 +/- SE]; truth:",
          {m: round(tr[m], 3) for m in SHOW})
    for label in cases:
        sel = [x for x in rows if x["background"] == label]
        print(f"{label:30s} " + " ".join(
            f"{m} {next(x for x in sel if x['metabolite'] == m)['noiseless_bias']:+.3f} ["
            + " | ".join(f"{x['bias']:+.3f}±{x['se']:.3f}" for x in sel if x["metabolite"] == m) + "]"
            for m in SHOW))


if __name__ == "__main__":
    main()
