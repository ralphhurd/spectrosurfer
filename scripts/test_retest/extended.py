"""Test-retest and SVS agreement for any metabolites, from the full regional tables.

``pooled.py`` and ``svs_agreement.py`` read ``<scan>_regional_results.csv``,
which carries only NAA, Glu, Gln, MYO and GPC+Pch. RH (2026-10-13): GABA and
GSH matter more than, e.g., PE, so this reads ``_regional_results_all.csv``
and scores any list, with each metabolite's share of undefined fits (%SD 999,
reported as 0) beside it, since those enter the within-subject SD as zeros.

Within-subject SD per region (cortical: acc, supfront, cmidfront, rmidfront,
wm75) relative to the base config, geometric mean over regions, 95 % bootstrap
over volunteers; SVS agreement as svs_agreement.py (acc, pcc).

    uv run --extra imaging python scripts/test_retest/extended.py fermi_pcon_nohsvd
    TEST_RETEST_EXCLUDE=V2 uv run --extra imaging python scripts/test_retest/extended.py ...
    TEST_RETEST_METABOLITES=GABA,GSH,Glu ...
"""
import csv
import os
import sys

import numpy as np

from svs_agreement import GUI_OUTPUT, VOXELS
from test_retest import PAIRS, WORK, study_of

BASE = "fermi_pcon"
REGIONS = ("acc", "supfront", "cmidfront", "rmidfront", "wm75")
METABOLITES = tuple(os.environ.get(
    "TEST_RETEST_METABOLITES", "GABA,GSH,Glu,Gln,Glu+Gln,NAA,MYO,GPC+Pch").split(","))
UNDEFINED = 999.0


def table(cfg, scan):
    rows = csv.DictReader(open(WORK / cfg / f"{scan}_regional_results_all.csv"))
    return {(r["structure"], r["metabolite"]): (float(r["ratio_af"]), float(r["crlb_af"]))
            for r in rows if r["ratio_af"]}


def svs(study):
    vox = {r["series_desc"]: r["structure"]
           for r in csv.DictReader(open(GUI_OUTPUT / f"{study}_svs_voxels.csv"))}
    res = {(r["structure"], r["metabolite"]): (float(r["ratio_af"]), float(r["crlb_af"]))
           for r in csv.DictReader(open(GUI_OUTPUT / f"{study}_svs_results.csv"))}
    return {(reg, m): res.get((vox[d], m)) for reg, d in VOXELS.items() if d in vox
            for m in METABOLITES}


def main(configs):
    configs = (BASE, *[c for c in configs if c != BASE])
    vols = list(PAIRS)
    t = {c: {s: table(c, s) for p in PAIRS.values() for s in p} for c in configs}
    rng = np.random.default_rng(0)

    def wsd(c, vs, reg, m):
        d = [t[c][a][(reg, m)][0] - t[c][b][(reg, m)][0] for v in vs for a, b in [PAIRS[v]]]
        return np.sqrt(np.mean(np.square(d)) / 2)

    print(f"{len(vols)} volunteers ({', '.join(vols)}); regions {', '.join(REGIONS)}")
    print("within-subject SD / fermi_pcon's (geometric mean over regions) [95 % bootstrap]; "
          "undefined fits %")
    for c in configs:
        cells = []
        for m in METABOLITES:
            regs = [r for r in REGIONS if all((r, m) in t[x][s] for x in configs
                                              for p in PAIRS.values() for s in p)]
            und = 100 * np.mean([t[c][s][(r, m)][1] >= UNDEFINED for r in regs
                                 for p in PAIRS.values() for s in p])

            def gm(vs):
                ratios = [wsd(c, vs, r, m) / wsd(BASE, vs, r, m) for r in regs
                          if wsd(BASE, vs, r, m) > 0 and wsd(c, vs, r, m) > 0]
                return float(np.exp(np.mean(np.log(ratios)))) if ratios else float("nan")
            boot = [gm(list(rng.choice(vols, len(vols)))) for _ in range(500)]
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            cells.append(f"{m} {gm(vols):.2f} [{lo:.2f},{hi:.2f}] u{und:.0f}%")
        print(f"  {c:18s} " + "  ".join(cells))

    ref = {}
    for v in vols:
        for s in PAIRS[v]:
            try:
                ref[s] = svs(study_of(s))
            except FileNotFoundError:
                pass
    print("\nMRSI region minus SVS, % of SVS (mean ± SE; acc, pcc; both fits defined)")
    for c in configs:
        cells = []
        for m in METABOLITES:
            d = []
            for s, r in ref.items():
                for (reg, mm), sv in r.items():
                    x = t[c][s].get((reg, mm))
                    if mm == m and sv and x and sv[1] < UNDEFINED and x[1] < UNDEFINED and sv[0]:
                        d.append(100 * (x[0] / sv[0] - 1))
            cells.append(f"{m} {np.mean(d):+5.1f}±{np.std(d, ddof=1) / np.sqrt(len(d)):.1f} "
                         f"(n{len(d)})" if len(d) > 1 else f"{m} -")
        print(f"  {c:18s} " + "  ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1:] or ("fermi_pcon_nohsvd",))
