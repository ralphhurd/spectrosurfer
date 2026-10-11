"""Each recon setting's test-retest SD relative to the default, pooled over cells.

Seven (or, with TEST_RETEST_EXCLUDE=V2, six) pairs resolve a single region's
within-subject SD only to about ±30 %, so settings are compared on the
geometric mean of within-SD / default within-SD over every region x metabolite
cell, with a 95 % bootstrap interval that resamples volunteers.

    uv run --extra imaging python scripts/test_retest/pooled.py [CONFIG ...]
    TEST_RETEST_EXCLUDE=V2 uv run --extra imaging python scripts/test_retest/pooled.py
"""
import sys

import numpy as np

from test_retest import CONFIGS, PAIRS, _table

BASE = "fermi_pcon"
REGIONS = ("acc", "supfront", "cmidfront", "rmidfront", "wm75")   # pcc is not in these grids
METABOLITES = ("NAA", "Glu", "Gln", "MYO", "GPC+Pch")


def main(configs) -> None:
    configs = (BASE, *[c for c in configs if c != BASE])
    vols = list(PAIRS)
    diff = {c: {} for c in configs}
    for c in configs:
        for v, (a, b) in PAIRS.items():
            ta, tb = _table(c, a), _table(c, b)
            diff[c][v] = {(r, m): float(ta[(r, m)]["ratio_af"]) - float(tb[(r, m)]["ratio_af"])
                          for r in REGIONS for m in METABOLITES if (r, m) in ta and (r, m) in tb}
    cells = [(r, m) for r in REGIONS for m in METABOLITES
             if all((r, m) in diff[c][v] for c in configs for v in vols)]

    def wsd(c, vs, cell):
        x = np.array([diff[c][v][cell] for v in vs])
        return np.sqrt(np.mean(x ** 2) / 2)

    def gm(c, vs, mets):
        cs = [x for x in cells if x[1] in mets]
        return float(np.exp(np.mean([np.log(wsd(c, vs, x) / wsd(BASE, vs, x)) for x in cs])))

    rng = np.random.default_rng(0)
    print(f"{len(vols)} volunteers ({', '.join(vols)}), {len(cells)} region x metabolite cells; "
          f"within-subject SD / {BASE}'s, geometric mean, [95 % bootstrap over volunteers]")
    groups = [(METABOLITES, "all 5")] + [((m,), m) for m in METABOLITES]
    print(f"  {'config':13s}" + "".join(f"{g:>20s}" for _, g in groups))
    for c in configs[1:]:
        out = []
        for mets, _ in groups:
            boots = [gm(c, list(rng.choice(vols, len(vols))), mets) for _ in range(2000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out.append(f"{gm(c, vols, mets):.2f} [{lo:.2f},{hi:.2f}]")
        print(f"  {c:13s}" + "".join(f"{x:>20s}" for x in out))


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or tuple(CONFIGS))
