"""Real-data proxy for overall bias: MRSI regional ratios against the session's SVS.

There is no truth in vivo, but each cortical session also acquired single-voxel
spectra in the ACC and PCC. For every recon setting fitted by test_retest.py,
the MRSI ``acc`` / ``pcc`` regional ratio (to Cre+PCr) is compared with the
same session's SVS ratio. Partial volume differs between a region and a voxel,
but every setting is compared with the SAME SVS, so differences between
settings are attributable to the recon.

The score follows RH's criterion (2026-10-10): per metabolite, the mean signed
relative difference across sessions; then the mean of its ABSOLUTE value over
metabolites, so opposing biases cannot cancel. The mean |difference| per
session (which includes noise) is printed beside it.

    uv run --extra imaging python scripts/test_retest/svs_agreement.py
    TEST_RETEST_EXCLUDE=V2 uv run --extra imaging python scripts/test_retest/svs_agreement.py
"""
import csv
from pathlib import Path

import numpy as np

from test_retest import CONFIGS, PAIRS, WORK, study_of

GUI_OUTPUT = Path.home() / "Desktop/GUI_output"
#: MRSI region -> SVS series description.
VOXELS = {"acc": "SV ACC sLASER 30", "pcc": "SV PCC sLASER 30"}
#: MRSI name -> SVS name (both LCModel's, ratio to Cre+PCr).
METABOLITES = {"NAA": "NAA", "GPC+Pch": "GPC+Pch", "MYO": "MYO", "Glu": "Glu", "Gln": "Gln"}
SCORED = ("NAA", "GPC+Pch", "MYO", "Glu")          # Gln reported beside, not scored


def svs_ratios(study: str) -> dict:
    vox = {r["series_desc"]: r["structure"]
           for r in csv.DictReader(open(GUI_OUTPUT / f"{study}_svs_voxels.csv"))}
    res = {(r["structure"], r["metabolite"]): float(r["ratio_af"])
           for r in csv.DictReader(open(GUI_OUTPUT / f"{study}_svs_results.csv"))}
    return {(region, m): res.get((vox[desc], METABOLITES[m]))
            for region, desc in VOXELS.items() if desc in vox for m in METABOLITES}


def mrsi_ratios(cfg: str, scan: str) -> dict:
    path = WORK / cfg / f"{scan}_regional_results.csv"
    return {(r["structure"], r["metabolite"]): float(r["ratio_af"])
            for r in csv.DictReader(open(path)) if r["ratio_af"]}


def main() -> None:
    scans = [s for pair in PAIRS.values() for s in pair]
    svs = {}
    for scan in scans:
        try:
            svs[scan] = svs_ratios(study_of(scan))
        except FileNotFoundError:
            pass
    print(f"{len(svs)} of {len(scans)} sessions have SVS ({', '.join(PAIRS)}); "
          f"regions {', '.join(VOXELS)}")
    rows = []
    for cfg in CONFIGS:
        diffs = {m: [] for m in METABOLITES}
        for scan, ref in svs.items():
            try:
                got = mrsi_ratios(cfg, scan)
            except FileNotFoundError:
                continue
            for (region, m), s in ref.items():
                x = got.get((region, m))
                if s and x is not None:
                    diffs[m].append(100.0 * (x / s - 1.0))
        mean = {m: float(np.mean(d)) for m, d in diffs.items() if d}
        se = {m: float(np.std(d, ddof=1) / np.sqrt(len(d))) for m, d in diffs.items() if len(d) > 1}
        mad = {m: float(np.mean(np.abs(d))) for m, d in diffs.items() if d}
        score = float(np.mean([abs(mean[m]) for m in SCORED]))
        rows.append((cfg, score, mean, se, mad, len(diffs["NAA"])))
    print("\nMRSI region minus SVS, % of SVS (mean ± SE over sessions x regions)")
    for cfg, score, mean, se, mad, n in rows:
        cells = "  ".join(f"{m} {mean[m]:+5.1f}±{se[m]:.1f}" for m in METABOLITES)
        print(f"  {cfg:12s} n={n:2d}  score {score:5.2f}  |  {cells}")
    print("\nmean |difference| per comparison (includes noise), %")
    for cfg, score, mean, se, mad, n in rows:
        print(f"  {cfg:12s} " + "  ".join(f"{m} {mad[m]:5.1f}" for m in METABOLITES)
              + f"   mean over scored {np.mean([mad[m] for m in SCORED]):5.1f}")


if __name__ == "__main__":
    main()
