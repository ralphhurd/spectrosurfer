"""Choose SpectroSurfer's default recon by overall absolute bias (RH, 2026-10-10).

RH's criterion: the most important optimisation is the absolute value of
overall bias. Per metabolite the bias is scored against truth (ratio to
Cre+PCr), then its ABSOLUTE value is averaged over metabolites, so opposing
biases can't look better than they are. FWHM and S/N gains should show up in
that number rather than being scored separately. The RMS error (bias and true
scatter combined) is reported beside it.

Grid: two truths (testcsi53 subcortical whole grid; testcsi35_8 cortical) x two
conditions (0.05 ppm / S/N 8; 0.03 ppm / S/N 16), 100 draws, the multi-coil
phantom with the measured per-coil frequency disagreement (0.25 Hz), and arms
without the brick reference except mc_ecc64, kept as the comparison.

    uv run --extra imaging python scripts/multicoil/default_lockdown.py run
    uv run --extra imaging python scripts/multicoil/default_lockdown.py score
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

WORK = Path("~/Desktop/sim_calibration/lockdown").expanduser()
TEMPLATE = "~/Desktop/mrsi_data/testcsi_test"
TRUTHS = {"t53": "~/Desktop/truth/testcsi53_sum.COORD",
          "t35": "~/Desktop/truth/testcsi35_8_sum.COORD"}
CONDITIONS = {"lw050_snr8": ("0.05", "8"), "lw030_snr16": ("0.03", "16")}
ARMS = ("mc_none", "mc_default", "mc_pcoff", "mc_prewhite", "mc_ecc64",
        "mc_ecc64_smooth", "mc_ecc64_smooth_pcoff", "mc_kirchner_smooth")
DRAWS = 100
COIL_FREQ_SD_HZ = "0.25"
#: Scored (Gln, +60-150 %, would swamp the rest; it is printed beside).
SCORED = ("NAA+NAAG", "GPC+Pch", "MYO", "Glu")
ESTIMATORS = ("voxel", "sum3x3", "sum5x5", "sum7x7")


def cells():
    return [(t, c) for t in TRUTHS for c in CONDITIONS]


def run(workers: int = 18) -> None:
    for t, c in cells():
        out = WORK / f"{t}_{c}"
        if (out / "calibration_summary.csv").exists():
            print(f"# {out.name}: done already", flush=True)
            continue
        lw, snr = CONDITIONS[c]
        cmd = ["mrsi-bias", "calibration", "--truth", TRUTHS[t], "--out-dir", str(out),
               "--replicates", str(DRAWS), "--workers", str(workers),
               "--linewidth", lw, "--target-snr", snr, "--multicoil", TEMPLATE,
               "--coil-freq-sd-hz", COIL_FREQ_SD_HZ, "--arms", *ARMS]
        print("#", " ".join(cmd), flush=True)
        out.mkdir(parents=True, exist_ok=True)
        with open(out.with_suffix(".log"), "w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def scores(path: Path) -> dict:
    rows = list(csv.DictReader(open(path)))
    out = {}
    for arm in ARMS:
        for est in ESTIMATORS:
            d = {r["metabolite"]: r for r in rows if r["arm"] == arm and r["estimator"] == est}
            if not all(m in d for m in SCORED):
                continue
            bias = {m: float(d[m]["bias_vs_truth_pct"]) for m in (*SCORED, "Gln") if m in d}
            out[(arm, est)] = dict(
                abs_bias=float(np.mean([abs(bias[m]) for m in SCORED])),
                rmse=float(np.mean([np.hypot(bias[m], float(d[m]["empirical_sd_pct"]))
                                    for m in SCORED])),
                gln=bias.get("Gln", float("nan")),
                fwhm=float(d["NAA+NAAG"]["fwhm_ppm"]), snr=float(d["NAA+NAAG"]["snr"]),
                bias=bias)
    return out


def score() -> None:
    table = {}
    for t, c in cells():
        path = WORK / f"{t}_{c}" / "calibration_summary.csv"
        if path.exists():
            table[(t, c)] = scores(path)
    if not table:
        raise SystemExit("no results yet")
    for est in ESTIMATORS:
        print(f"\n=== {est}: mean |bias| % over {', '.join(SCORED)}  (RMS error %)  [Gln bias]")
        print(f"  {'arm':22s}" + "".join(f"{t}_{c:>12s}      " for t, c in table) + "   mean |bias|  mean RMSE")
        for arm in ARMS:
            vals = [table[k].get((arm, est)) for k in table]
            if not all(vals):
                continue
            cellstr = "".join(f"{v['abs_bias']:5.1f} ({v['rmse']:5.1f}) [{v['gln']:+4.0f}]  "
                              for v in vals)
            print(f"  {arm:22s}{cellstr}   {np.mean([v['abs_bias'] for v in vals]):6.2f}"
                  f"      {np.mean([v['rmse'] for v in vals]):6.2f}")
    # Signed per-metabolite bias for the regional 5x5, so cancellation is visible.
    print("\n=== sum5x5 signed bias per metabolite (%), per cell")
    for (t, c), sc in table.items():
        print(f"  {t}_{c}")
        for arm in ARMS:
            v = sc.get((arm, "sum5x5"))
            if v:
                print(f"    {arm:22s} " + "  ".join(f"{m} {v['bias'][m]:+5.1f}" for m in SCORED)
                      + f"   FWHM {v['fwhm']:.4f}  S/N {v['snr']:.1f}")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "score"]()
