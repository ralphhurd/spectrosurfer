"""Accuracy and precision in mM: Coello vs Kirchner vs ZF-ECC, every metabolite.

Box-and-whisker of the error (estimate - truth, mM) over the 100 lock-down draws
of one summed region (5x5 or 7x7), one box per method, for every basis
metabolite and the four combinations. Bias is where the box sits relative to
zero (the truth); precision is its height. The truth holds no Pch, Crn, GSSG or
-CrCH2, so their boxes show what a method reports for an absent metabolite; the
grey band is the median observed SD of the metabolites that are present, for
scale. Cre/PCr, Glu/Gln, GPC/Pch and NAA/NAAG sit beside their sum, so a method
that cannot separate a pair shows wide, opposed boxes over a tight sum.

Each method uses its best coil-combination variant, chosen by the lock-down
score (mean |bias| % over NAA+NAAG, GPC+Pch, MYO, Glu across both truths and
both conditions, scripts/multicoil/default_lockdown.py):

- ZF-ECC: Fermi + zero-fill 32 + smooth post-ZF ECC; per-coil ECC on / off /
  prewhitened.
- Kirchner: overdiscrete x4 with a water B0 map, smooth ECC, per-coil ECC on
  (the only Kirchner variant in the lock-down).
- Coello: spatio-temporal polynomial reference; per-coil poly / poly eddy-only,
  order 2 / 4, or per-coil off (Coello-faithful).

mM: every draw's concentration is put in units of that arm's noiseless tCr and
then anchored to tCr = 9.18 mM (testcsi53's 45x50 mm SVS, water-scaled, the
same box as the phantom's template). tCr's own bias is therefore against its
noiseless fit, not the truth. Undefined fits (%SD 999) are kept at the
concentration LCModel reports (usually 0): dropping them would bias an absent
metabolite upward.

    uv run python scripts/multicoil/method_boxplot.py [--sum sum5x5] [--cell t53_lw050_snr8]
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LOCK = Path.home() / "Desktop" / "sim_calibration" / "lockdown"
TRUTH_DIR = Path.home() / "Desktop" / "truth"
TRUTH = {"t53": TRUTH_DIR / "testcsi53_sum.COORD", "t35": TRUTH_DIR / "testcsi35_8_sum.COORD"}
OUT = Path("reports") / "figures"
TCR_MM = 9.18          # testcsi53 svs6 (45x50x10 mm) Cre+PCr, water-scaled, mM

METHODS = {
    "ZF-ECC": ["mc_default", "mc_pcoff", "mc_prewhite"],
    "Kirchner": ["mc_kirchner_smooth"],
    "Coello": ["mc_pcpoly_poly4", "mc_pcpoly_poly4_eddy", "mc_pcpoly_poly2_eddy",
               "mc_pcoff_poly4_eddy"],
}
COLOR = {"ZF-ECC default": "#56B4E9", "ZF-ECC": "#0072B2", "Kirchner": "#E69F00",
         "Coello": "#009E73"}
#: The SpectroSurfer default (per-coil ECC on), shown beside ZF-ECC's best-scoring
#: variant: per-coil off scores best in the sim but failed on real data (V2,
#: testcsi34_9), so both are drawn.
DEFAULT_ARM = "mc_default"
SCORED = ("NAA+NAAG", "GPC+Pch", "MYO", "Glu")
COMBOS = {"NAA+NAAG": ("NAA", "NAAG"), "Cre+PCr": ("Cre", "PCr"),
          "GPC+Pch": ("GPC", "Pch"), "Glu+Gln": ("Glu", "Gln"),
          # Not an LCModel CHCOMB: summed per draw here (RH, 2026-10-13), since
          # Gly sits under the MYO singlet at 3.55 ppm.
          "Gly+MYO": ("Gly", "MYO")}
#: Pairs beside their sum, then the rest; absent-from-truth metabolites last.
ROW1 = ["NAA", "NAAG", "NAA+NAAG", "Cre", "PCr", "Cre+PCr", "Glu", "Gln", "Glu+Gln",
        "GPC", "Pch", "GPC+Pch", "Gly", "MYO", "Gly+MYO"]
ROW2 = ["ASP", "PE", "GABA", "Glc", "ASC", "Lac", "Tau", "GSH", "SCY", "Ala", "Suc",
        "Crn", "GSSG", "-CrCH2"]
#: The basis calls truth's names differently in two places.
TRUTH_NAME = {"Pch": "PCho"}


def truth_mm(coord: Path, tcr_mm: float) -> dict[str, float]:
    from mrsi_pipeline.sim.coord import read_coord
    from mrsi_pipeline.sim.truth import truth_from_coord

    amp = truth_from_coord(read_coord(coord)).amplitudes
    tcr = amp["Cre"] + amp["PCr"]
    t = {m: amp.get(m, amp.get(TRUTH_NAME.get(m, m), 0.0)) / tcr * tcr_mm for m in ROW1 + ROW2}
    for c, (a, b) in COMBOS.items():
        t[c] = t[a] + t[b]
    return t


FALLBACK: set = set()


def load(cell_dir: Path, est: str, tcr_mm: float):
    """{arm: {metabolite: array of mM over draws}} for one estimator."""
    conc = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader((cell_dir / "calibration_fits.csv").open()):
        if r["estimator"] == est:
            conc[r["arm"]][int(r["replicate"])][r["metabolite"]] = float(r["conc"])
    out = {}
    for arm, by_rep in conc.items():
        reps = sorted(k for k in by_rep if k >= 0)
        ref = by_rep.get(-1, {}).get("Cre+PCr")
        if ref is None:
            # The noiseless fit can fail outright (LCModel FATAL TWOREG 4 with a
            # light background, 2026-10-13); fall back to the draws' own mean tCr.
            ref = float(np.mean([by_rep[k]["Cre+PCr"] for k in reps if "Cre+PCr" in by_rep[k]]))
            FALLBACK.add((cell_dir.name, est, arm))
            print(f"# {cell_dir.name} {est} {arm}: no noiseless fit; scaled on the "
                  "draws' mean tCr")
        scale = tcr_mm / ref
        out[arm] = {m: np.array([by_rep[k].get(m, 0.0) for k in reps]) * scale
                    for m in by_rep[reps[0]]}
        for c, (x, y) in COMBOS.items():
            if c not in out[arm] and x in out[arm] and y in out[arm]:
                out[arm][c] = out[arm][x] + out[arm][y]
    return out


def choose(est: str) -> dict[str, str]:
    """Best arm per method on the lock-down score, all four cells."""
    scores = defaultdict(list)
    for d in sorted(LOCK.iterdir()):
        if not (d / "calibration_summary.csv").exists():
            continue
        for r in csv.DictReader((d / "calibration_summary.csv").open()):
            if r["estimator"] == est and r["metabolite"] in SCORED:
                scores[(d.name.replace("_poly", ""), r["arm"])].append(
                    abs(float(r["bias_vs_truth_pct"])))
    per_arm = defaultdict(list)
    for (cell, arm), v in scores.items():
        if len(v) == len(SCORED):
            per_arm[arm].append(np.mean(v))
    pick = {}
    for meth, arms in METHODS.items():
        ok = [a for a in arms if len(per_arm.get(a, [])) == 4]
        pick[meth] = min(ok, key=lambda a: np.mean(per_arm[a]))
    return pick, {a: float(np.mean(v)) for a, v in per_arm.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sum", default="sum5x5", choices=["sum3x3", "sum5x5", "sum7x7"])
    ap.add_argument("--cell", default="t53_lw050_snr8",
                    help="A lock-down cell (with its _poly companion).")
    ap.add_argument("--ylim", type=float, nargs=2, default=(-3.0, 4.0),
                    help="Common vertical axis (mM) for every figure; beyond is clipped.")
    ap.add_argument("--run-dir", type=Path,
                    help="Any other calibration run instead of a lock-down cell; its "
                         "name must end in lw<ppm x 1000>_snr<N>.")
    ap.add_argument("--truth", type=Path, help="The run's truth .COORD (with --run-dir).")
    ap.add_argument("--tcr-mm", type=float, default=TCR_MM,
                    help="tCr anchor (mM) for the truth's region.")
    a = ap.parse_args()

    best, score = choose(a.sum)
    pick = {"ZF-ECC default": DEFAULT_ARM, **best}
    if best["ZF-ECC"] == DEFAULT_ARM:
        del pick["ZF-ECC default"]
    if a.run_dir:
        name = a.run_dir.name
        cond_key = "_".join(name.split("_")[-2:])
        T = truth_mm(a.truth, a.tcr_mm)
        data = load(a.run_dir, a.sum, a.tcr_mm)
        truth_label = a.truth.stem
        man = a.run_dir / "calibration_manifest.json"
        if man.exists():
            import json
            donor = json.loads(man.read_text()).get("composite_from")
            if donor:
                truth_label += f" metabolites + {Path(donor).stem} background"
    else:
        name, cond_key = a.cell, a.cell[4:]
        T = truth_mm(TRUTH[a.cell[:3]], a.tcr_mm)
        data = {**load(LOCK / a.cell, a.sum, a.tcr_mm),
                **load(LOCK / f"{a.cell}_poly", a.sum, a.tcr_mm)}
        truth_label = TRUTH[a.cell[:3]].stem
    err = {meth: {m: data[arm][m] - T[m] for m in ROW1 + ROW2 if m in data[arm]}
           for meth, arm in pick.items()}
    present = [m for m in ROW1 + ROW2 if T[m] > 0 and m not in COMBOS]
    band = float(np.median([err[k][m].std(ddof=1) for k in err for m in present]))

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for meth, arm in pick.items():
        for m in ROW1 + ROW2:
            e = err[meth][m]
            rows.append(dict(method=meth, arm=arm, metabolite=m, truth_mM=round(T[m], 3),
                             mean_mM=round(float(e.mean() + T[m]), 3),
                             bias_mM=round(float(e.mean()), 3),
                             sd_mM=round(float(e.std(ddof=1)), 3),
                             rmse_mM=round(float(np.sqrt((e ** 2).mean())), 3)))
    # The run's parent folder too: nohsvd/t53_lw050_snr8 and lockdown's t53_lw050_snr8
    # share a name and overwrote each other.
    stem = f"method_boxplot_{a.run_dir.parent.name + '_' if a.run_dir else ''}{name}_{a.sum}"
    with (OUT / f"{stem}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # The regional fit's own LCModel S/N (default recon), the number that matches
    # in vivo (RH, 2026-10-13), rather than the center-voxel S/N the noise was set by.
    run_dir = a.run_dir if a.run_dir else LOCK / a.cell
    snr = next((float(r["snr"]) for r in csv.DictReader(
        (run_dir / "calibration_summary.csv").open())
        if r["arm"] == DEFAULT_ARM and r["estimator"] == a.sum
        and r["metabolite"] == "NAA+NAAG"), float("nan"))
    lw = int(cond_key.split("_")[0][2:]) / 1000
    cond = f"{lw:.2f} ppm, regional-fit LCModel S/N {snr:.0f}"
    fig, axes = plt.subplots(2, 1, figsize=(15, 8.6))
    for ax, mets in zip(axes, (ROW1, ROW2)):
        ax.axhspan(-band, band, color="#e9ecef", zorder=0)
        ax.axhline(0, color="#343a40", lw=1.1, zorder=1)
        for i, m in enumerate(mets):
            for j, (meth, arm) in enumerate(pick.items()):
                x = i + (j - (len(pick) - 1) / 2) * (0.84 / len(pick))
                e = err[meth][m]
                bp = ax.boxplot([e], positions=[x], widths=0.7 / len(pick), whis=(2.5, 97.5),
                                showfliers=True, patch_artist=True, manage_ticks=False,
                                flierprops=dict(marker=".", markersize=2.5,
                                                markeredgecolor=COLOR[meth], alpha=0.5),
                                medianprops=dict(color="white", lw=1.4),
                                whiskerprops=dict(color=COLOR[meth], lw=1),
                                capprops=dict(color=COLOR[meth], lw=1))
                bp["boxes"][0].set(facecolor=COLOR[meth], edgecolor=COLOR[meth], alpha=0.85)
                ax.plot(x, e.mean(), marker="D", ms=3.5, color="black", zorder=4)
            if m in COMBOS or T[m] == 0:
                ax.axvspan(i - 0.45, i + 0.45, color="#fff3cd" if T[m] == 0 else "#e7f1ff",
                           zorder=0, alpha=0.7)
        ax.set_xticks(range(len(mets)))
        ax.set_xticklabels([f"{m}\n{T[m]:.2f}" for m in mets], fontsize=8.5)
        ax.set_xlim(-0.6, len(mets) - 0.4)
        ax.set_ylabel("estimate − truth (mM)")
        ax.set_ylim(*a.ylim)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dee2e6", lw=0.6, zorder=0)
    axes[1].set_xlabel("metabolite, with true concentration (mM) — blue: sums; "
                       "yellow: absent from the truth", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[m]) for m in pick]
    name = {"mc_default": "per-coil ECC on, SpectroSurfer default",
            "mc_pcoff": "per-coil ECC off", "mc_prewhite": "prewhitened"}
    labels = [f"{m.removesuffix(' default')} ({name.get(pick[m], pick[m].removeprefix('mc_'))}; "
              f"score {score[pick[m]]:.1f} %)" for m in pick]
    handles += [plt.Line2D([], [], marker="D", ls="", color="black", ms=4),
                plt.Rectangle((0, 0), 1, 1, color="#e9ecef")]
    labels += ["mean (bias)", f"± median SD of present metabolites ({band:.2f} mM)"]
    fig.legend(handles, labels, ncol=3, fontsize=8.5, frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 0.975))
    fig.suptitle(f"Accuracy and precision by method — {a.sum.replace('sum', '')} summed "
                 f"region, {cond}, 100 draws ({truth_label} truth, tCr = {a.tcr_mm} mM)",
                 fontsize=11, y=0.995)
    fig.text(0.01, 0.004, "Box: IQR; whiskers 2.5–97.5 %; dots beyond. Each method uses its "
             "best coil-combination variant by the lock-down score (mean |bias| over "
             "NAA+NAAG, GPC+Pch, MYO, Glu; 2 truths × 2 conditions), plus the ZF-ECC "
             "default (per-coil ECC on). Gly+MYO is summed per draw. Undefined fits kept "
             "at the reported concentration. Axis fixed at "
             f"{a.ylim[0]:g} to {a.ylim[1]:g} mM for every figure; anything beyond is "
             "clipped.", fontsize=7.5, color="#5c6773", wrap=True, va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 0.925))
    fig.savefig(OUT / f"{stem}.png", dpi=170)
    print(f"wrote {OUT / stem}.png and .csv; picks {pick}; band {band:.3f} mM")


if __name__ == "__main__":
    main()
