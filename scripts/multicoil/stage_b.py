"""Stage B of docs/multicoil-study.md: CSF-null vs default water suppression, simulated.

The troy 9/18 observations this tests (scripts/csf_null): CSF-null VAPOR narrowed
per-voxel lines by ~1 Hz per unit CSF fraction with or without ECC, and the
overdiscrete paths (Kirchner water, ECC at 64) added a further ~0.3-0.5 Hz that
was the first CSF-null effect significant with a measured N_eff. Here the truth
is known: one phantom (testcsi53's CSF map, 32 coils, eddy, intravoxel field),
residual water per pool from troy's measured doses, and a per-encode pulsation
jitter on the CSF pool swept over 0 / 0.5 / 1 rad. Each (suppression, jitter)
is one ``mrsi-bias calibration`` run with the same sigma and seeds, so default
and CSF-null are paired draw by draw.

    uv run --extra imaging python scripts/multicoil/stage_b.py run
    uv run --extra imaging python scripts/multicoil/stage_b.py analyse
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

WORK = Path("~/Desktop/sim_calibration/mcB").expanduser()
TRUTH = "~/Desktop/truth/testcsi53_sum.COORD"
TEMPLATE = "~/Desktop/mrsi_data/testcsi_test"
CSF = Path("~/Desktop/GUI_output/testcsi53_percentages_csf.txt").expanduser()
#: Stage A's 0.05 ppm / S/N 8 sigma (mc_pilot), fixed so every run is paired.
SIGMA = 0.01047
DRAWS = 20
JITTERS = (0.0, 0.5, 1.0)
SUPPRESSIONS = ("default", "csf_null")
ARMS = ("mc_none", "mc_default", "mc_kirchner_water", "mc_ecc64")
#: Tissue-motion conditions (2026-10-12): the moving compartment is testcsi53's
#: subcortical map (Greitz 1992). tag -> (global, deep, CSF) jitter in rad.
#: "m" = measured in the existing SVS (scripts/csf_null/svs_shot_phase.py),
#: CSF 0.5 rad; "s" = stress, ~5x the measured (near Helms 2001's 40 deg).
MOTION = {"m": (0.073, 0.068, 0.5), "s": (0.37, 0.34, 1.0)}
MOTION_MAP = Path("~/Desktop/GUI_output/testcsi53_percentages_subcort.txt").expanduser()
MOTION_ARMS = ("mc_none", "mc_default", "mc_ecc64_smooth")
HZPPM = 127.798625
N = 9


def run_dir(supp: str, jitter) -> Path:
    """``jitter`` is a CSF jitter (float) or a tissue-motion tag ("m", "s")."""
    return WORK / (f"{supp}_{jitter}" if isinstance(jitter, str) else f"{supp}_j{jitter:g}")


def run_motion(workers: int = 18) -> None:
    for tag, (g, d, c) in MOTION.items():
        for supp in SUPPRESSIONS:
            out = run_dir(supp, tag)
            if (out / "calibration_fits.csv").exists():
                print(f"# {out.name}: done already")
                continue
            cmd = ["mrsi-bias", "calibration", "--truth", TRUTH, "--out-dir", str(out),
                   "--replicates", str(DRAWS), "--workers", str(workers),
                   "--multicoil", TEMPLATE, "--csf-fraction", str(CSF),
                   "--suppression", supp, "--csf-jitter", str(c), "--voxels", "9",
                   "--motion-map", str(MOTION_MAP), "--deep-jitter", str(d),
                   "--global-jitter", str(g), "--sigma", str(SIGMA), "--arms", *MOTION_ARMS]
            print("#", " ".join(cmd), flush=True)
            out.mkdir(parents=True, exist_ok=True)
            with open(out.with_suffix(".log"), "w") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def run(workers: int = 18) -> None:
    for jitter in JITTERS:
        for supp in SUPPRESSIONS:
            out = run_dir(supp, jitter)
            if (out / "calibration_fits.csv").exists():
                print(f"# {out.name}: done already")
                continue
            cmd = ["mrsi-bias", "calibration", "--truth", TRUTH, "--out-dir", str(out),
                   "--replicates", str(DRAWS), "--workers", str(workers),
                   "--multicoil", TEMPLATE, "--csf-fraction", str(CSF),
                   "--suppression", supp, "--csf-jitter", str(jitter), "--voxels", "9",
                   "--sigma", str(SIGMA), "--arms", *ARMS]
            print("#", " ".join(cmd), flush=True)
            out.mkdir(parents=True, exist_ok=True)
            with open(out.with_suffix(".log"), "w") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


# --- analysis ------------------------------------------------------------------


def csf_cells(path: Path = CSF) -> np.ndarray:
    v = np.loadtxt(path, skiprows=1)
    out = np.zeros(N * N)
    out[v[:, 0].astype(int) - 1] = v[:, 1]
    return out.reshape(N, N)


def read(supp: str, jitter: float) -> dict:
    """(arm, replicate) -> {"fwhm": 9x9 Hz, "shift": 9x9 Hz, "sums": {est: fwhm Hz}}."""
    out: dict = {}
    for r in csv.DictReader(open(run_dir(supp, jitter) / "calibration_fits.csv")):
        if r["metabolite"] != "NAA":
            continue
        key = (r["arm"], int(r["replicate"]))
        d = out.setdefault(key, {"fwhm": np.full((N, N), np.nan),
                                 "shift": np.full((N, N), np.nan), "sums": {}})
        est = r["estimator"]
        if est.startswith("voxel_"):
            dr, dc = int(est[7:9]), int(est[10:12])
            d["fwhm"][4 + dr, 4 + dc] = float(r["fwhm_ppm"]) * HZPPM
            d["shift"][4 + dr, 4 + dc] = float(r["shift_ppm"]) * HZPPM
        else:
            d["sums"][est] = float(r["fwhm_ppm"]) * HZPPM
    return out


def lag1(m: np.ndarray, axis: int) -> float:
    a = m - np.nanmean(m)
    x, y = (a[1:], a[:-1]) if axis == 0 else (a[:, 1:], a[:, :-1])
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def n_eff_autocorr(m: np.ndarray) -> float:
    """N x (1-rx)/(1+rx) x (1-ry)/(1+ry): the change map's own correlation."""
    n = np.isfinite(m).sum()
    rx, ry = (min(max(lag1(m, a), 0.0), 0.95) for a in (0, 1))
    return float(n * (1 - rx) / (1 + rx) * (1 - ry) / (1 + ry))


def troy_style_p(delta: np.ndarray) -> float:
    """One-session test, as troy was analysed: mean change, SE from N_eff."""
    d = delta[np.isfinite(delta)]
    ne = n_eff_autocorr(delta)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(ne))
    return float(2 * stats.t.sf(abs(t), max(ne - 1, 1)))


def analyse() -> None:
    csf = csf_cells()
    moving = csf_cells(MOTION_MAP)
    groups = {"all": np.ones_like(csf, bool), "CSF<0.05": csf < 0.05, "CSF>0.2": csf > 0.2,
              "moving": moving > 0.5, "static": moving < 0.05}
    print(f"CSF map: mean {csf.mean():.2f}; {groups['CSF>0.2'].sum()} sub-voxels > 0.2, "
          f"{groups['CSF<0.05'].sum()} < 0.05.  Paired by draw ({DRAWS}); SE across draws.")
    deltas = {}
    for jitter in (*JITTERS, *MOTION):
        try:
            a, b = read("default", jitter), read("csf_null", jitter)
        except FileNotFoundError:
            continue
        label = (f"tissue motion '{jitter}' (global/deep/CSF {MOTION[jitter]} rad)"
                 if isinstance(jitter, str) else f"pulsation jitter {jitter:g} rad")
        print(f"\n=== {label}: per-voxel NAA FWHM, CSF-null minus default (Hz)")
        arms = MOTION_ARMS if isinstance(jitter, str) else ARMS
        for arm in arms:
            reps = sorted(r for (x, r) in a if x == arm and r >= 0 and (arm, r) in b)
            if not reps:
                continue
            dmaps = np.array([b[(arm, r)]["fwhm"] - a[(arm, r)]["fwhm"] for r in reps])
            deltas[(jitter, arm)] = dmaps
            clean = b.get((arm, -1), {}).get("fwhm")
            clean_d = clean - a[(arm, -1)]["fwhm"] if clean is not None else None
            cells = []
            for g, sel in groups.items():
                per_draw = np.nanmean(dmaps[:, sel], axis=1)
                cells.append(f"{g} {per_draw.mean():+.2f}±{per_draw.std(ddof=1) / np.sqrt(len(reps)):.2f}")
            slopes = np.array([stats.linregress(csf[np.isfinite(m)], m[np.isfinite(m)]).slope
                               for m in dmaps])
            ps = np.array([troy_style_p(m) for m in dmaps])
            base = np.nanmean([a[(arm, r)]["fwhm"] for r in reps])
            print(f"  {arm:18s} {'  '.join(cells)}  slope {slopes.mean():+.2f}±"
                  f"{slopes.std(ddof=1) / np.sqrt(len(reps)):.2f} Hz/CSF  "
                  f"troy-style p<0.05 in {np.mean(ps < 0.05):.0%} of draws  "
                  f"(default {base:.2f} Hz"
                  + (f"; noiseless all {np.nanmean(clean_d):+.2f}, CSF>0.2 "
                     f"{np.nanmean(clean_d[groups['CSF>0.2']]):+.2f}" if clean_d is not None else "")
                  + ")")
        print("  shift SD across CSF>0.2 voxels (Hz), default -> null:")
        for arm in arms:
            reps = sorted(r for (x, r) in a if x == arm and r >= 0 and (arm, r) in b)
            if not reps:
                continue
            sd = [np.nanstd(d[(arm, r)]["shift"][groups["CSF>0.2"]]) for d in (a, b) for r in reps]
            print(f"    {arm:18s} {np.mean(sd[:len(reps)]):.2f} -> {np.mean(sd[len(reps):]):.2f}")
        print("  regional sums, NAA FWHM (Hz) default -> null:")
        for arm in arms:
            reps = sorted(r for (x, r) in a if x == arm and r >= 0 and (arm, r) in b)
            if reps:
                cells = [f"{e} {np.mean([a[(arm, r)]['sums'][e] for r in reps]):.2f}->"
                         f"{np.mean([b[(arm, r)]['sums'][e] for r in reps]):.2f}"
                         for e in ("sum3x3", "sum5x5", "sum7x7")]
                print(f"    {arm:18s} " + "  ".join(cells))
    print("\n=== interactions (variant minus mc_default) of the CSF-null change, Hz, SE across draws")
    for jitter in (*JITTERS, *MOTION):
        for arm in ("mc_none", "mc_kirchner_water", "mc_ecc64", "mc_ecc64_smooth"):
            if (jitter, arm) not in deltas or (jitter, "mc_default") not in deltas:
                continue
            dd = deltas[(jitter, arm)] - deltas[(jitter, "mc_default")]
            cells = []
            for g, sel in groups.items():
                pd = np.nanmean(dd[:, sel], axis=1)
                cells.append(f"{g} {pd.mean():+.2f}±{pd.std(ddof=1) / np.sqrt(len(pd)):.2f}")
            print(f"  {_tag(jitter):10s} {arm:18s} " + "  ".join(cells))
    print("\n=== calibration / bias per run (per-voxel family, vs mc_none), Glu / MYO / NAA+NAAG")
    for jitter in (*JITTERS, *MOTION):
        for supp in SUPPRESSIONS:
            path = run_dir(supp, jitter) / "calibration_summary.csv"
            if not path.exists():
                continue
            rows = list(csv.DictReader(open(path)))
            for arm in dict.fromkeys(r["arm"] for r in rows):
                sel = {r["metabolite"]: r for r in rows if r["arm"] == arm and r["estimator"] == "voxel"}
                if not sel:
                    continue
                cells = [f"{m} cal {float(sel[m]['calibration_vs_none']):.2f} "
                         f"SD/tCr {float(sel[m]['empirical_sd_tcr']):.4f} "
                         f"bias {float(sel[m]['bias_vs_truth_pct']):+.1f}%"
                         for m in ("Glu", "MYO", "NAA+NAAG") if m in sel]
                print(f"  {_tag(jitter):10s} {supp:8s} {arm:18s} " + "  |  ".join(cells))


def _tag(jitter) -> str:
    return f"motion {jitter}" if isinstance(jitter, str) else f"jitter {jitter:g}"


if __name__ == "__main__":
    {"run": run, "run_motion": run_motion, "analyse": analyse}[
        sys.argv[1] if len(sys.argv) > 1 else "analyse"]()
