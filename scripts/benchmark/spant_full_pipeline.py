"""The full spant pipeline: spant's recon AND spant's fitter (ABfit), on the round-2 draws.

The recon benchmark (recon_benchmark*.py) varies only the recon and fits every arm with
our LCModel chain. This adds the other half (RH, 2026-12-07): spant's own recon
(``spant_default``: read_mrs + comb_coils, plain 16x16 FFT) fitted by spant's own fitter,
ABfit, with our basis (+ spant's simulated MM/lipids; ``spant_full_fit.R``). spant has no
segmentation or regional layer, so two ways to get a region, both with OUR voxel set and
weights (the spant_default arm's ``<scan>_regions/<scan>_<roi>_weights.csv``: same
tissue-fraction gate and Cre+PCr CRLB gate):

    abfit_fit_of_avg   our regional sum (``combine_regions``' phase alignment and
                       tissue weights) fitted once by ABfit
    abfit_avg_of_fits  every voxel fitted by ABfit, ratios to tCr averaged with the
                       weights (how a spant user would do it)

with the LCModel counterparts on the same spant recon for reference:

    spant_default      LCModel on the regional sum (= the recon benchmark's arm)
    lcm_avg_of_fits    LCModel per voxel, averaged (its estimator_comparison.csv)

Truth: fit-of-avg arms against the regional truth (ratio of means, the region's own
GM/WM mix, as mrsi-synth-score); avg-of-fits arms against the weighted mean of the
per-voxel truths (mean of ratios) -- the two estimators target different quantities.
Reported SD of a ratio = ratio x the metabolite's relative SD (as the LCModel arms);
for avg-of-fits, sqrt(sum w^2 sd^2) / sum w (voxels independent: 16x16, f = 1).

Draws are rebuilt from their seeds (recon_benchmark_draws.py: SEED0 + d), so each is the
spant grid the spant_default arm fitted; the first draw is checked against that arm's
regional RAW.

``--recon zf``: the same on spant's Hamming + zero-fill (32x32) recon (the spant_zf arm's
grids and weights), regional sums only -> abfit_fit_of_avg_zf, lcm_avg_of_fits_zf, in
recon_benchmark/draws/full_spant_zf/ (RH 2026-12-07: hybrid ABfit with Hamming and zf).

    uv run --extra imaging python scripts/benchmark/spant_full_pipeline.py [--draws 50] [--cores 6] [--recon zf]

Writes recon_benchmark/draws/full_spant/ (spectra, ABfit tables, full_spant_summary.csv).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recon_benchmark as rb  # noqa: E402
import recon_benchmark_draws as rbd  # noqa: E402

from mrsi_pipeline.io.nifti_mrs import read_mrsi, write_svs  # noqa: E402
from mrsi_pipeline.lcmodel.raw import write_raw  # noqa: E402
from mrsi_pipeline.lcmodel.regional import align_phase  # noqa: E402
from mrsi_pipeline.recon.nifti_grid import reconstruct_nifti_grid  # noqa: E402
from mrsi_pipeline.synthetic.score import roi_truth  # noqa: E402

HERE = Path(__file__).resolve().parent
#: spant recon arm ("default": 16x16 plain FFT; "zf": Hamming + zero-fill to 32), set by --recon
RECON, GRID = "default", 16
SRC = rbd.OUT / "spant_default"              # the arm whose spant grids these are
OUT = rbd.OUT / "full_spant"
SUFFIX = ""                                  # arm-name suffix: "" for default, "_zf" for zf
REGIONS = rbd.REGIONS
#: our metabolite (sum) -> basis names as spant writes them in res_tab
SUMS = {"NAA+NAAG": ["NAA", "NAAG"], "GPC+Pch": ["GPC", "Pch"], "Gly+MYO": ["Gly", "MYO"],
        "MYO": ["MYO"], "Glu": ["Glu"], "Gln": ["Gln"], "Glu+Gln": ["Glu", "Gln"],
        "GABA": ["GABA"], "GSH": ["GSH"], "Cre+PCr": ["Cre", "PCr"]}
#: spant's own combined columns (their .sd from the fit's covariance), where it has one
SPANT_SUM = {"NAA+NAAG": "tNAA", "GPC+Pch": "tCho", "Glu+Gln": "Glx"}


def weights(scan: str) -> dict[str, pd.DataFrame]:
    out = {}
    for roi in REGIONS:
        w = pd.read_csv(SRC / f"{scan}_regions" / f"{scan}_{roi}_weights.csv")
        out[roi] = w[w.included.astype(str) == "True"][["mask_value", "weight"]]
    return out


def build(d: int, k0, sigma, chol, tpl, kw, desc) -> None:
    """One draw: spant's grid -> voxel spectra + regional sums, as NIfTI-MRS for ABfit."""
    scan = f"sim_cortical_{rbd.SERIES}_d{d:02d}"
    if (OUT / f"{scan}_reg.nii.gz").exists():
        return
    pf = rbd.write_draw(k0, sigma, rbd.SEED0 + d, chol, tpl, kw, desc,
                        OUT / "_pfiles" / scan / f"P{rbd.SERIES:05d}.7")
    work = OUT / "_spant" / scan
    work.mkdir(parents=True, exist_ok=True)
    nii, _ = rb.spant_grid(pf, scan, RECON, GRID, work)
    rec = reconstruct_nifti_grid(nii, zerofill=GRID)
    fids = rec.fids()
    sw, hzppm = rec.layout.spectral_width, rec.hzppm or rec.layout.hzppm
    ws = weights(scan)
    vox = sorted({int(m) for w in ws.values() for m in w.mask_value})
    regs = []
    for roi in REGIONS:
        w = ws[roi].weight.to_numpy(float)
        stack, _ = align_phase(fids[ws[roi].mask_value.to_numpy(int) - 1], w, sw=sw, hzppm=hzppm)
        regs.append((stack * w[:, None]).sum(axis=0) / w.sum())
    if d == 1:
        check_against_lcmodel_raw(scan, regs)
    # Back to spant's own amplitude (comb_coils, ~1e-8) for ABfit. spant_grid scaled the
    # volume up to our recon's for LCModel's RAW digits; ABfit's CRLBs (and, slightly, its
    # estimates) depend on the absolute data scale and are only stable at small amplitudes
    # (2026-12-07: d01 acc tNAA rel. SD 0.46 % at x1, 4.3 % at 1e-3, 0.79 % at 1e-9..1e-18).
    scale = float(read_mrsi(nii)[2]["hdr_ext"]["SpectroSurfer_recon"]["scale"])
    kw_nii = dict(dwell_s=1.0 / sw, spectrometer_frequency_mhz=hzppm,
                  echo_time_s=rec.geometry.te_ms / 1000.0, repetition_time_s=rec.geometry.tr_ms / 1000.0)
    if RECON == "default":   # per-voxel ABfit only on the plain grid (spant's native route)
        write_svs(OUT / f"{scan}_vox", fids[np.array(vox) - 1] / scale, **kw_nii)
    write_svs(OUT / f"{scan}_reg", np.array(regs) / scale, **kw_nii)
    (OUT / f"{scan}_index.json").write_text(json.dumps({"vox": vox, "reg": list(REGIONS),
                                                         "scale": scale}))
    shutil.rmtree(pf.parent)
    shutil.rmtree(work)


def check_against_lcmodel_raw(scan: str, regs) -> None:
    """Draw 1: refit through the spant_default arm keeping the regional RAWs; ours must match."""
    root = OUT / "_check"
    if not (root / f"{scan}_regions" / f"{scan}_acc.RAW").exists():
        root.mkdir(parents=True, exist_ok=True)
        for f in SRC.glob(f"{scan}_percentages_*.txt"):
            shutil.copy2(f, root / f.name)
        for f in SRC.glob("sim_cortical_svs*"):
            (shutil.copytree if f.is_dir() else shutil.copy2)(f, root / f.name, **(
                {"dirs_exist_ok": True} if f.is_dir() else {}))
        (root / "_spant").mkdir(exist_ok=True)
        pf = next((OUT / "_pfiles" / scan).glob("P*.7"))
        rb.fit_pfile(f"spant_{RECON}", pf, scan, root, OUT / "check.log")
    for roi, fid in zip(REGIONS, regs):
        ref = (root / f"{scan}_regions" / f"{scan}_{roi}.RAW").read_text()
        mine = write_raw(OUT / "_check" / f"mine_{roi}.RAW", fid, f"{scan}_{roi}").read_text()
        a = np.array(ref.split("$END")[-1].split(), float)
        b = np.array(mine.split("$END")[-1].split(), float)
        err = np.abs(a - b).max() / np.abs(a).max()
        if err > 1e-4:
            raise RuntimeError(f"{roi}: our regional sum differs from the pipeline's RAW ({err:.2e})")
    print("draw 1: regional sums match the pipeline's regional RAWs", flush=True)


def _amp(t: pd.DataFrame, met: str) -> tuple[pd.Series, pd.Series]:
    """Amplitude and SD of one of our metabolites (or sums) from an ABfit res_tab."""
    if met in SPANT_SUM and SPANT_SUM[met] in t and f"{SPANT_SUM[met]}.sd" in t:
        return t[SPANT_SUM[met]], t[f"{SPANT_SUM[met]}.sd"]
    a = sum(t[c] for c in SUMS[met])
    sd = np.sqrt(sum(t[f"{c}.sd"] ** 2 for c in SUMS[met]))     # no covariance: approximate
    return a, sd


def _truths(scan: str, ws, man) -> dict:
    """(roi, met) -> (regional truth, voxel-mean truth)."""
    g = pd.read_csv(SRC / f"{scan}_percentages_gm.txt", sep=r"\s+").set_index("mask_value").iloc[:, 0]
    w = pd.read_csv(SRC / f"{scan}_percentages_wm.txt", sep=r"\s+").set_index("mask_value").iloc[:, 0]
    out = {}
    for roi in REGIONS:
        mv, wt = ws[roi].mask_value.to_numpy(int), ws[roi].weight.to_numpy(float)
        gg, ww = g.loc[mv].to_numpy(), w.loc[mv].to_numpy()
        for met in SUMS:
            reg = roi_truth(man["gm_mM"], man["wm_mM"], (wt * gg).sum() / wt.sum(),
                            (wt * ww).sum() / wt.sum(), met)[0]
            vox = np.array([roi_truth(man["gm_mM"], man["wm_mM"], a, b, met)[0] for a, b in zip(gg, ww)])
            out[roi, met] = (reg, float((wt * vox).sum() / wt.sum()))
    return out


def summarise(draws: int) -> pd.DataFrame:
    man = json.loads((rb.SIMS / "truth" / "sim_cortical" /
                      f"sim_cortical_{rbd.SERIES}_session_manifest.json").read_text())
    rows = []
    for d in range(1, draws + 1):
        scan = f"sim_cortical_{rbd.SERIES}_d{d:02d}"
        idx = json.loads((OUT / f"{scan}_index.json").read_text())
        ws = weights(scan)
        truth = _truths(scan, ws, man)
        reg = pd.read_csv(OUT / f"{scan}_reg_abfit.csv")
        ccr, _ = _amp(reg, "Cre+PCr")
        vox = None
        if (OUT / f"{scan}_vox_abfit.csv").exists():
            vox = pd.read_csv(OUT / f"{scan}_vox_abfit.csv")
            vox.index = idx["vox"]
            vcr, _ = _amp(vox, "Cre+PCr")
        ec = pd.read_csv(SRC / f"{scan}_estimator_comparison.csv").set_index(["structure", "metabolite"])
        for i, roi in enumerate(idx["reg"]):
            mv, wt = ws[roi].mask_value.to_numpy(int), ws[roi].weight.to_numpy(float)
            for met in SUMS:
                t_reg, t_vox = truth[roi, met]
                a, sd = _amp(reg, met)
                r = a.iloc[i] / ccr.iloc[i]
                rows.append(dict(arm="abfit_fit_of_avg" + SUFFIX, draw=d, structure=roi, metabolite=met, ratio=r,
                                 reported_sd=abs(r) * sd.iloc[i] / abs(a.iloc[i]) if a.iloc[i] else np.nan,
                                 snr=reg.SNR.iloc[i], fwhm=reg.tNAA_lw.iloc[i], truth_ratio=t_reg))
                if vox is not None:
                  a, sd = _amp(vox, met)
                  rv = (a / vcr).loc[mv].to_numpy()
                  sdv = (np.abs(a / vcr) * sd / a.abs()).loc[mv].to_numpy()
                  rows.append(dict(arm="abfit_avg_of_fits", draw=d, structure=roi, metabolite=met,
                                   ratio=(wt * rv).sum() / wt.sum(),
                                   reported_sd=np.sqrt((wt ** 2 * sdv ** 2).sum()) / wt.sum(),
                                   snr=vox.SNR.loc[mv].mean(), fwhm=vox.tNAA_lw.loc[mv].mean(), truth_ratio=t_vox))
                if (roi, met) in ec.index:
                    e = ec.loc[(roi, met)]
                    rows.append(dict(arm="lcm_avg_of_fits" + SUFFIX, draw=d, structure=roi, metabolite=met,
                                     ratio=e.ratio_avg_of_fits, reported_sd=e.se_avg_of_fits,
                                     snr=e.snr_avg_of_fits, fwhm=e.fwhm_ppm_avg_of_fits, truth_ratio=t_vox))
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "full_spant_long.csv", index=False)
    g = a.groupby(["arm", "structure", "metabolite"])
    s = g.agg(n=("ratio", "size"), mean_ratio=("ratio", "mean"), empirical_sd=("ratio", "std"),
              reported_sd=("reported_sd", "mean"), snr=("snr", "mean"), fwhm=("fwhm", "mean"),
              truth_ratio=("truth_ratio", "mean")).reset_index()
    s["calibration"] = s.reported_sd / s.empirical_sd
    s["bias_ratio"] = s.mean_ratio - s.truth_ratio
    # the LCModel fit-of-avg arm as the recon benchmark scored it
    base = pd.read_csv(rbd.OUT / "draws_summary.csv")
    base = base[(base.arm == f"spant_{RECON}") & base.metabolite.isin(list(SUMS)) & base.structure.isin(REGIONS)]
    s = pd.concat([base[s.columns], s], ignore_index=True)
    s.to_csv(OUT / "full_spant_summary.csv", index=False)
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--cores", type=int, default=6, help="ABfit files fitted at once")
    ap.add_argument("--jobs", type=int, default=3, help="draws rebuilt at once")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--recon", choices=("default", "zf"), default="default",
                    help="spant recon arm; zf = Hamming + zero-fill 32, regional sums only")
    a = ap.parse_args()
    global RECON, GRID, SRC, OUT, SUFFIX
    if a.recon == "zf":
        RECON, GRID, SUFFIX = "zf", 32, "_zf"
        SRC, OUT = rbd.OUT / "spant_zf", rbd.OUT / "full_spant_zf"
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        k0, sigma, _seed, chol, tpl, kw, desc = rbd.noise_free(rbd.SERIES)
        build(1, k0, sigma, chol, tpl, kw, desc)       # the check runs on draw 1, alone
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(lambda d: build(d, k0, sigma, chol, tpl, kw, desc), range(2, a.draws + 1)))
        print("spectra built", flush=True)
        files = [str(f) for d in range(1, a.draws + 1)
                 for f in (OUT / f"sim_cortical_{rbd.SERIES}_d{d:02d}_reg.nii.gz",
                           OUT / f"sim_cortical_{rbd.SERIES}_d{d:02d}_vox.nii.gz") if f.exists()]
        subprocess.run(["Rscript", str(HERE / "spant_full_fit.R"), str(a.cores), *files], check=True)
    s = summarise(a.draws)
    keep = s.metabolite.isin(["NAA+NAAG", "Glu+Gln", "GSH", "GABA", "Gly+MYO"])
    print(s[keep].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
