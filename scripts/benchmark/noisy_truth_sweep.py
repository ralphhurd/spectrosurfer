"""Noisy, paired truth sweep: does a real change in one metabolite leak into others under noise?

One metabolite (``--metabolite``, default Gln) is scaled by each factor in the GM and WM truths
of sim_cortical series 9; every draw d adds the SAME coil noise (seed SEED0 + d, the series'
own noise level) at every factor, so the draw-to-draw noise cancels in the paired difference
between factors. Each P-file goes through the recon arms, and each regional spectrum is fitted
with the pipeline's default control (LCModel's built-in ratio priors, GSSG omitted since
0.11.4) and again with every prior off (NRATIO=0). The question (RH, 2026-12-09) is whether the
built-in GSH/Gln+GSH = .286 +- .126 prior carries a Gln change into GSH once noise makes LCModel
lean on it; the noise-free sweep (gsh_truth_sweep.py --metabolite Gln) found no leak.

    uv run --extra imaging python scripts/benchmark/noisy_truth_sweep.py \\
        [--metabolite Gln] [--factors 0.5,1.5] [--draws 25] [--arms ss_default,ss_matched]

Appends to <recon_benchmark>/<met>_noisy_sweep/long.csv (factor, draw, arm, region, priors,
metabolite, ratio to tCr, LCModel %SD); resumable. Regional RAW + CONTROL are kept.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recon_benchmark as rb  # noqa: E402
import recon_benchmark_draws as rd  # noqa: E402
from mrsi_pipeline.imaging.pfile import read_mrsi_geometry  # noqa: E402
from mrsi_pipeline.recon.cli import _default_basis  # noqa: E402
from mrsi_pipeline.sim.basis import read_basis  # noqa: E402
from mrsi_pipeline.synthetic import study as st  # noqa: E402
from mrsi_pipeline.synthetic.labels import classify  # noqa: E402
from mrsi_pipeline.synthetic.mrsi import SessionSpec, fine_points, session_kspace, to_ground_truth  # noqa: E402

LCM = Path.home() / "LCModel/LCModel"
REGIONS = ("acc", "wm75", "rmidfront", "supfront")
METS = ("GSH", "GABA", "Gln", "Glu", "Glu+Gln", "NAA+NAAG", "Gly+MYO", "GPC+Pch")


def read(csvf) -> dict:
    r = list(csv.reader(open(csvf)))
    h = [x.strip() for x in r[0]]
    v = r[1]
    cr = float(v[h.index("Cre+PCr")])
    return {m: (float(v[h.index(m)]) / cr, float(v[h.index(m + " %SD")])) for m in METS}


def kspace(met: str, factor: float):
    man = json.loads((rb.SIMS / "truth/sim_cortical/sim_cortical_9_session_manifest.json").read_text())
    spec = SessionSpec(**man["spec"])
    tpl = rd.template()
    truths = st.load_truth_set(man.get("truth_set", "cortical"))
    labels, lab_aff, mask = st._labels_and_mask()
    fr = rd.tissue_fractions(classify(labels, mask), np.load(st.PLACEMENT) @ lab_aff,
                             fine_points(read_mrsi_geometry(tpl), spec.oversample, spec))
    sc = lambda t: replace(t, mM={**t.mM, met: t.mM[met] * factor})  # noqa: E731
    k0, _ = session_kspace(tpl, to_ground_truth(sc(truths["gm"]), spec.background_scale),
                           to_ground_truth(sc(truths["wm"]), spec.background_scale), fr,
                           replace(spec, sigma_rel=0.0), basis=read_basis(Path(_default_basis()).expanduser()),
                           coil_cache=rd.COILS)
    return k0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metabolite", default="Gln")
    ap.add_argument("--factors", default="0.5,1.5")
    ap.add_argument("--draws", type=int, default=25)
    ap.add_argument("--arms", default="ss_default,ss_matched")
    a = ap.parse_args()
    met, arms = a.metabolite, a.arms.split(",")
    factors = [float(x) for x in a.factors.split(",")]
    out = rb.OUT / f"{met.lower()}_noisy_sweep"
    out.mkdir(parents=True, exist_ok=True)
    # the series' own noise level and coil covariance (from the unscaled truth)
    _k, sigma, _seed, chol, tpl, kw, desc = rd.noise_free(9)
    res = out / "long.csv"
    done = set()
    if res.exists():
        done = {(float(r["factor"]), r["draw"], r["arm"]) for r in csv.DictReader(open(res))}
    fh = open(res, "a", newline="")
    w = csv.writer(fh)
    if not done:
        w.writerow(["factor", "draw", "arm", "region", "priors", "metabolite", "ratio", "pct_sd"])
    for f in factors:
        k0 = kspace(met, f)
        tag = f"{met.lower()}{int(round(f * 100)):03d}"
        for arm in arms:
            root = out / arm
            (root / "_spant").mkdir(parents=True, exist_ok=True)
        for d in range(1, a.draws + 1):
            scan = f"sim_cortical_9_{tag}_d{d:02d}"
            todo = [arm for arm in arms if (f, scan, arm) not in done]
            if not todo:
                continue
            pf = rd.write_session_pfile(tpl, out / "_pfiles" / scan / "P00009.7",
                                        k0 + rd.coil_noise(k0.shape, chol, sigma, rd.SEED0 + d),
                                        **{**kw, "description": desc})

            def one(arm):
                root = out / arm
                for p in (rb.OUT / arm).glob("sim_cortical_9_percentages_*.txt"):
                    shutil.copy2(p, root / p.name.replace("sim_cortical_9_", f"{scan}_"))
                for p in (rb.OUT / arm).glob("sim_cortical_svs*"):
                    if not (root / p.name).exists():
                        (shutil.copytree if p.is_dir() else shutil.copy2)(p, root / p.name)
                rb.fit_pfile(arm, pf, scan, root, out / f"{arm}.log")
                reg = root / f"{scan}_regions"
                rows = []
                for region in REGIONS:
                    ctl = reg / f"{scan}_{region}.CONTROL"
                    for m, (r, sd) in read(ctl.with_suffix(".csv")).items():
                        rows.append([f, scan, arm, region, "on", m, r, sd])
                    off = reg / f"{scan}_{region}_off"
                    txt = ctl.read_text()
                    for k in ("PS", "TAB", "CSV"):
                        txt = re.sub(rf"^ FIL{k}=.*$", f" FIL{k}='{off}.{k.lower()}'", txt, flags=re.M)
                    Path(f"{off}.CONTROL").write_text(txt.replace(" DKNTMN=", " NRATIO=0\n DKNTMN=", 1))
                    with open(f"{off}.CONTROL") as cf:
                        subprocess.run([str(LCM)], stdin=cf, capture_output=True, check=True)
                    for m, (r, sd) in read(f"{off}.csv").items():
                        rows.append([f, scan, arm, region, "off", m, r, sd])
                shutil.rmtree(root / f"{scan}_fits", ignore_errors=True)
                for p in reg.glob("*"):
                    if p.suffix.lower() in (".ps", ".pdf", ".png"):
                        p.unlink()
                return rows
            with ThreadPoolExecutor(len(todo)) as pool:
                for rows in pool.map(one, todo):
                    w.writerows(rows)
            fh.flush()
            shutil.rmtree(pf.parent)
            print(f"{scan} done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
