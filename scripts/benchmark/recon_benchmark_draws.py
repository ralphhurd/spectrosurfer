"""Recon benchmark, round 2: noise repeats -- is each recon's reported %SD honest?

One condition (RH, 2026-12-06): sim_cortical series 9 (0.029 ppm, S/N x1/2, ACC S/N ~35),
50 noise draws through all five arms of recon_benchmark.py, same downstream chain.

Draws: the series' noise-free 32-coil k-space is rebuilt once from its session manifest
(``synthetic.mrsi.session_kspace`` with sigma_rel 0: same anatomy, shim, eddy and coil
seeds), and each draw adds ``coil_noise`` with its own seed at the manifest's sigma
(``reference * sigma_rel``). Check first: the manifest's own seed must reproduce the
existing series-9 P-file's data block byte for byte.

Per draw: write the P-file, fit it through every arm, keep the regional tables only
(``<scan>_regional_results_all.csv``, ``<scan>_regions/<scan>_regions.csv`` and the
regional .tab), delete the P-file, per-voxel fits and spant grid. Tissue fractions are
the series' own (identical geometry), copied per draw scan id from the round-1 roots.

Scores (``draws_summary.csv``), per arm, region, metabolite, in ratio-to-tCr units:
mean estimate, bias vs truth (round-1 truth for series 9), empirical SD across draws,
mean reported SD (ratio x %SD / 100), and calibration = reported / empirical.

    uv run --extra imaging python scripts/benchmark/recon_benchmark_draws.py [--draws 50]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synthetic"))
import recon_benchmark as rb  # noqa: E402
from build_mrsi_sims import COILS, template  # noqa: E402

from mrsi_pipeline.imaging.pfile import read_mrsi_geometry  # noqa: E402
from mrsi_pipeline.recon.cli import _default_basis  # noqa: E402
from mrsi_pipeline.sim.basis import read_basis  # noqa: E402
from mrsi_pipeline.sim.multicoil import coil_model, coil_noise  # noqa: E402
from mrsi_pipeline.synthetic import study as st  # noqa: E402
from mrsi_pipeline.synthetic.labels import classify  # noqa: E402
from mrsi_pipeline.synthetic.mrsi import (SessionSpec, fine_points, session_kspace,  # noqa: E402
                                          tissue_fractions, to_ground_truth,
                                          write_session_pfile)

SERIES = 9
OUT = rb.OUT / "draws"
SEED0 = 1000
METS = ("NAA+NAAG", "GPC+Pch", "Gly+MYO", "MYO", "Glu", "Gln", "Glu+Gln", "GABA", "GSH", "Cre+PCr")
REGIONS = ("acc", "wm75", "rmidfront", "supfront")


def noise_free(series: int):
    """(k0, sigma, seed, chol, write kwargs) for one sim series, from its manifest."""
    man = json.loads((rb.SIMS / "truth" / "sim_cortical" /
                      f"sim_cortical_{series}_session_manifest.json").read_text())
    spec = SessionSpec(**man["spec"])
    tpl = template()
    truths = st.load_truth_set(man.get("truth_set", "cortical"))
    labels, lab_aff, mask = st._labels_and_mask()
    move = np.load(st.PLACEMENT)
    fractions = tissue_fractions(classify(labels, mask), move @ lab_aff,
                                 fine_points(read_mrsi_geometry(tpl), spec.oversample, spec))
    basis = read_basis(Path(_default_basis()).expanduser())
    k0, meta = session_kspace(tpl, to_ground_truth(truths["gm"], spec.background_scale),
                              to_ground_truth(truths["wm"], spec.background_scale), fractions,
                              replace(spec, sigma_rel=0.0), basis=basis, coil_cache=COILS)
    coils = coil_model(tpl, cache=COILS)
    sigma = meta["reference"] * spec.sigma_rel
    if not np.isclose(meta["reference"], man["reference"], rtol=1e-9):
        raise RuntimeError(f"noise reference {meta['reference']} != manifest {man['reference']}")
    from mrsi_pipeline.synthetic.header import template_header
    _, hdr = template_header(rb.pfile(series))
    desc = bytes(hdr.rhs_se_desc).split(b"\0")[0].decode()
    kw = dict(exam=9901, series=series, date="20260101", time=f"{(9 + series) % 24:02d}0000",
              description=None)
    return k0, sigma, spec.seed, coils.chol, tpl, kw, desc


def _data_sha(path: Path) -> str:
    from mrsi_pipeline.synthetic.header import template_header
    raw, _ = template_header(path)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        fh.seek(len(raw))
        while c := fh.read(1 << 22):
            h.update(c)
    return h.hexdigest()


def write_draw(k0, sigma, seed, chol, tpl, kw, desc, out: Path) -> Path:
    k = k0 + coil_noise(k0.shape, chol, sigma, seed)
    return write_session_pfile(tpl, out, k, **{**kw, "description": desc})


def prune(root: Path, scan: str) -> None:
    shutil.rmtree(root / f"{scan}_fits", ignore_errors=True)
    for f in (root / "_spant").glob(f"*{scan}*.nii.gz"):
        f.unlink()
    reg = root / f"{scan}_regions"
    for f in reg.glob("*"):
        if f.suffix.lower() in (".ps", ".pdf", ".png", ".raw", ".control", ".h2o"):
            f.unlink()


def seed_root(arm: str, root: Path, scans: list[str]) -> None:
    """Tissue fractions for each draw scan id (the series' own, identical geometry)."""
    src = rb.OUT / arm
    for f in src.glob(f"sim_cortical_{SERIES}_percentages_*.txt"):
        for scan in scans:
            dst = root / f.name.replace(f"sim_cortical_{SERIES}_", f"{scan}_")
            if not dst.exists():
                shutil.copy2(f, dst)
    for f in src.glob("sim_cortical_svs*"):
        dst = root / f.name
        if not dst.exists():
            (shutil.copytree if f.is_dir() else shutil.copy2)(f, dst)


def summarise() -> pd.DataFrame:
    truth = pd.read_csv(rb.OUT / "scores.csv")
    truth = truth[truth.session == f"sim_cortical_{SERIES}"]
    rows = []
    for arm in rb.ARMS:
        for f in sorted((OUT / arm).glob(f"sim_cortical_{SERIES}_d*_regional_results_all.csv")):
            d = pd.read_csv(f)
            d = d[d.structure.isin(REGIONS) & d.metabolite.isin(METS)]
            d = d.assign(arm=arm, draw=f.name.split("_d")[1].split("_")[0])
            rows.append(d[["arm", "draw", "structure", "metabolite", "ratio_af", "crlb_af",
                           "snr_af", "fwhm_af"]])
    a = pd.concat(rows)
    a["reported_sd"] = a.ratio_af * a.crlb_af / 100.0
    a.to_csv(OUT / "draws_long.csv", index=False)
    g = a.groupby(["arm", "structure", "metabolite"])
    s = g.agg(n=("ratio_af", "size"), mean_ratio=("ratio_af", "mean"),
              empirical_sd=("ratio_af", "std"), reported_sd=("reported_sd", "mean"),
              snr=("snr_af", "mean"), fwhm=("fwhm_af", "mean")).reset_index()
    s["calibration"] = s.reported_sd / s.empirical_sd
    t = truth.rename(columns={"roi": "structure"})[["arm", "structure", "metabolite", "truth_ratio"]]
    s = s.merge(t, on=["arm", "structure", "metabolite"], how="left")
    s["bias_ratio"] = s.mean_ratio - s.truth_ratio
    s.to_csv(OUT / "draws_summary.csv", index=False)
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=3, help="arms fitted at once per draw")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--skip-arms", nargs="*", default=[], metavar="ARM",
                    help="leave these arms out of this run (e.g. orchestra_* while cnivoxel is unreachable)")
    a = ap.parse_args()
    arms = [arm for arm in rb.ARMS if arm not in a.skip_arms]
    if a.summary_only:
        print(summarise().round(4).to_string(index=False))
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    k0, sigma, seed, chol, tpl, kw, desc = noise_free(SERIES)

    # the manifest's own seed must give the existing P-file's data exactly
    check = write_draw(k0, sigma, seed, chol, tpl, kw, desc, OUT / "_check" / f"P{SERIES:05d}.7")
    if _data_sha(check) != _data_sha(rb.pfile(SERIES)):
        raise RuntimeError("rebuilt series data differs from the sim P-file: draws not comparable")
    shutil.rmtree(check.parent)
    print("noise-free rebuild reproduces the sim P-file exactly", flush=True)

    scans = [f"sim_cortical_{SERIES}_d{d:02d}" for d in range(1, a.draws + 1)]
    for arm in rb.ARMS:
        (OUT / arm / "_spant").mkdir(parents=True, exist_ok=True)
        seed_root(arm, OUT / arm, scans)
    for d, scan in enumerate(scans, 1):
        if all((OUT / arm / f"{scan}_regional_results_all.csv").exists() for arm in arms):
            continue
        pf = write_draw(k0, sigma, SEED0 + d, chol, tpl, kw, desc,
                        OUT / "_pfiles" / scan / f"P{SERIES:05d}.7")

        def one(arm):
            root = OUT / arm
            if not (root / f"{scan}_regional_results_all.csv").exists():
                rb.fit_pfile(arm, pf, scan, root, OUT / f"{arm}.log")
            prune(root, scan)
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(one, arms))
        shutil.rmtree(pf.parent)
        for f in (OUT / "_orchestra").glob(f"orchestra_{scan}.*"):   # shared by both arms
            f.unlink()
        print(f"{scan}: done", flush=True)
    print(summarise().round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
