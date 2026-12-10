"""Recon benchmark, round 1: SpectroSurfer's recon vs spant's on the sim_cortical P-files.

Everything after the recon is fixed (RH, 2026-12-06): the same LCModel CONTROL and basis,
the phantom's own labels projected by ``mrsi-segment``, the same gates, regional sums and
SVS anchor, scored against the truth by ``mrsi-synth-score``. Only the recon varies:

    ss_default     mrsi-recon defaults (Fermi 75/40, zero-fill 32, smooth post-ZF ECC)
    ss_matched     mrsi-recon --zerofill 16 --no-fermi --no-ecc-zf  (spant's spatial path)
    ss_zf32        mrsi-recon --no-fermi --no-ecc-zf  (zero-fill 32 only)
    ss_fermi_zf32  mrsi-recon --no-ecc-zf  (Fermi + zero-fill 32; the default less post-ZF ECC)
    spant_default  spant read_mrs + comb_coils, plain 16x16 FFT
    spant_gls      spant read_mrs + comb_coils_mrsi_gls
    spant_zf       spant comb_coils + apodise_xy (Hamming) + zf_xy x2 (32x32)
    orchestra_default  GE Orchestra (MATLAB SDK 3.0.3) Spectro.Mcsi spatial recon per channel,
                   our coil combination, 16x16 (no calibration scan in the protocol, so
                   GE's own Accumulate cannot run; stops before its apodizing spectral step)
    orchestra_filter   the same, with Orchestra's spectral filter applied to the FIDs, as its
                   SpectralTransform would (what the GE product path does to the fit)

spant attaches no geometry, so its volume is written as NIfTI-MRS with OUR geometry
(``read_mrsi_geometry`` at its grid size) and fitted with ``mrsi-recon --pfile grid.nii.gz``
-- the import path that applies no further processing (``recon/nifti_grid.py``).
Orchestra runs on cnivoxel (``orchestra_recon.m`` + ``orchestra_combine.py``; the SDK is
GE-licensed and installed only there): the P-file is copied to a private directory, the
combined volume comes back, and it is wrapped the same way.

Orientation and FID convention are found, not assumed: each spant volume is compared, as
complex FIDs per voxel, with our unfiltered recon on the same grid over the 8 flips/
transposes, conjugation and +-1 cell shifts. spant's y index maps to ours as (-y) mod N
with no conjugation (median |corr| 0.9998 on series 8); the driver asserts that mapping
wins for every series and arm, at a correlation floor (0.99 for the unfiltered arms; the
Hamming arm is checked against our unfiltered recon only for the mapping, its PSF differs).

    uv run --extra imaging python scripts/benchmark/recon_benchmark.py [--arms ...] [--series ...]

Writes ~/Desktop/ideal_ref/recon_benchmark/<arm>/ (an output root per arm) and
recon_benchmark/scores.csv. Never writes GUI_output.
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from mrsi_pipeline.io.nifti_mrs import write_mrsi
from mrsi_pipeline.recon.recon import reconstruct

HERE = Path(__file__).resolve().parent
STUDY = Path("~/Desktop/MRS_data/mrsi_sims/sim_cortical").expanduser()
SIMS = STUDY.parent
LABELS = SIMS / "truth" / "sim_cortical" / "labels.nii.gz"
OUT = Path("~/Desktop/ideal_ref/recon_benchmark").expanduser()
BIN = Path(sys.executable).parent
SERIES = (8, 9, 10, 11, 12, 13)
SVS_SERIES = 15
#: arm -> (kind, grid size, extra mrsi-recon flags | spant arm)
ARMS = {
    "ss_default": ("ss", 32, []),
    "ss_matched": ("ss", 16, ["--zerofill", "16", "--no-fermi", "--no-ecc-zf"]),
    # ablation ladder (2026-12-06): zero-fill alone, then + Fermi, then + post-ZF ECC = default
    "ss_zf32": ("ss", 32, ["--no-fermi", "--no-ecc-zf"]),
    "ss_fermi_zf32": ("ss", 32, ["--no-ecc-zf"]),
    # ECC at 64 (2026-12-10, RH): zero-fill to 64, ECC on every fine sub-voxel, Gaussian SRF
    # onto the 32 grid (recon/overdiscrete.py). It needs per-coil ECC (docs/overdiscrete.md),
    # which the default has had off since 10-18, so the default with it on is the control.
    "ss_default_pcon": ("ss", 32, ["--ecc-per-coil"]),
    "ss_ecc64": ("ss", 32, ["--spatial", "kirchner", "--b0-source", "ecc", "--od-ecc-reference", "brick",
                            "--ecc-per-coil"]),
    "ss_ecc64s": ("ss", 32, ["--spatial", "kirchner", "--b0-source", "ecc", "--od-ecc-reference", "smooth",
                             "--ecc-per-coil"]),
    "spant_default": ("spant", 16, "default"),
    "spant_gls": ("spant", 16, "gls"),
    "spant_zf": ("spant", 32, "zf"),
    "orchestra_default": ("orchestra", 16, "default"),
    "orchestra_filter": ("orchestra", 16, "filter"),
}


def pfile(series: int) -> Path:
    return next((STUDY / f"9901_{series}_1_pfile.7").glob("P*.7"))


def run(prog: str, *argv, log: Path) -> None:
    with open(log, "a") as fh:
        fh.write(f"\n$ {prog} {' '.join(map(str, argv))}\n")
        fh.flush()
        r = subprocess.run([str(BIN / prog) if (BIN / prog).exists() else prog, *map(str, argv)],
                           stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"{prog} failed (exit {r.returncode}); see {log}")


# ---- spant volume -> our grid --------------------------------------------------------

def load_spant(stem: Path) -> tuple[np.ndarray, dict]:
    meta = json.loads(stem.with_suffix(".json").read_text())
    a = np.fromfile(stem.with_suffix(".bin"), "<f8")
    v = (a[0::2] + 1j * a[1::2]).reshape(meta["npts"], meta["ny"], meta["nx"]).transpose(2, 1, 0)
    return v, meta                                             # [x, y, pts]


def _corr(ref: np.ndarray, w: np.ndarray) -> float:
    a, b = ref[..., :512].reshape(-1, 512), w[..., :512].reshape(-1, 512)
    num = np.abs((np.conj(a) * b).sum(1))
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30
    keep = np.linalg.norm(a, axis=1) > np.percentile(np.linalg.norm(a, axis=1), 60)
    return float(np.median(num[keep] / den[keep]))


def _transform(v, tr, fx, fy, cj, dx, dy):
    w = v.transpose(1, 0, 2) if tr else v
    if fx:
        w = w[::-1]
    if fy:
        w = w[:, ::-1]
    w = np.roll(w, (dx, dy), (0, 1))
    return np.conj(w) if cj else w


#: spant [x, y] -> our [row, col]: y reversed mod N (flip, then roll by one), no conjugation
MAPPING = (0, 0, 1, 0, 0, 1)


#: Orchestra (after its Orient step) [x, y] -> our [row, col]: a transpose, no conjugation
#: (median |corr| 1.0000 on series 8, runner-up 0.963)
MAPPING_ORCHESTRA = (1, 0, 0, 0, 0, 0)


def to_our_grid(v: np.ndarray, ref: np.ndarray, floor: float | None,
                expected: tuple | None = MAPPING) -> tuple[np.ndarray, float]:
    scores = {k: _corr(ref, _transform(v, *k))
              for k in itertools.product((0, 1), (0, 1), (0, 1), (0, 1), (-1, 0, 1), (-1, 0, 1))}
    best = max(scores, key=scores.get)
    if expected is None:
        raise RuntimeError(f"orientation not fixed yet: best transform {best} ({scores[best]:.4f}); "
                           f"runner-up {sorted(scores.values())[-2]:.4f}")
    if best != expected:
        raise RuntimeError(f"orientation: best transform {best} ({scores[best]:.4f}) is not the "
                           f"expected {expected} ({scores[expected]:.4f})")
    if floor is not None and scores[best] < floor:
        raise RuntimeError(f"orientation: correlation {scores[best]:.4f} below {floor}")
    return np.ascontiguousarray(_transform(v, *expected)), scores[best]


def spant_grid(src: Path, scan: str, arm: str, grid: int, work: Path) -> tuple[Path, float]:
    """spant's recon of P-file ``src`` as a NIfTI-MRS grid with our geometry."""
    stem = work / f"spant_{arm}_{scan}"
    if not stem.with_suffix(".bin").exists():
        subprocess.run(["Rscript", str(HERE / "spant_recon.R"), str(src), arm, str(stem)],
                       check=True, capture_output=True)
    v, meta = load_spant(stem)
    ref = reconstruct(src, zerofill=grid, fermi=False, ecc_zf=None)
    vol, corr = to_our_grid(v, np.asarray(ref.volume), None if arm == "zf" else 0.99)
    # spant's comb_coils normalises to ~1e-8, below the RAW writer's printed digits. One
    # global factor (to our recon's amplitude) changes no ratio and no tCr-anchored mM.
    scale = float(np.abs(np.asarray(ref.volume)[..., 0]).max() / np.abs(vol[..., 0]).max())
    vol = vol * scale
    g = ref.geometry
    nii = work / f"{scan}_spant_{arm}.nii.gz"
    write_mrsi(nii, vol, g, dwell_s=float(meta["dwell_s"]),
               spectrometer_frequency_mhz=ref.hzppm or ref.layout.hzppm,
               echo_time_s=g.te_ms / 1000.0, repetition_time_s=g.tr_ms / 1000.0,
               original_file=Path(src).name, manufacturer="GE",
               user={"SpectroSurfer_recon": ({"tool": f"spant {meta['spant']}", "arm": arm,
                                              "orientation_corr": corr, "scale": scale},
                                             "external recon (recon_benchmark.py)")})
    stem.with_suffix(".bin").unlink()          # the NIfTI holds it; keep disk use flat
    return nii, corr


# ---- Orchestra volume (on cnivoxel) -> our grid ------------------------------------------

ORCH_HOST = "cnivoxel"
ORCH_DIR = "orchestra_bench"                 # under the remote home, mode 700
ORCH_PY = "/opt/spectrosurfer/app/mrsi-lcmodel-pipeline/.venv/bin/python"
_orch_lock = threading.Lock()                # one MATLAB at a time; both arms share a run


def _ssh(*cmd: str) -> str:
    r = subprocess.run(["ssh", "-n", ORCH_HOST, " ".join(cmd)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ssh {ORCH_HOST} {' '.join(cmd)[:120]} failed: {r.stdout[-800:]}{r.stderr[-800:]}")
    return r.stdout


def orchestra_volume(src: Path, scan: str, work: Path) -> tuple[np.ndarray, dict]:
    """Orchestra's per-channel recon of ``src``, combined by our code: [x, y, points].

    Cached in ``<out>/_orchestra`` (``work`` is ``<out>/<arm>/_spant``), so the two
    Orchestra arms share one run per scan."""
    cache = work.parent.parent / "_orchestra"
    cache.mkdir(exist_ok=True)
    npy, js = cache / f"orchestra_{scan}.npy", cache / f"orchestra_{scan}.json"
    with _orch_lock:
        if not npy.exists():
            stem = f"{ORCH_DIR}/{scan}"
            _ssh(f"mkdir -p {ORCH_DIR} && chmod 700 {ORCH_DIR}")
            subprocess.run(["scp", "-q", str(HERE / "orchestra_recon.m"),
                            str(HERE / "orchestra_combine.py"), str(src),
                            f"{ORCH_HOST}:{ORCH_DIR}/"], check=True)
            remote_p = f"{ORCH_DIR}/{scan}.7"
            _ssh(f"mv {ORCH_DIR}/{Path(src).name} {remote_p}")
            try:
                out = _ssh(f"cd {ORCH_DIR} && ORCH_FILE=$HOME/{remote_p} ORCH_OUT=$HOME/{stem} "
                           f"timeout 1800 matlab -batch orchestra_recon 2>&1")
                if "ORCHESTRA_RECON_OK" not in out:
                    raise RuntimeError(f"orchestra_recon.m: {out[-800:]}")
                _ssh(f"cd {ORCH_DIR} && {ORCH_PY} -I orchestra_combine.py $HOME/{stem}")
                subprocess.run(["scp", "-q", f"{ORCH_HOST}:{stem}_combined.npy", str(npy)], check=True)
                subprocess.run(["scp", "-q", f"{ORCH_HOST}:{stem}.json", str(js)], check=True)
            finally:
                _ssh(f"rm -f $HOME/{remote_p} $HOME/{stem}_coils.bin $HOME/{stem}_combined.npy "
                     f"$HOME/{stem}.json")
    return np.load(npy), json.loads(js.read_text())


def orchestra_grid(src: Path, scan: str, arm: str, grid: int, work: Path) -> tuple[Path, float]:
    """Orchestra's recon of P-file ``src`` as a NIfTI-MRS grid with our geometry."""
    v, meta = orchestra_volume(src, scan, work)
    p = meta["params"]
    if arm == "filter":
        filt = np.asarray(meta["spectral_filter"], float)
        if not np.isclose(filt[0], 1.0):
            raise RuntimeError(f"Orchestra spectral filter starts at {filt[0]}, not 1")
        v = v * filt[: v.shape[-1]].astype(np.float32)
    ref = reconstruct(src, zerofill=grid, fermi=False, ecc_zf=None)
    vol, corr = to_our_grid(v, np.asarray(ref.volume), 0.99 if arm == "default" else None,
                            expected=MAPPING_ORCHESTRA)
    # one global factor to our recon's amplitude, as for spant (no ratio or mM changes)
    scale = float(np.abs(np.asarray(ref.volume)[..., 0]).max() / np.abs(vol[..., 0]).max())
    vol = vol * scale
    g = ref.geometry
    if not np.isclose(float(p["spectralBandwidthHz"]), ref.layout.spectral_width):
        raise RuntimeError(f"Orchestra bandwidth {p['spectralBandwidthHz']} != {ref.layout.spectral_width}")
    dwell = 1.0 / float(p["spectralBandwidthHz"])
    nii = work / f"{scan}_orchestra_{arm}.nii.gz"
    write_mrsi(nii, vol, g, dwell_s=dwell,
               spectrometer_frequency_mhz=ref.hzppm or ref.layout.hzppm,
               echo_time_s=g.te_ms / 1000.0, repetition_time_s=g.tr_ms / 1000.0,
               original_file=Path(src).name, manufacturer="GE",
               user={"SpectroSurfer_recon": ({"tool": f"GE Orchestra MATLAB SDK {meta['sdk']}",
                                              "arm": arm, "orientation_corr": corr,
                                              "scale": scale,
                                              "coil_combination": "SpectroSurfer combine_coils"},
                                             "external recon (recon_benchmark.py)")})
    return nii, corr


# ---- one arm ------------------------------------------------------------------------------

def prepare_root(root: Path, grid: int, log: Path) -> None:
    """Segmentation (phantom labels, projected at this grid) and the SVS anchor."""
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "sim_cortical_svs_results.csv").exists():
        run("mrsi-svs", "--data-dir", STUDY, "--out-dir", root, "--series", SVS_SERIES,
            "--labels", LABELS, "--no-figures", log=log)
    for s in SERIES:
        if not (root / f"sim_cortical_{s}_percentages_acc.txt").exists():
            run("mrsi-segment", "--data-dir", STUDY, "--labels", LABELS, "--series", s,
                "--scan-id", f"sim_cortical_{s}",
                "--zerofill", grid, "--out-dir", root, log=log)


def fit_pfile(arm: str, src: Path, scan: str, root: Path, log: Path, workers: int = 4) -> float | None:
    """One P-file through one arm into ``root`` as ``scan``; the spant orientation corr."""
    kind, grid, extra = ARMS[arm]
    if kind == "ss":
        corr, flags = None, list(extra)
    else:
        make = spant_grid if kind == "spant" else orchestra_grid
        src, corr = make(src, scan, extra, grid, root / "_spant")
        flags = ["--zerofill", str(grid), "--no-ecc-zf"]
    run("mrsi-recon", "--data-dir", STUDY, "--pfile", src, "--scan-id", scan,
        "--out-dir", root, "--workers", str(workers), "--no-spectra-png", *flags, log=log)
    return corr


def fit_series(arm: str, series: int, root: Path, log: Path) -> dict:
    corr = fit_pfile(arm, pfile(series), f"sim_cortical_{series}", root, log)
    return dict(arm=arm, series=series, orientation_corr=corr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--series", nargs="+", type=int, default=list(SERIES))
    ap.add_argument("--jobs", type=int, default=3, help="series fitted at once")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm in a.arms:
        root = OUT / arm
        log = OUT / f"{arm}.log"
        (root / "_spant").mkdir(parents=True, exist_ok=True)
        prepare_root(root, ARMS[arm][1], log)
        with ThreadPoolExecutor(a.jobs) as pool:
            rows += list(pool.map(lambda s: fit_series(arm, s, root, log), a.series))
        run("mrsi-synth-score", SIMS, root, log=log)
        print(f"{arm}: done", flush=True)
    new = pd.DataFrame(rows)
    f = OUT / "orientation.csv"
    if f.exists():                        # keep the arms this run did not touch
        old = pd.read_csv(f)
        new = pd.concat([old[~old.arm.isin(new.arm)], new], ignore_index=True)
    new.to_csv(f, index=False)
    collect()
    return 0


def collect() -> None:
    """scores.csv: every arm's synthetic_score.csv, with its regional S/N, FWHM, N_ind."""
    parts = []
    for arm in ARMS:
        root = OUT / arm
        f = root / "synthetic_score.csv"
        if not f.exists():
            continue
        sc = pd.read_csv(f)
        sc.insert(0, "arm", arm)
        q = []
        for s in SERIES:
            reg = root / f"sim_cortical_{s}_regions" / f"sim_cortical_{s}_regions.csv"
            if reg.exists():
                r = pd.read_csv(reg)
                r["series"] = s
                q.append(r[["series", "region", "snr", "fwhm_ppm", "n_voxels", "effective_voxels"]])
        parts.append((sc, pd.concat(q) if q else None))
    if parts:
        pd.concat([p for p, _ in parts]).to_csv(OUT / "scores.csv", index=False)
        pd.concat([q.assign(arm=arm) for (sc, q), arm in zip(parts, [a for a in ARMS if (OUT / a / "synthetic_score.csv").exists()]) if q is not None]
                  ).to_csv(OUT / "quality.csv", index=False)


if __name__ == "__main__":
    raise SystemExit(main())
