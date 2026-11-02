"""Wall-clock speed: SpectroSurfer vs Osprey-MRSI on one in vivo MRSI study (RH, 2026-11-02).

Both tools get the same cores (``--workers``, 10 by default) and both include
segmentation. Stages:

* **SpectroSurfer**
  * segmentation: ``mrsi-segment --resegment`` (FastSurfer from the raw T1 DICOM,
    then projection onto the grid);
  * recon: ``mrsi-recon`` from the P-file to the reconstructed grid;
  * per-voxel fits;
  * regional fits + tables + figures.

  The recon stages are split by the arrival time of the recon log lines
  (``# recon:`` / ``# fitted``).
* **Osprey-MRSI** (``osprey_speed.m``), one or both inputs (``--osprey-input``):
  * ``ours``: our NIfTI-MRS box export (SpectroSurfer's recon);
  * ``spec2nii``: the P-file converted by ``spec2nii ge`` (timed): bare spatial FFT,
    coils uncombined (Osprey combines them), the whole acquired grid fitted. This is a
    GE user's own path into Osprey; spec2nii accepts only psd probe-p / probe-sl /
    slaser_cni / presscsi, and its CSI affine is wrong (testcsi35: 180 mm voxels, the
    grid transposed and flipped relative to the P-file geometry).
  * job, load, coreg, SPM seg of the T1 NIfTI, process (its "recon" for an already
    reconstructed grid: Osprey reads no GE MRSI P-file), in OspreyMRSI's order;
  * gLCM fit over the segmentation's brain mask (Osprey's default);
  * quantify, overview (atlas analysis) and HTML report;
  * MATLAB start-up (outer wall minus the timed stages).

Untimed preparation: the NIfTI-MRS box export Osprey reads (our recon,
``--nifti-only``) and the T1 as NIfTI (FastSurfer's input copy).

    uv run --extra imaging python scripts/benchmark/speed_benchmark.py \\
        --data-dir ~/Desktop/MRS_data/testcsi_test --pfile .../P88064.7 --scan-id testcsi53

Writes ``speed_timings.json`` and ``speed_timings.csv`` in --out. The outputs are
subject data: keep --out outside git.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATLAB = "/Applications/MATLAB_R2026b.app/bin/matlab"


def run_timed(cmd, log: Path, env=None, stdin=None) -> tuple[float, list[tuple[float, str]]]:
    """Run ``cmd``; return the wall time and each output line with its arrival time (s from start)."""
    t0 = time.perf_counter()
    lines = []
    with open(log, "w") as fh, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                                env=env, stdin=stdin, bufsize=1) as p:
        for line in p.stdout:
            lines.append((time.perf_counter() - t0, line.rstrip("\n")))
            fh.write(line)
        rc = p.wait()
    wall = time.perf_counter() - t0
    if rc != 0:
        raise SystemExit(f"{cmd[0]} failed (rc {rc}); see {log}")
    return wall, lines


def first_at(lines, prefix) -> float | None:
    return next((t for t, s in lines if s.startswith(prefix)), None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--pfile", type=Path, required=True)
    ap.add_argument("--scan-id", required=True)
    ap.add_argument("--t1-nii", type=Path, help="T1 NIfTI for Osprey (default: <GUI_output>/<scan>_seg/<scan>_T1.nii.gz)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("~/Desktop/benchmark_speed"))
    ap.add_argument("--osprey-root", type=Path, default=Path("~/Desktop/osprey-mrsi"))
    ap.add_argument("--skip", choices=("spectrosurfer", "osprey"), action="append", default=[])
    ap.add_argument("--osprey-input", choices=("ours", "spec2nii"), nargs="+", default=["ours"])
    a = ap.parse_args()
    scan, w = a.scan_id, a.workers
    out = a.out.expanduser() / scan
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **{k: str(w) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")})
    res = json.loads((out / "speed_timings.json").read_text()) if (out / "speed_timings.json").is_file() else {}
    res.update(scan=scan, workers=w, cpu=os.cpu_count())

    if "spectrosurfer" not in a.skip:
        ss = out / "spectrosurfer"
        if ss.exists():
            shutil.rmtree(ss)                     # a clean run: nothing cached, nothing reused
        ss.mkdir()
        base = ["uv", "run", "--extra", "imaging"]
        seg_wall, seg_lines = run_timed(
            base + ["mrsi-segment", "--data-dir", str(a.data_dir), "--pfile", str(a.pfile), "--scan-id", scan,
                    "--out-dir", str(ss), "--threads", str(w), "--resegment"], out / "spectrosurfer_segment.log", env)
        rec_wall, rec_lines = run_timed(
            base + ["mrsi-recon", "--data-dir", str(a.data_dir), "--pfile", str(a.pfile), "--scan-id", scan,
                    "--out-dir", str(ss), "--workers", str(w)], out / "spectrosurfer_recon.log", env)
        t_rec, t_fit = first_at(rec_lines, "# recon:"), first_at(rec_lines, "# fitted")
        res["spectrosurfer"] = dict(
            segmentation=seg_wall, recon=t_rec, voxel_fits=(t_fit - t_rec) if t_rec and t_fit else None,
            regional_fits_tables_figures=(rec_wall - t_fit) if t_fit else None,
            recon_command_total=rec_wall, total=seg_wall + rec_wall,
            n_voxel_fits=len(list((ss / f"{scan}_fits").glob("*.tab"))))
        print(json.dumps(res["spectrosurfer"], indent=1), file=sys.stderr)
        (out / "speed_timings.json").write_text(json.dumps(res, indent=1))     # kept if an Osprey arm fails

    if "osprey" not in a.skip:
        prep = out / "prep"
        prep.mkdir(exist_ok=True)
        t1 = (a.t1_nii or Path(f"~/Desktop/GUI_output/{scan}_seg/{scan}_T1.nii.gz")).expanduser()
        t1_copy = prep / f"{scan}_T1.nii"
        if not t1_copy.is_file():                 # SPM reads uncompressed NIfTI
            import gzip
            with gzip.open(t1, "rb") if t1.suffix == ".gz" else open(t1, "rb") as src, open(t1_copy, "wb") as dst:
                shutil.copyfileobj(src, dst)
        for arm in a.osprey_input:
            key = "osprey" if arm == "ours" else f"osprey_{arm}"
            convert = 0.0
            if arm == "ours":
                nii = prep / f"{scan}_mrsi_box.nii.gz"
                if not nii.is_file():
                    run_timed(["uv", "run", "--extra", "imaging", "mrsi-recon", "--data-dir", str(a.data_dir),
                               "--pfile", str(a.pfile), "--scan-id", scan, "--out-dir", str(prep), "--nifti-mrs",
                               "--nifti-only"], out / "prep_nifti.log", env)
            else:
                sd = out / "spec2nii"
                sd.mkdir(exist_ok=True)
                nii = sd / f"{scan}_spec2nii.nii.gz"
                convert, _ = run_timed(["uv", "run", "spec2nii", "ge", "-o", str(sd), "-f", f"{scan}_spec2nii",
                                        str(a.pfile)], out / "spec2nii.log", env)
            od = out / key
            if od.exists():
                shutil.rmtree(od)
            od.mkdir()
            t1_arm = od / t1_copy.name          # a private copy: SPM writes its maps beside it, so nothing is cached
            shutil.copyfile(t1_copy, t1_arm)
            call = (f"addpath('{HERE}'); osprey_speed('{nii}', '{t1_arm}', '{od}', "
                    f"'{a.osprey_root.expanduser()}', {w})")
            wall, _ = run_timed([MATLAB, "-batch", call], out / f"{key}.log", env, stdin=subprocess.DEVNULL)
            t = json.loads((od / "osprey_timings.json").read_text())
            stages = ("job", "load", "coreg", "seg", "process", "fit", "quantify", "overview", "report")
            res[key] = dict(**({"spec2nii_convert": convert} if convert else {}), **{k: t.get(k) for k in stages},
                            matlab_startup_and_overhead=wall - sum(t.get(k) or 0.0 for k in stages),
                            total=wall + convert, pool_workers=t.get("pool_workers"),
                            n_voxel_fits=t.get("voxels_fitted"), grid=t.get("grid"), errors=t.get("errors"))
            print(json.dumps(res[key], indent=1), file=sys.stderr)
            (out / "speed_timings.json").write_text(json.dumps(res, indent=1))

    (out / "speed_timings.json").write_text(json.dumps(res, indent=1))
    rows = [f"{tool},{k},{v}" for tool in ("spectrosurfer", "osprey", "osprey_spec2nii") for k, v in res.get(tool, {}).items()
            if isinstance(v, (int, float))]
    (out / "speed_timings.csv").write_text("tool,stage,value\n" + "\n".join(rows) + "\n")
    print("wrote", out / "speed_timings.json", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
