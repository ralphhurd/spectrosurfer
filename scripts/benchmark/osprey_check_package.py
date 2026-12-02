"""Build a self-contained folder for the Osprey-MRSI authors to check our Osprey results (RH, 2026-12-01).

Collects, from ``~/Desktop/ideal_ref``:

* ``data/<set>/``: the NIfTI-MRS spectra every fitter was given -- per condition the noiseless
  spectrum and 100 noise draws (``[1, 1, 1, 4096, 100]``, DIM_DYN) -- for the measured, the
  Landheer-re-extracted, the two-Gaussian and the Landheer-only background sets, and the
  no-background control;
* ``truth/<set>/``: the truth's metabolite and background parts as NIfTI-MRS (same frame and
  scale as the data; noiseless = metabolites + background) and the true ratios to tCr;
* ``basis/``: our LCModel basis (internal paths stripped from its header) and the Osprey BASIS
  .mat converted from it;
* ``osprey/``: our Osprey drivers, basis converter, R2026b patches, the model-procedure JSONs
  we passed, the MATLAB commands and the Osprey commit;
* ``results/``: every Osprey fit CSV we scored, SpectroSurfer's per-draw ratios, and the
  summary bias tables.

    uv run --extra imaging python scripts/benchmark/osprey_check_package.py [--out DIR]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IDEAL = Path("~/Desktop/ideal_ref").expanduser()
OSPREY = Path("~/Desktop/osprey-mrsi").expanduser()
BASIS = Path("~/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22.basis").expanduser()
#: package name -> (source set, description)
SETS = {"measured": ("background_six_ways", "ACC metabolites under three measured backgrounds (ACC native, "
                     "putamen and white matter swapped in): spline + MM + lipid from LCModel fits of averaged in vivo data"),
        "reextracted_landheer": ("background_six_ways_LHbg", "the same three backgrounds re-extracted after an LCModel "
                                 "fit with the Landheer 2020 MM spectrum in place of LCModel's simulated MM (data - "
                                 "fitted metabolites, residual kept)"),
        "two_gaussians": ("background_six_ways_G3.85w25+G2.10w50", "a 25 Hz Gaussian at 3.85 ppm + a 50 Hz Gaussian "
                          "at 2.10 ppm, no MM or lipid"),
        "landheer_only": ("background_six_ways_MMlit", "the Landheer 2020 MM spectrum alone (smooth Gaussian-sum "
                          "representation), scaled to the ACC background")}
CONTROL = IDEAL / "osprey_control_metab_only"
#: the manifests name the session the LCModel control came from; not for outside use
SAFE_CONTROL = "our LCModel control for an ACC regional spectrum"


def write_nii(path: Path, fid: np.ndarray, like: Path, note: str) -> None:
    import nibabel as nib
    img = nib.load(like)
    hdr = json.loads(img.header.extensions[0].get_content())
    hdr.pop("dim_5", None)
    hdr["OriginalFile"] = [note]
    new = nib.Nifti2Image(fid.reshape(1, 1, 1, -1).astype(np.complex64), img.affine)
    new.header["pixdim"][4] = img.header["pixdim"][4]
    new.header.set_xyzt_units(*img.header.get_xyzt_units())
    new.header.extensions.append(nib.nifti1.Nifti1Extension(44, json.dumps(hdr).encode()))
    nib.save(new, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("~/Desktop/osprey_check_20261201").expanduser())
    a = ap.parse_args()
    out = a.out
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --out")
    sys.path.insert(0, str(HERE))
    summary = {}
    for name, (src, desc) in SETS.items():
        S = IDEAL / src
        os.environ["SIX_WAYS_SET"] = str(S)
        import background_residual_figure as brf
        import score_six_ways as ssw
        brf, ssw = importlib.reload(brf), importlib.reload(ssw)
        man = json.loads((S / "benchmark_manifest.json").read_text())
        (out / "data" / name).mkdir(parents=True)
        (out / "truth" / name).mkdir(parents=True)
        (out / "results" / name).mkdir(parents=True)
        for f in sorted((S / "nifti_mrs").glob("*.nii.gz")):
            shutil.copy2(f, out / "data" / name / f.name)
        for c in man["conditions"]:
            bg, fw = c["condition"].split("_fwhm")
            metab, back = brf.truth_parts(bg, fw)
            like = S / "nifti_mrs" / f"{c['condition']}_noiseless.nii.gz"
            for part, fid in (("metabolites", metab), ("background", back)):
                write_nii(out / "truth" / name / f"{c['condition']}_truth_{part}.nii.gz", fid, like,
                          f"truth {part} ({c['condition']})")
        (out / "truth" / name / "truth_ratio_to_tcr.json").write_text(json.dumps(
            {"set": desc, "conditions": [{k: (SAFE_CONTROL if k == "lcmodel_control" else c[k]) for k in c
                                          if k != "folder"} for c in man["conditions"]],
             "truth_ratio_to_tcr": man["truth_ratio_to_tcr"]}, indent=1))
        # results: Osprey fits we scored, SpectroSurfer per-draw ratios, the bias tables
        for d in sorted(S.glob("osprey_*")):
            for f in d.glob("*_fits.csv"):
                shutil.copy2(f, out / "results" / name / f.name)
            for f in d.glob("*.json"):
                shutil.copy2(f, out / "results" / name / f"{d.name}_{f.name}")
        ssw.lcmodel_ratios(man).to_csv(out / "results" / name / "spectrosurfer_ratios_per_draw.csv", index=False)
        for t, lab in ((S / "six_ways_lcmodel_vs_osprey.csv", "bias_summary.csv"),
                       (S / "alt_tables" / "six_ways_lcmodel_vs_osprey.csv", "bias_summary_ph0fixed_arms.csv")):
            if t.is_file():
                shutil.copy2(t, out / "results" / name / lab)
        summary[name] = desc
    # the no-background control
    (out / "data" / "control_no_background").mkdir(parents=True)
    (out / "results" / "control_no_background").mkdir(parents=True)
    for f in (CONTROL / "nifti_mrs").glob("*.nii.gz"):
        shutil.copy2(f, out / "data" / "control_no_background" / f.name)
    for f in CONTROL.glob("osprey_*_fits.csv"):
        shutil.copy2(f, out / "results" / "control_no_background" / f.name)
    # basis: LCModel .basis with internal paths stripped, and the Osprey .mat converted from it
    (out / "basis").mkdir()
    text = BASIS.read_text(errors="replace")
    text = re.sub(r"(FILRAW\s*=\s*\n?\s*')[^']*/([^'/]+')", r"\1\2", text)
    (out / "basis" / BASIS.name).write_text(text)
    shutil.copy2(IDEAL / "background_six_ways" / "osprey_ourbasis" / "BASIS_spectrosurfer_slaser30.mat",
                 out / "basis" / "BASIS_spectrosurfer_slaser30.mat")
    # Osprey side: drivers, converter, patches, procedures, shims, commands
    o = out / "osprey"
    o.mkdir()
    for f in ("osprey_six_ways.m", "osprey_six_ways_components.m", "osprey_basis_from_lcmodel.m",
              "export_six_ways.py"):
        shutil.copy2(HERE / f, o / f)
    t = (o / "export_six_ways.py").read_text().replace("testcsi35 template", "a CNI study header as template")
    (o / "export_six_ways.py").write_text(t)
    assert not re.search(r"testcsi\d", t), "session id left in export_six_ways.py"
    for d in ("osprey_patches", "osprey_procedures", "matlab_shims"):
        shutil.copytree(HERE / d, o / d)
    cmd = (IDEAL / "background_six_ways" / "components" / "command.m").read_text()
    (o / "example_commands.m").write_text("% as run for the measured set (paths are ours)\n" + cmd + "\n")
    import subprocess
    log = subprocess.run(["git", "-C", str(OSPREY), "log", "--format=%h %ad %s", "--date=short", "-4"],
                         capture_output=True, text=True).stdout
    (o / "OSPREY_COMMIT.txt").write_text(
        "github.com/HJZollner/osprey-mrsi, develop branch at b0bd1b1 (2026-09-09, 'google verification'),\n"
        "plus three local commits for MATLAB R2026b (also as osprey_patches/*.patch):\n\n" + log)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
