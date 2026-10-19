"""The ACC single-voxel anchor for ``MRS_data/mrsi_sims/sim_cortical`` (RH, 2026-10-18).

Series 15, from testcsi35's own "SV ACC" (``synthetic/svs.py``). Calibrated by
pilot ``mrsi-svs`` fits to testcsi35's real ACC voxel (FWHM 0.029 ppm, S/N 36) and
to the truth's tCr (the water amplitude; see ``synthetic/svs.py`` on why that is
by construction). Then a check: MRSI series 8 segmented (truth labels + mask) and
reconstructed, ``mrsi-svs`` run on the study, and ``conc_mM_est`` read back.

    uv run --extra imaging python scripts/synthetic/build_sim_svs.py
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mrsi_sims import OUT  # noqa: E402

from mrsi_pipeline.io.sources import resolve_data_dir, staged_mrsi_pfiles  # noqa: E402
from mrsi_pipeline.synthetic.svs import SVSSpec, build_svs  # noqa: E402

STUDY, EXAM, SERIES = "sim_cortical", 9901, 15
TARGET = dict(fwhm=0.029, snr=36.0)
PILOT = Path("~/Desktop/sim_svs_pilot").expanduser()
CHECK = Path("~/Desktop/sim_cortical_check").expanduser()
LABELS = OUT / "truth" / STUDY / "labels.nii.gz"


def svs_template() -> Path:
    _, staged, _ = resolve_data_dir(Path("~/Desktop/MRS_data/cni/spectrowips/testcsi35").expanduser())
    d = staged / "25838_15_1_pfile.7"
    return next(d.glob("P*.7"))


def run_svs(data_dir: Path, scan_id: str, out: Path) -> dict:
    from mrsi_pipeline.svs.cli import main as svs
    out.mkdir(parents=True, exist_ok=True)
    if svs(["--data-dir", str(data_dir), "--scan-id", scan_id, "--out-dir", str(out),
            "--labels", str(LABELS), "--series", str(SERIES)]):
        raise RuntimeError("mrsi-svs failed")
    for r in csv.DictReader(open(out / f"{scan_id}_svs_results.csv")):
        if r["metabolite"] == "Cre+PCr":
            return dict(tcr=float(r["conc_mM_af"]), snr=float(r["snr_af"]), fwhm=float(r["fwhm_af"]))
    raise KeyError("Cre+PCr")


def main():
    tmpl = svs_template()
    spec, trail = SVSSpec(linewidth_ppm=TARGET["fwhm"], sigma=1.0, water_scale=40.0, seed=7), []
    truth_tcr = None
    for i in range(4):
        shutil.rmtree(PILOT, ignore_errors=True)
        build_svs(PILOT, "pilot", tmpl, spec, exam=EXAM, series=SERIES)
        man = json.loads((PILOT / "truth" / "pilot" / f"pilot_svs{SERIES}_manifest.json").read_text())
        truth_tcr = man["truth_tcr_mM_per_tissue"]
        got = run_svs(PILOT / "pilot", "pilot", PILOT / "out")
        trail.append(dict(spec=asdict(spec), **got))
        print(f"# SVS pilot {i}: lw {spec.linewidth_ppm:.4f} sigma {spec.sigma:.3g} water {spec.water_scale:.3g}"
              f" -> FWHM {got['fwhm']:.3f} S/N {got['snr']:.0f} tCr {got['tcr']:.2f} mM "
              f"(truth {truth_tcr:.2f})", flush=True)
        ok = (abs(got["fwhm"] - TARGET["fwhm"]) <= 0.003 and abs(got["snr"] - TARGET["snr"]) <= 2
              and abs(got["tcr"] / truth_tcr - 1) <= 0.01)
        if ok:
            break
        spec = replace(spec, linewidth_ppm=spec.linewidth_ppm + (TARGET["fwhm"] - got["fwhm"]),
                       sigma=spec.sigma * got["snr"] / TARGET["snr"],
                       water_scale=spec.water_scale * got["tcr"] / truth_tcr)
    shutil.rmtree(PILOT, ignore_errors=True)
    pfile = build_svs(OUT, STUDY, tmpl, spec, exam=EXAM, series=SERIES)
    print(f"wrote {pfile}", flush=True)
    (OUT / "truth" / STUDY / f"{STUDY}_svs{SERIES}_calibration.json").write_text(
        json.dumps(dict(target=TARGET, truth_tcr=truth_tcr, trail=trail, final=asdict(spec)), indent=1))

    # End to end: MRSI series 8 + the SVS anchor.
    from mrsi_pipeline.cli.segment import main as segment
    from mrsi_pipeline.quant.anchor import anchor_scan
    from mrsi_pipeline.recon.cli import main as recon
    study = OUT / STUDY
    scan = f"{STUDY}_8"
    common = ["--data-dir", str(study), "--series", "8", "--scan-id", scan, "--out-dir", str(CHECK)]
    CHECK.mkdir(parents=True, exist_ok=True)
    segment(common + ["--labels", str(LABELS), "--quiet", "--no-panel-e"])
    recon(common)
    got = run_svs(study, STUDY, CHECK)
    print(f"# SVS in the study: FWHM {got['fwhm']:.3f} S/N {got['snr']:.0f} tCr {got['tcr']:.2f} mM "
          f"(truth {truth_tcr:.2f})")
    print(f"# {anchor_scan(CHECK, scan)}")
    for r in csv.DictReader(open(CHECK / f"{scan}_regional_results.csv")):
        if r["structure"] in ("acc", "wm75") and r["metabolite"] in ("NAA", "Glu", "MYO", "Gly+MYO"):
            print(f"  {r['structure']:5s} {r['metabolite']:8s} ratio {r['ratio_af']:>6s}  "
                  f"conc_mM_est {r.get('conc_mM_est', '')}  ({r.get('anchor', '')})")


if __name__ == "__main__":
    main()
