"""The subcortical (left basal-ganglia) simulated study, ``MRS_data/mrsi_sims/sim_subcort``
(RH, 2026-10-23).

The putamen analogue of ``sim_cortical``: the same synthetic subject (MNI152 placed
in testcsi35's scanner frame), acquired as testcsi35's left subcortical slab
(series 6, "MRSI L Subcort sLASER 30 CHESS") with the ``subcort`` truth set --
cortical GM from the ACC set, subcortical GM and WM unmixed from the five-session
putamen and slab-wm75 truths (``scripts/ideal_ref/ideal_reference.py --set
subcort``; tCr from ``scripts/ideal_ref/subcort_tcr.py``).

Six conditions (RH): putamen regional FWHM ~0.04 and ~0.06 ppm x S/N 1, 1/2 and
1/3 of the averaged putamen spectrum's own S/N, calibrated by pilot recon on the
``put`` regional fit (FWHM by the linewidth knob, then the noise at full S/N).
Plus an SV L BG anchor (series 15) from testcsi35's own "SV L BG" (svs12),
calibrated to that voxel's FWHM / S/N and to the truth's tCr, its description
marked ``sim`` so the anchor accepts it (``quant.anchor.simulated``).

Exam 9907: T1 series 2, MRSI series 8-13, SVS series 15; truth and the study
manifest in ``mrsi_sims/truth/sim_subcort/``. The check (segment with the truth
labels, recon, mrsi-svs, anchor) goes to ``~/Desktop/sim_subcort_check``.

    uv run --extra imaging python scripts/synthetic/build_sim_subcort.py [--anchor-only]

``--reuse-specs`` rebuilds the MRSI series from the calibrated specs already in
``truth/sim_subcort/*_session_manifest.json`` (no pilots: the linewidth and the
noise relative to the metabolite signal do not depend on the truth's mM scale),
then the anchor and the full check -- for a change of the truth's tCr.
``--anchor-only`` rebuilds just the SVS anchor (and the check's mrsi-svs + anchor)
on an existing build, and rewrites the study manifest from its series manifests.

**Anchor calibration, two stages.** LCModel reports a voxel's FWHM in steps (here
0.076 / 0.096 ppm about the 0.086 target), so linewidth and noise are calibrated
first, a step either side accepted; then the water amplitude alone, with the
noise realisation fixed -- tCr then scales exactly as 1 / water, so one step puts
the realised voxel's tCr on the truth (as ``sim_cortical``'s anchor: exact by
construction, so the study tests the MRSI, not one noisy anchor).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

from mrsi_pipeline.io.sources import resolve_data_dir, staged_mrsi_pfiles
from mrsi_pipeline.synthetic.mrsi import SessionSpec
from mrsi_pipeline.synthetic.study import (build_multiseries, build_session, calibrate_sigma,
                                           process_session, set_regions)
from mrsi_pipeline.synthetic.svs import SVSSpec, build_svs

OUT = Path("~/Desktop/MRS_data/mrsi_sims").expanduser()
STUDY, EXAM, FIRST_SERIES, SVS_SERIES = "sim_subcort", 9907, 8, 15
TRUTH_SET, ROI = "subcort", "put"
CHECK = Path("~/Desktop/sim_subcort_check").expanduser()
PILOT = Path("~/Desktop/sim_subcort_pilot").expanduser()
COILS = Path("~/Desktop/synthetic_assets/cache/testcsi35_6_coils.npz").expanduser()
AVG = Path("~/Desktop/ideal_ref/subcort/ideal_put_avg.json").expanduser()
FWHM_TARGETS = {"0.04": 0.040, "0.06": 0.060}
FRACTIONS = {"1.00": 1.0, "0.50": 0.5, "0.33": 1 / 3}
#: testcsi35 svs12, the template voxel's own fit (GUI_output, 2026-10-23).
SVS_TARGET = dict(fwhm=0.086, snr=16.0)
#: One LCModel FWHM step at the voxel's linewidth (0.076 / 0.096 about 0.086).
SVS_FWHM_TOL = 0.011
SIM = "sim"


def staged(series: int) -> Path:
    _, root, _ = resolve_data_dir(Path("~/Desktop/MRS_data/cni/spectrowips/testcsi35").expanduser())
    if series == 6:
        return next(p for _, p in staged_mrsi_pfiles(root) if p.parent.name.startswith("25838_6_"))
    return next((root / f"25838_{series}_1_pfile.7").glob("P*.7"))


def roi_fit(csv_path: Path) -> tuple[float, float]:
    for r in csv.DictReader(open(csv_path)):
        if r["structure"] == ROI and r["metabolite"] == "NAA+NAAG":
            return float(r["fwhm_af"]), float(r["snr_af"])
    raise KeyError(f"{ROI} not in {csv_path}")


def calibrate_fwhm(tmpl: Path, goal: float, rounds: int = 3) -> tuple[float, list]:
    """Linewidth knob giving a putamen regional FWHM of ``goal`` (low-noise pilots)."""
    knob, trail = goal + 0.005, []
    for i in range(rounds):
        name = f"FW{goal:.3f}_{i}"
        spec = SessionSpec(linewidth_ppm=knob, sigma_rel=0.002, seed=11)
        build_session(PILOT / "study", name, tmpl, spec, coil_cache=COILS, truth_set=TRUTH_SET)
        fw, snr = roi_fit(process_session(PILOT / "study", name, PILOT / "out"))
        trail.append(dict(knob=knob, fwhm=fw, snr=snr))
        print(f"# FWHM pilot {i}: knob {knob:.4f} -> {ROI} FWHM {fw:.3f} (goal {goal:.3f})",
              flush=True)
        if abs(fw - goal) <= 0.0015:
            break
        knob += goal - fw
    best = min(trail, key=lambda t: abs(t["fwhm"] - goal))
    return best["knob"], trail


def run_svs(data_dir: Path, scan_id: str, out: Path, labels: Path) -> dict:
    from mrsi_pipeline.svs.cli import main as svs
    out.mkdir(parents=True, exist_ok=True)
    if svs(["--data-dir", str(data_dir), "--scan-id", scan_id, "--out-dir", str(out),
            "--labels", str(labels), "--series", str(SVS_SERIES)]):
        raise RuntimeError("mrsi-svs failed")
    for r in csv.DictReader(open(out / f"{scan_id}_svs_results.csv")):
        if r["metabolite"] == "Cre+PCr":
            return dict(tcr=float(r["conc_mM_af"]), snr=float(r["snr_af"]), fwhm=float(r["fwhm_af"]))
    raise KeyError("Cre+PCr")


def build_anchor(labels: Path) -> dict:
    """Calibrate and write the SV L BG anchor (as ``build_sim_svs``)."""
    from mrsi_pipeline.synthetic.header import template_header
    tmpl = staged(12)
    _, hdr = template_header(tmpl)
    desc = bytes(hdr.rhs_se_desc).split(b"\0")[0].decode(errors="replace").strip() + f" {SIM}"
    spec, trail, truth_tcr = SVSSpec(linewidth_ppm=SVS_TARGET["fwhm"], sigma=1.0,
                                     water_scale=40.0, seed=17), [], None

    def pilot(spec, stage):
        nonlocal truth_tcr
        shutil.rmtree(PILOT / "svs", ignore_errors=True)
        build_svs(PILOT / "svs", "pilot", tmpl, spec, exam=EXAM, series=SVS_SERIES,
                  truth_set=TRUTH_SET, description=desc)
        man = json.loads((PILOT / "svs" / "truth" / "pilot" / f"pilot_svs{SVS_SERIES}_manifest.json")
                         .read_text())
        truth_tcr = man["truth_tcr_mM_per_tissue"]
        got = run_svs(PILOT / "svs" / "pilot", "pilot", PILOT / "svs" / "out", labels)
        trail.append(dict(stage=stage, spec=asdict(spec), **got))
        print(f"# SVS {stage} pilot: lw {spec.linewidth_ppm:.4f} sigma {spec.sigma:.3g} water "
              f"{spec.water_scale:.3g} -> FWHM {got['fwhm']:.3f} S/N {got['snr']:.0f} tCr "
              f"{got['tcr']:.2f} mM (truth {truth_tcr:.2f})", flush=True)
        return got

    for _ in range(5):                         # stage 1: linewidth and noise
        got = pilot(spec, "lw/noise")
        if (abs(got["fwhm"] - SVS_TARGET["fwhm"]) <= SVS_FWHM_TOL
                and abs(got["snr"] - SVS_TARGET["snr"]) <= 2):
            break
        lw = spec.linewidth_ppm
        if abs(got["fwhm"] - SVS_TARGET["fwhm"]) > SVS_FWHM_TOL:
            lw += 0.5 * (SVS_TARGET["fwhm"] - got["fwhm"])
        spec = replace(spec, linewidth_ppm=lw, sigma=spec.sigma * got["snr"] / SVS_TARGET["snr"])
    for _ in range(2):                         # stage 2: water only (tCr ~ 1 / water)
        spec = replace(spec, water_scale=spec.water_scale * got["tcr"] / truth_tcr)
        got = pilot(spec, "water")
        if abs(got["tcr"] / truth_tcr - 1) <= 0.005:
            break
    pfile = build_svs(OUT, STUDY, tmpl, spec, exam=EXAM, series=SVS_SERIES, truth_set=TRUTH_SET,
                      description=desc)
    print(f"wrote {pfile}", flush=True)
    return dict(series=SVS_SERIES, template="testcsi35 svs12", description=desc,
                target=SVS_TARGET, truth_tcr=truth_tcr, trail=trail, spec=asdict(spec))


def check(series: list[int], labels: Path, recon_too: bool = True) -> list[dict]:
    """Segment (truth labels) + recon every series, mrsi-svs, anchor; the putamen fits."""
    from mrsi_pipeline.cli.segment import main as segment
    from mrsi_pipeline.quant.anchor import anchor_scan
    from mrsi_pipeline.recon.cli import main as recon
    study = OUT / STUDY
    CHECK.mkdir(parents=True, exist_ok=True)
    for n in (series if recon_too else []):
        common = ["--data-dir", str(study), "--series", str(n), "--scan-id", f"{STUDY}_{n}",
                  "--out-dir", str(CHECK)]
        segment(common + ["--labels", str(labels), "--quiet", "--no-panel-e"])
        recon(common)
    got = run_svs(study, STUDY, CHECK, labels)
    print(f"# SVS in the study: FWHM {got['fwhm']:.3f} S/N {got['snr']:.0f} tCr {got['tcr']:.2f} mM")
    rows = [dict(series="svs", **got)]
    for n in series:
        scan = f"{STUDY}_{n}"
        print(f"# {anchor_scan(CHECK, scan)}")
        fw, snr = roi_fit(CHECK / f"{scan}_regional_results_all.csv")
        rows.append(dict(series=n, put_fwhm=fw, put_snr=snr))
    return rows


def write_manifest(entries: list[dict], calib, snr_full: float, svs: dict, svs_check: dict) -> None:
    (OUT / "truth" / STUDY / "study_manifest.json").write_text(json.dumps(dict(
        kind="simulated subcortical (L basal ganglia) MRSI study: six conditions + SV L BG anchor",
        study=STUDY, exam=EXAM, t1_series=2, truth_set=TRUTH_SET, roi=ROI,
        template_session="testcsi35 series 6 (MRSI), svs12 (SVS)", regions=set_regions(TRUTH_SET),
        averaged_snr=snr_full, mrsi_calibration=calib, mrsi_series=entries, svs=svs,
        svs_check=svs_check), indent=1))
    print(f"wrote {OUT / 'truth' / STUDY / 'study_manifest.json'}")


def reuse_specs() -> None:
    """Rebuild the six series from their recorded specs, then the anchor and check."""
    plan = []
    for n in range(FIRST_SERIES, FIRST_SERIES + 6):
        m = json.loads((OUT / "truth" / STUDY / f"{STUDY}_{n}_session_manifest.json").read_text())
        plan.append((n, SessionSpec(**m["spec"]), m["label"]))
    build_multiseries(OUT, STUDY, staged(6), plan, exam=EXAM, coil_cache=COILS, truth_set=TRUTH_SET)
    anchor_only(recon_too=True)


def anchor_only(recon_too: bool = False) -> None:
    """Rebuild the SVS anchor on an existing build; manifest from the series manifests."""
    snr_full = float(json.loads(AVG.read_text())["truth_fit"]["snr"])
    labels = OUT / "truth" / STUDY / "labels.nii.gz"
    svs = build_anchor(labels)
    shutil.rmtree(PILOT, ignore_errors=True)
    rows = check(list(range(FIRST_SERIES, FIRST_SERIES + 6)), labels, recon_too=recon_too)
    fits = {r["series"]: r for r in rows}
    entries = []
    for n in range(FIRST_SERIES, FIRST_SERIES + 6):
        m = json.loads((OUT / "truth" / STUDY / f"{STUDY}_{n}_session_manifest.json").read_text())
        _, w, f = m["label"].split()                       # "sim fwhm0.04 snr1.00"
        w, f = w.removeprefix("fwhm"), f.removeprefix("snr")
        entries.append(dict(series=n, fwhm_condition=w, snr_fraction=f, spec=m["spec"],
                            snr_target=snr_full * FRACTIONS[f],
                            **{k: v for k, v in fits.get(n, {}).items() if k != "series"}))
    write_manifest(entries, "see the build log (calibration pilots)", snr_full, svs,
                   fits.get("svs", {}))


def main():
    tmpl = staged(6)
    snr_full = float(json.loads(AVG.read_text())["truth_fit"]["snr"])
    print(f"# averaged putamen S/N {snr_full:g}; template {tmpl.parent.name}", flush=True)
    plan, calib = [], {}
    for wkey, goal in FWHM_TARGETS.items():
        knob, fw_trail = calibrate_fwhm(tmpl, goal)
        base = SessionSpec(linewidth_ppm=knob, sigma_rel=0.0025)
        cal = calibrate_sigma(PILOT / f"snr_{wkey}", tmpl, base, snr_full, roi=ROI,
                              coil_cache=COILS, truth_set=TRUTH_SET)
        calib[wkey] = dict(fwhm_goal=goal, knob=knob, fwhm_trail=fw_trail, snr=cal)
        for fkey, frac in FRACTIONS.items():
            plan.append((wkey, fkey, replace(base, sigma_rel=cal["sigma_rel"] / frac)))
    series = []
    for i, (wkey, fkey, spec) in enumerate(plan):
        series.append((FIRST_SERIES + i, replace(spec, seed=201 + i), f"{SIM} fwhm{wkey} snr{fkey}",
                       wkey, fkey))
    build_multiseries(OUT, STUDY, tmpl, [(n, s, lab) for n, s, lab, _, _ in series], exam=EXAM,
                      coil_cache=COILS, truth_set=TRUTH_SET)
    labels = OUT / "truth" / STUDY / "labels.nii.gz"
    svs = build_anchor(labels)
    shutil.rmtree(PILOT, ignore_errors=True)
    fits = {r["series"]: r for r in check([n for n, *_ in series], labels)}
    entries = [dict(series=n, fwhm_condition=w, snr_fraction=f, spec=asdict(s),
                    snr_target=snr_full * FRACTIONS[f],
                    **{k: v for k, v in fits.get(n, {}).items() if k != "series"})
               for n, s, _lab, w, f in series]
    for e in entries:
        print(f"series {e['series']}: put FWHM {e.get('put_fwhm', float('nan')):.3f} "
              f"(goal {FWHM_TARGETS[e['fwhm_condition']]:.3f}), S/N {e.get('put_snr', float('nan')):.0f} "
              f"(target {e['snr_target']:.0f})", flush=True)
    write_manifest(entries, calib, snr_full, svs, fits.get("svs", {}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--anchor-only", action="store_true")
    g.add_argument("--reuse-specs", action="store_true")
    a = ap.parse_args()
    anchor_only() if a.anchor_only else reuse_specs() if a.reuse_specs else main()
