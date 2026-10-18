"""Six simulated MRSI sessions in ``MRS_data/mrsi_sims`` (RH, 2026-10-18).

The six accuracy/precision conditions of ``scripts/ideal_ref/ideal_conditions.py``
-- the five-session average's S/N, half and a third, at its own linewidth and at
0.05 ppm -- as full synthetic 32-coil MRSI studies (``mrsi-synth-study``: placed
MNI152 anatomy, tissue-resolved truth from the ideal ACC / wm75 truths,
testcsi35 series 8 acquisition), so they can be run through the GUI or the CLI
like any study and scored against known truth (``mrsi-synth-score``).

Targets (ACC regional LCModel fit, the six conditions' values):

* FWHM: 0.029 ppm (the ACC average's own) and 0.050 ppm;
* S/N: 69 / 35 / 23 at 0.029, 67 / 35 / 23 at 0.050.

The synthetic linewidth knob is a Voigt target that lands ~0.005 ppm below the
regional FWHM it produces, so each FWHM is calibrated by pilot recon first; the
noise is then calibrated on S/N (``calibrate_sigma``) at full S/N and scaled for
half and a third, and every session's realized S/N and FWHM are reported.

    uv run --extra imaging python scripts/synthetic/build_mrsi_sims.py

Writes ``~/Desktop/MRS_data/mrsi_sims/<session>/`` (one study each, exam numbers
9901-9906), ``mrsi_sims/truth/``, ``study_manifest.json`` and ``README.md``; the
check recon goes to ``~/Desktop/mrsi_sims_check`` (outside MRS_data).
"""
from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

from mrsi_pipeline.io.sources import resolve_data_dir, staged_mrsi_pfiles
from mrsi_pipeline.synthetic.mrsi import SessionSpec
from mrsi_pipeline.synthetic.study import build_session, calibrate_sigma, process_session

OUT = Path("~/Desktop/MRS_data/mrsi_sims").expanduser()
CHECK = Path("~/Desktop/mrsi_sims_check").expanduser()
PILOT = Path("~/Desktop/mrsi_sims_pilot").expanduser()
COILS = Path("~/Desktop/synthetic_assets/cache/testcsi35_coils.npz").expanduser()
FWHM_TARGETS = {"0.029": 0.029, "0.050": 0.050}
SNR_TARGETS = {"0.029": 69.0, "0.050": 67.0}
FRACTIONS = {"1.00": 1.0, "0.50": 0.5, "0.33": 1 / 3}


def template() -> Path:
    _, staged, _ = resolve_data_dir(Path("~/Desktop/MRS_data/cni/spectrowips/testcsi35").expanduser())
    return next(p for _, p in staged_mrsi_pfiles(staged) if p.parent.name.startswith("25838_8_"))


def acc_fit(csv_path: Path) -> tuple[float, float]:
    for r in csv.DictReader(open(csv_path)):
        if r["structure"] == "acc" and r["metabolite"] == "NAA+NAAG":
            return float(r["fwhm_af"]), float(r["snr_af"])
    raise KeyError(csv_path)


def calibrate_fwhm(tmpl: Path, goal: float, rounds: int = 3) -> tuple[float, list]:
    """Linewidth knob giving an ACC regional FWHM of ``goal`` (low-noise pilots)."""
    knob, trail = goal + 0.005, []
    for i in range(rounds):
        name = f"FW{goal:.3f}_{i}"
        spec = SessionSpec(linewidth_ppm=knob, sigma_rel=0.002, seed=11)
        build_session(PILOT / "study", name, tmpl, spec, coil_cache=COILS)
        fw, snr = acc_fit(process_session(PILOT / "study", name, PILOT / "out"))
        trail.append(dict(knob=knob, fwhm=fw, snr=snr))
        print(f"# FWHM pilot {i}: knob {knob:.4f} -> ACC FWHM {fw:.3f} (goal {goal:.3f})", flush=True)
        if abs(fw - goal) <= 0.0015:
            break
        knob += goal - fw
    best = min(trail, key=lambda t: abs(t["fwhm"] - goal))
    return best["knob"], trail


def main():
    tmpl = template()
    OUT.mkdir(parents=True, exist_ok=True)
    plan, calib = [], {}
    for wkey, goal in FWHM_TARGETS.items():
        knob, fw_trail = calibrate_fwhm(tmpl, goal)
        base = SessionSpec(linewidth_ppm=knob, sigma_rel=0.0025)
        cal = calibrate_sigma(PILOT / f"snr_{wkey}", tmpl, base, SNR_TARGETS[wkey], roi="acc",
                              coil_cache=COILS)
        calib[wkey] = dict(fwhm_goal=goal, knob=knob, fwhm_trail=fw_trail, snr=cal)
        for fkey, frac in FRACTIONS.items():
            plan.append((wkey, fkey, replace(base, sigma_rel=cal["sigma_rel"] / frac)))
    shutil.rmtree(PILOT, ignore_errors=True)

    sessions = []
    for i, (wkey, fkey, spec) in enumerate(plan):
        name = f"sim_fwhm{wkey}_snr{fkey}"
        spec = replace(spec, seed=101 + i)
        build_session(OUT, name, tmpl, spec, coil_cache=COILS, exam=9901 + i,
                      date=f"202601{i + 1:02d}")
        fw, snr = acc_fit(process_session(OUT, name, CHECK))
        sessions.append(dict(session=name, exam=9901 + i, fwhm_condition=wkey,
                             snr_fraction=fkey, acc_fwhm=fw, acc_snr=snr,
                             snr_target=SNR_TARGETS[wkey] * FRACTIONS[fkey], spec=asdict(spec)))
        print(f"{name}: ACC FWHM {fw:.3f}, S/N {snr:.0f} "
              f"(target {SNR_TARGETS[wkey] * FRACTIONS[fkey]:.0f})", flush=True)

    (OUT / "study_manifest.json").write_text(json.dumps(dict(
        kind="six-condition simulated cortical MRSI (synthetic study)",
        template_session="testcsi35 series 8", calibration=calib, sessions=sessions), indent=1))
    rows = "\n".join(f"| `{s['session']}` | {s['exam']} | {s['acc_fwhm']:.3f} | {s['acc_snr']:.0f} "
                     f"| {s['snr_target']:.0f} |" for s in sessions)
    (OUT / "README.md").write_text(f"""# Simulated cortical MRSI: the six accuracy/precision conditions

Six synthetic 32-coil MRSI studies (SpectroSurfer `mrsi-synth-study`), one per
condition of the ideal ACC / wm75 accuracy-precision figures: the five-session
average's S/N, half and a third, at its own linewidth (0.029 ppm) and at 0.050 ppm.
Anatomy is the MNI152 2009c template placed in testcsi35's scanner frame; the
metabolite and non-metabolite truth is tissue-resolved (pure GM / WM unmixed from
the ideal ACC and wm75 truths). Headers are allowlist-rebuilt from testcsi35
series 8 and carry no subject information.

| Study | Exam | ACC FWHM (ppm) | ACC S/N | S/N target |
|---|---|---|---|---|
{rows}

Each study runs like any other (Anatomy and Recon tabs, or `mrsi-segment` /
`mrsi-recon`). `truth/<study>/labels.nii.gz` are the phantom's own labels and
`mask.mgz` beside them its brain mask, so unlabelled in-mask voxels count as
sulcal CSF (identity-mode segmentation: `mrsi-segment --labels
truth/<study>/labels.nii.gz`); `mrsi-synth-score
mrsi_sims <output>` scores a processed set against the truth. Generated by
`scripts/synthetic/build_mrsi_sims.py`; every knob is in `study_manifest.json`.
Synthetic data: BSD-3-Clause (SpectroSurfer); the T1 is derived from the MNI152
2009c template (see its licence).
""")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
