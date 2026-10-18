"""Test-retest of recon settings on the seven matched volunteers (V2-V8).

Each volunteer was scanned in two sessions. Fitting both sessions' cortical
MRSI with each recon setting and comparing the regional ratios between
sessions measures each setting's REAL precision, with no simulation:

    within-subject SD = sqrt(mean(d^2) / 2),   d = session 1 - session 2

and the within-subject CV is that over the grand mean. **Compare settings on the SD,
not the CV**: a CV divides by each setting's own mean. It includes physiology
and repositioning, so it bounds noise from above. That's fine for comparing
settings, since those terms are shared by every setting. LCModel's reported %SD
is printed beside it: a setting whose reported %SD falls while its
within-subject CV doesn't is buying apparent precision only.

    uv run --extra imaging python scripts/test_retest/test_retest.py run
    uv run --extra imaging python scripts/test_retest/test_retest.py analyse

Outputs go to TEST_RETEST_WORK (default ~/Desktop/test_retest_work), outside
the repo. GUI_output is only read (each scan's P-file and segmentation).
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

GUI_OUTPUT = Path.home() / "Desktop/GUI_output"
DATA_ROOT = Path.home() / "Desktop/MRS_data/cni/spectrowips"
WORK = Path(os.environ.get("TEST_RETEST_WORK", Path.home() / "Desktop/test_retest_work")).expanduser()

#: The matched pairs ([[volunteer-grouping]]): cortical scan id per session.
PAIRS = {
    "V2": ("testcsi27", "testcsi34_9"),
    "V3": ("testcsi25_14", "testcsi30_8"),
    "V4": ("testcsi26_8", "testcsi35_8"),
    "V5": ("testcsi28_8", "testcsi39_8"),
    "V6": ("testcsi29_12", "testcsi36_8"),
    "V7": ("testcsi31_8", "testcsi40_14"),
    "V8": ("testcsi32_13", "testcsi37_11"),
}
#: The subcortical pairs (TEST_RETEST_SET=subcortical): right and left
#: hemisphere slabs per session. V2 has no first-session subcortical MRSI
#: (testcsi27 is cortical only), so V3-V8.
SUBCORTICAL_PAIRS = {
    "V3 R": ("testcsi25_4", "testcsi30_4"), "V3 L": ("testcsi25_6", "testcsi30_6"),
    "V4 R": ("testcsi26_4", "testcsi35_4"), "V4 L": ("testcsi26_6", "testcsi35_6"),
    "V5 R": ("testcsi28_4", "testcsi39_4"), "V5 L": ("testcsi28_6", "testcsi39_6"),
    "V6 R": ("testcsi29_5", "testcsi36_4"), "V6 L": ("testcsi29_10", "testcsi36_6"),
    "V7 R": ("testcsi31_4", "testcsi40_5"), "V7 L": ("testcsi31_6", "testcsi40_7"),
    "V8 R": ("testcsi32_4", "testcsi37_4"), "V8 L": ("testcsi32_6", "testcsi37_9"),
}
if os.environ.get("TEST_RETEST_SET", "cortical") == "subcortical":
    PAIRS = dict(SUBCORTICAL_PAIRS)
    WORK = WORK / "subcortical"
#: TEST_RETEST_SET=synthetic with SYNTH_STUDY=<a mrsi-synth-study retest dir>:
#: the same settings comparison on the synthetic study's pairs, where the truth
#: is known (score each config's output with mrsi-synth-score).
SYNTH_STUDY = None
if os.environ.get("TEST_RETEST_SET") == "synthetic":
    SYNTH_STUDY = Path(os.environ["SYNTH_STUDY"]).expanduser()
    _by = {}
    for _e in json.loads((SYNTH_STUDY / "study_manifest.json").read_text())["sessions"]:
        _by.setdefault(_e["subject"], {})[_e["visit"]] = _e["session"]
    PAIRS = {v: (s[1], s[2]) for v, s in _by.items()}
    WORK = WORK / f"synthetic_{SYNTH_STUDY.name}"
#: Volunteers to leave out, e.g. TEST_RETEST_EXCLUDE=V2: V2's two sessions
#: (testcsi27, testcsi34_9) have poor prescriptions with heavy out-of-band
#: lipid, and their ACC voxel sets differ between recons (RH, 2026-10-10).
for _v in filter(None, os.environ.get("TEST_RETEST_EXCLUDE", "").split(",")):
    PAIRS.pop(_v.strip(), None)

#: Recon settings compared: name -> extra mrsi-recon arguments.
#: Recon settings compared: name -> extra mrsi-recon arguments. Per-coil ECC is
#: OFF by default since 2026-10-18 (it was on before), so every "pcon" entry
#: passes --ecc-per-coil explicitly and the names keep their meaning.
CONFIGS = {
    "fermi_pcon": ["--ecc-per-coil", "--remove-water"],
    "fermi_pcoff": ["--no-ecc-per-coil", "--remove-water"],
    "ecc64_pcon": ["--spatial", "kirchner", "--b0-source", "ecc", "--ecc-per-coil",
                   "--remove-water"],
    "ecc64_pcoff": ["--spatial", "kirchner", "--b0-source", "ecc", "--no-ecc-per-coil",
                    "--remove-water"],
    # The 2026-10-10 lock-down winner: ECC at 64, smooth reference throughout
    # (no brick anywhere), per-coil ECC off (docs/multicoil-study.md).
    "ecc64s_pcoff": ["--spatial", "kirchner", "--b0-source", "ecc", "--od-ecc-reference",
                     "smooth", "--no-ecc-per-coil", "--remove-water"],
    # The 2026-10-11 polynomial pilot's winner: each coil's eddy terms fitted
    # across space (order 4), each coil keeping its own frequency; post-ZF the same.
    "fermi_pcpoly4e": ["--ecc-per-coil", "--ecc-reference", "poly_eddy",
                       "--ecc-per-coil-reference", "poly_eddy", "--ecc-poly-order", "4",
                       "--remove-water"],
    # The simulation's best Coello-style variant (2026-10-13 method box plots):
    # per-coil and post-ZF polynomial eddy terms at order 2.
    "fermi_pcpoly2e": ["--ecc-per-coil", "--ecc-reference", "poly_eddy",
                       "--ecc-per-coil-reference", "poly_eddy", "--ecc-poly-order", "2",
                       "--remove-water"],
    # The default 2026-10-13 to 10-18: per-coil ECC on, HSVD off.
    "fermi_pcon_nohsvd": ["--ecc-per-coil", "--no-remove-water"],
    # The default since 2026-10-18: per-coil ECC off, HSVD off.
    "fermi_pcoff_nohsvd": ["--no-ecc-per-coil", "--no-remove-water"],
    # The same with the frequency smoothed too.
    "fermi_pcpoly4": ["--ecc-per-coil", "--ecc-reference", "poly", "--ecc-per-coil-reference",
                      "poly", "--ecc-poly-order", "4", "--remove-water"],
    # Its per-coil-on counterpart: the brick-free version of ecc64_pcon.
    "ecc64s_pcon": ["--spatial", "kirchner", "--b0-source", "ecc", "--od-ecc-reference",
                    "smooth", "--ecc-per-coil", "--remove-water"],
}
REGIONS = ("acc", "pcc", "supfront", "cmidfront", "rmidfront", "wm75")
METABOLITES = ("NAA", "Glu", "Gln", "MYO", "GPC+Pch", "Glu+Gln")


def study_of(scan: str) -> str:
    return scan.split("_")[0]


def run(configs) -> None:
    from mrsi_pipeline.cli.segment import main as segment
    from mrsi_pipeline.io.sources import (_manifest_acquisition, resolve_data_dir,
                                          staged_mrsi_pfiles)
    from mrsi_pipeline.recon.cli import main as recon

    if SYNTH_STUDY is not None:
        from mrsi_pipeline.synthetic.study import process_session
        for scan in [s for pair in PAIRS.values() for s in pair]:
            for cfg in configs:
                if (WORK / cfg / f"{scan}_regional_results.csv").exists():
                    continue
                process_session(SYNTH_STUDY, scan, WORK / cfg, recon_args=CONFIGS[cfg],
                                workers=18)
                print(f"=== {scan} {cfg} done", flush=True)
        return
    for scan in [s for pair in PAIRS.values() for s in pair]:
        study = study_of(scan)
        _, staged, _ = resolve_data_dir(DATA_ROOT / study)
        want = _manifest_acquisition(GUI_OUTPUT, scan)
        pfile = next(p for _, p in staged_mrsi_pfiles(staged) if (p.parent.name, p.name) == want)
        labels = GUI_OUTPUT / f"{study}_seg" / study / "mri" / "aparc.DKTatlas+aseg.deep.mgz"
        for cfg in configs:
            out = WORK / cfg
            if (out / f"{scan}_regional_results.csv").exists():
                print(f"=== {scan} {cfg} (done)")
                continue
            out.mkdir(parents=True, exist_ok=True)
            common = ["--data-dir", str(staged), "--pfile", str(pfile), "--scan-id", scan,
                      "--out-dir", str(out)]
            segment(common + ["--labels", str(labels), "--quiet", "--no-panel-e"])
            recon(common + ["--workers", "18"] + CONFIGS[cfg])
            print(f"=== {scan} {cfg} done", flush=True)


def _table(cfg, scan):
    path = WORK / cfg / f"{scan}_regional_results.csv"
    return {(r["structure"], r["metabolite"]): r for r in csv.DictReader(open(path))}


def analyse(configs) -> None:
    rows = []
    for cfg in configs:
        for reg in REGIONS:
            for met in METABOLITES:
                d, means, rep, rep_abs, fwhm, snr = [], [], [], [], [], []
                for a, b in PAIRS.values():
                    ta, tb = _table(cfg, a), _table(cfg, b)
                    ra, rb = ta.get((reg, met)), tb.get((reg, met))
                    if not ra or not rb:
                        continue
                    xa, xb = float(ra["ratio_af"]), float(rb["ratio_af"])
                    d.append(xa - xb); means.append((xa + xb) / 2)
                    rep += [float(ra["crlb_af"]), float(rb["crlb_af"])]
                    rep_abs += [float(ra["crlb_af"]) / 100 * xa, float(rb["crlb_af"]) / 100 * xb]
                    naa_a, naa_b = ta.get((reg, "NAA")), tb.get((reg, "NAA"))
                    fwhm += [float(naa_a["fwhm_af"]), float(naa_b["fwhm_af"])]
                    snr += [float(naa_a["snr_af"]), float(naa_b["snr_af"])]
                if len(d) < 3:
                    continue
                d, means = np.array(d), np.array(means)
                wsd = float(np.sqrt(np.mean(d ** 2) / 2))
                rows.append(dict(config=cfg, region=reg, metabolite=met, n_pairs=len(d),
                                 mean=float(means.mean()), within_sd=wsd,
                                 reported_sd=float(np.mean(rep_abs)),
                                 within_cv_pct=100 * wsd / float(means.mean()),
                                 mean_diff=float(d.mean()),
                                 reported_sd_pct=float(np.mean(rep)),
                                 naa_fwhm_ppm=float(np.mean(fwhm)), naa_snr=float(np.mean(snr))))
    out = WORK / "test_retest_summary.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}")
    # 🔑 Absolute units (ratio to Cre+PCr): a CV or %SD divides by each setting's
    # own mean, so a setting that biases a metabolite low looks less precise for
    # the same absolute error (RH, 2026-10-09).
    for met in ("NAA", "Glu", "Gln", "MYO", "GPC+Pch"):
        print(f"--- {met}: within-subject SD (reported SD) [mean], ratio units, 7 pairs")
        print(f"  {'config':12s}" + "".join(f"{r:>22s}" for r in REGIONS))
        for cfg in configs:
            cells = []
            for reg in REGIONS:
                r = next((x for x in rows if x["config"] == cfg and x["region"] == reg
                          and x["metabolite"] == met), None)
                cells.append(f"{r['within_sd']:.3f} ({r['reported_sd']:.3f}) "
                             f"[{r['mean']:.2f}]" if r else "-")
            print(f"  {cfg:12s}" + "".join(f"{c:>22s}" for c in cells))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "analyse"):
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} run|analyse [CONFIG ...]")
    cfgs = tuple(sys.argv[2:]) or tuple(CONFIGS)
    (run if sys.argv[1] == "run" else analyse)(cfgs)
