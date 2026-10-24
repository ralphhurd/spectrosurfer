"""``mrsi-synth-score``: a processed synthetic study against its truth.

Each ROI's truth is the pure-GM and pure-WM truths mixed by that ROI's own
tissue fractions as the pipeline reports them (``gm_frac``, ``wm_frac`` of the
regional fit): the regional spectrum is a sum of sub-voxels each ``g * GM +
w * WM``, so its ratio to tCr is

    (g * GM_m + w * WM_m) / (g * GM_tCr + w * WM_tCr)

and its mM per tissue volume ``(g * GM_m + w * WM_m) / (g + w)``. In identity
mode (``process`` with the phantom's labels) those fractions are the phantom's;
in independent mode (``--fastsurfer``) they carry the segmentation's own error,
which then shows up as bias -- as it would in vivo. Neither mode models the
point-spread and chemical-shift displacement of neighbouring tissue into the ROI
(the phantom does); that is part of what is being measured.

A study with a subcortical-GM truth (``sub_mM`` in its manifest: the putamen
study, 2026-10-23) scores the subcortical structures (:data:`SUBCORTICAL_ROIS`)
against ``sub_mM`` in place of ``gm_mM``: their grey matter is subcortical. Every
subcortical GM label carries that one (putamen-derived) chemistry.

Metabolites the truth leaves out (PCh, Crn, GSSG ...) are scored at truth 0:
an absent metabolite reported above zero is a finding. Lipids, MM and -CrCH2
belong to the non-metabolite composite and are not scored.

Outputs ``<out>/synthetic_score.csv`` (one row per session, ROI, metabolite) and
``synthetic_summary.csv`` (per ROI and metabolite: mean truth, mean bias, SD of
the estimates, within-subject SD from the test-retest differences d = S2 - S1
as ``sqrt(mean(d^2) / 2)`` (the in vivo definition, ``scripts/test_retest``), the
mean d, and the mean
LCModel-reported SD -- all absolute, in ratio-to-tCr units; and, when the
pipeline wrote ``conc_mM_est``, the same in mM).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

NOT_SCORED = ("Lip", "MM", "-CrCH2")
#: Regional structures whose grey matter is subcortical GM.
SUBCORTICAL_ROIS = ("put", "pal", "caud", "thal", "nacc")
#: Pipeline name -> truth name, where they differ.
ALIASES = {"Pch": "PCh"}


def components(name: str) -> list[str]:
    return [ALIASES.get(c, c) for c in name.split("+")]


def scored(name: str) -> bool:
    return not any(c.startswith(NOT_SCORED) for c in name.split("+"))


def roi_truth(gm: dict, wm: dict, g: float, w: float, name: str) -> tuple[float, float]:
    """(ratio to tCr, mM per tissue volume) of metabolite ``name`` for a g/w mix."""
    tcr = lambda d: d.get("Cre", 0.0) + d.get("PCr", 0.0)  # noqa: E731
    m = sum(g * gm.get(c, 0.0) + w * wm.get(c, 0.0) for c in components(name))
    return m / (g * tcr(gm) + w * tcr(wm)), m / (g + w)


def grey_truth(manifest: dict, roi: str) -> dict:
    """The grey-matter truth an ROI is scored against: ``sub_mM`` for a subcortical
    structure when the study has one, else ``gm_mM``."""
    if manifest.get("sub_mM") and roi in SUBCORTICAL_ROIS:
        return manifest["sub_mM"]
    return manifest["gm_mM"]


def score_session(manifest: dict, rows) -> list[dict]:
    out = []
    for r in rows:
        name = r["metabolite"]
        if not scored(name):
            continue
        g, w = float(r["gm_frac"]), float(r["wm_frac"])
        if g + w <= 0:
            continue
        t_ratio, t_mm = roi_truth(grey_truth(manifest, r["structure"]), manifest["wm_mM"],
                                  g, w, name)
        est = float(r["ratio_af"])
        crlb = float(r["crlb_af"])
        mm = r.get("conc_mM_est") or ""
        out.append(dict(session=manifest["session"], roi=r["structure"], metabolite=name,
                        gm_frac=g, wm_frac=w, snr=float(r["snr_af"]), fwhm=float(r["fwhm_af"]),
                        truth_ratio=t_ratio, est_ratio=est, bias_ratio=est - t_ratio,
                        reported_sd_ratio=(est * crlb / 100.0) if crlb < 999 else np.nan,
                        truth_mM=t_mm, est_mM=float(mm) if mm else np.nan,
                        bias_mM=(float(mm) - t_mm) if mm else np.nan))
    return out


def _finite_mean(x) -> float:
    """Mean of the defined values; NaN when every fit was undefined (%SD 999)."""
    x = np.asarray(x, float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else np.nan


def summarise(rows: list[dict], pairs: dict[str, tuple[str, str]]) -> list[dict]:
    by = defaultdict(dict)
    for r in rows:
        by[(r["roi"], r["metabolite"])][r["session"]] = r
    out = []
    for (roi, met), d in sorted(by.items()):
        est = np.array([r["est_ratio"] for r in d.values()])
        bias = np.array([r["bias_ratio"] for r in d.values()])
        diffs = [d[b]["est_ratio"] - d[a]["est_ratio"] for a, b in pairs.values()
                 if a in d and b in d]
        mm_bias = np.array([r["bias_mM"] for r in d.values()], float)
        out.append(dict(
            roi=roi, metabolite=met, n=len(d),
            truth_ratio=float(np.mean([r["truth_ratio"] for r in d.values()])),
            bias_ratio=float(bias.mean()),
            sd_ratio=float(est.std(ddof=1)) if len(est) > 1 else np.nan,
            # As scripts/test_retest: sqrt(mean(d^2) / 2), so a systematic
            # session-2 shift (a retest knob) counts, as it would in vivo.
            within_subject_sd_ratio=(float(np.sqrt(np.mean(np.square(diffs)) / 2))
                                     if len(diffs) > 1 else np.nan),
            mean_diff_ratio=float(np.mean(diffs)) if diffs else np.nan,
            reported_sd_ratio=_finite_mean([r["reported_sd_ratio"] for r in d.values()]),
            rmse_ratio=float(np.sqrt((bias ** 2).mean())),
            bias_mM=float(np.nanmean(mm_bias)) if np.isfinite(mm_bias).any() else np.nan,
            snr=float(np.mean([r["snr"] for r in d.values()])),
            fwhm=float(np.mean([r["fwhm"] for r in d.values()]))))
    return out


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(study: Path, output: Path) -> tuple[list[dict], list[dict]]:
    study, output = Path(study), Path(output)
    rows, sessions = [], {}
    # One session per folder (<session>/session_manifest.json), or several series
    # of one study (truth/<study>/<scan>_session_manifest.json).
    for man in sorted([*study.glob("*/session_manifest.json"),
                       *study.glob("truth/*/*_session_manifest.json")]):
        m = json.loads(man.read_text())
        res = output / f"{m['session']}_regional_results_all.csv"
        if not res.exists():
            print(f"# {m['session']}: not processed, skipped", file=sys.stderr)
            continue
        rows += score_session(m, csv.DictReader(open(res)))
        sessions[m["session"]] = m
    pairs = {}
    sm = study / "study_manifest.json"
    if sm.exists():
        subj = defaultdict(dict)
        for e in json.loads(sm.read_text()).get("sessions", []):  # a multi-series study has none
            if "subject" in e and "visit" in e:      # a test-retest study; else no pairs
                subj[e["subject"]][e["visit"]] = e["session"]
        pairs = {v: (s[1], s[2]) for v, s in subj.items() if 1 in s and 2 in s}
    summary = summarise(rows, pairs)
    _write(output / "synthetic_score.csv", rows)
    _write(output / "synthetic_summary.csv", summary)
    return rows, summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mrsi-synth-score", description=__doc__.split("\n")[0])
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path, help="the processed output directory")
    p.add_argument("--rois", default="acc,wm75", help="ROIs to print (all are written)")
    p.add_argument("--metabolites", default="NAA+NAAG,GPC+Pch,Glu,Gln,MYO,GABA,GSH,Tau,PE,GSSG")
    a = p.parse_args(argv)
    _, summary = score(a.study.expanduser(), a.output.expanduser())
    rois, mets = a.rois.split(","), a.metabolites.split(",")
    print(f"{'roi':6s} {'metabolite':10s} {'truth':>6s} {'bias':>7s} {'SD':>6s} "
          f"{'wsSD':>6s} {'repSD':>6s} {'S2-S1':>7s}  S/N")
    for s in summary:
        if s["roi"] in rois and s["metabolite"] in mets:
            print(f"{s['roi']:6s} {s['metabolite']:10s} {s['truth_ratio']:6.3f} "
                  f"{s['bias_ratio']:+7.3f} {s['sd_ratio']:6.3f} "
                  f"{s['within_subject_sd_ratio']:6.3f} {s['reported_sd_ratio']:6.3f} "
                  f"{s['mean_diff_ratio']:+7.3f}  "
                  f"{s['snr']:.0f}")
    print(f"# wrote {a.output / 'synthetic_score.csv'} and synthetic_summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
