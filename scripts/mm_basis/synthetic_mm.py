"""MM models on the 8-subject synthetic cortical study (RH, 2026-10-17).

The ground-truth comparison (``compare_mm.py`` part A + ``ideal_ref/background_nomm.py``)
ranked, by mean |bias|: no MM/lipid basis 0.038, split MM20 0.040, LCModel's
simulated MM 0.044, measured MM 0.048. Here the two leaders and the default are
run on the full synthetic study: every session's regional spectra
(``~/Desktop/synthetic_cortical_out/<session>_regions/*.RAW``, recon defaults with
per-coil ECC off) refitted with each model and scored as ``mrsi-synth-score``
does (truth = GM/WM truths mixed by the ROI's reported fractions; ratio to tCr):

* ``default`` -- LCModel's simulated MM09-MM20 + lipids (refitted here too, so
  all three share the identical fitting path);
* ``nomm``    -- every MM and lipid term omitted (``background_nomm.no_mm``);
* ``split4``  -- MM20 split into 2.08 / 2.25 / 1.95 / 3.0 terms.

Bias, SD across sessions, within-subject SD (sqrt(mean d^2 / 2)) and mean
reported SD per ROI and metabolite.

    uv run --extra imaging python scripts/mm_basis/synthetic_mm.py
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ideal_ref"))
import background_nomm  # noqa: E402
import compare_mm  # noqa: E402
import ideal_reference as ir  # noqa: E402

from mrsi_pipeline.synthetic.score import roi_truth, scored, summarise  # noqa: E402

STUDY = Path("~/Desktop/synthetic_cortical").expanduser()
OUTPUT = Path("~/Desktop/synthetic_cortical_out").expanduser()
WORK = Path("~/Desktop/mm_synthetic").expanduser()
ROIS = ("acc", "wm75", "supfront", "rmidfront")
VARIANTS = ("default", "nomm", "split4")
SHOW = ("GABA", "Glu", "Gln", "Glu+Gln", "GSH", "NAA+NAAG", "MYO", "GPC+Pch")


def control(text: str, v: str) -> str:
    return background_nomm.no_mm(text) if v == "nomm" else compare_mm.variant(text, v)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    manifests = {m["session"]: m for m in
                 (json.loads(p.read_text()) for p in sorted(STUDY.glob("*/session_manifest.json")))}
    fractions = {}
    for s in manifests:
        for r in csv.DictReader(open(OUTPUT / f"{s}_regional_results_all.csv")):
            fractions[(s, r["structure"])] = (float(r["gm_frac"]), float(r["wm_frac"]))
    jobs = [(s, roi, v) for s in manifests for roi in ROIS for v in VARIANTS
            if (OUTPUT / f"{s}_regions" / f"{s}_{roi}.RAW").exists()]

    def one(job):
        s, roi, v = job
        base = OUTPUT / f"{s}_regions" / f"{s}_{roi}"
        work = WORK / v
        work.mkdir(exist_ok=True)
        stem = work / f"{s}_{roi}"
        Path(f"{stem}.RAW").write_bytes(Path(f"{base}.RAW").read_bytes())
        text = control(Path(f"{base}.CONTROL").read_text(), v)
        tab = ir.run(ir.edit(text, stem, stem.name, truth=False), stem, pdf=False)
        return job, tab

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(one, jobs))

    pairs = {}
    for e in json.loads((STUDY / "study_manifest.json").read_text())["sessions"]:
        pairs.setdefault(e["subject"], {})[e["visit"]] = e["session"]
    pairs = {k: (v[1], v[2]) for k, v in pairs.items()}
    out_rows = []
    for v in VARIANTS:
        rows = []
        for (s, roi, var), tab in results:
            if var != v:
                continue
            g, w = fractions[(s, roi)]
            m = manifests[s]
            for c in tab.concentrations:
                if not scored(c.metabolite):
                    continue
                t_ratio, t_mm = roi_truth(m["gm_mM"], m["wm_mM"], g, w, c.metabolite)
                rows.append(dict(session=s, roi=roi, metabolite=c.metabolite, gm_frac=g,
                                 wm_frac=w, snr=tab.snr, fwhm=tab.fwhm_ppm,
                                 truth_ratio=t_ratio, est_ratio=c.ratio,
                                 bias_ratio=c.ratio - t_ratio,
                                 reported_sd_ratio=(c.ratio * c.pct_sd / 100
                                                    if c.pct_sd < 999 else np.nan),
                                 truth_mM=t_mm, est_mM=np.nan, bias_mM=np.nan))
        for x in summarise(rows, pairs):
            out_rows.append(dict(variant=v, **x))
    with open(WORK / "synthetic_mm_summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        wr.writeheader()
        wr.writerows(out_rows)

    get = {(x["variant"], x["roi"], x["metabolite"]): x for x in out_rows}
    for roi in ROIS:
        print(f"--- {roi}: bias (within-subject SD) [reported SD], ratio to tCr; "
              f"S/N {get[('default', roi, 'NAA+NAAG')]['snr']:.0f}")
        print(f"  {'':9s}" + "".join(f"{v:>26s}" for v in VARIANTS))
        for m in SHOW:
            cells = []
            for v in VARIANTS:
                x = get.get((v, roi, m))
                cells.append("-" if x is None else
                             f"{x['bias_ratio']:+.3f} ({x['within_subject_sd_ratio']:.3f}) "
                             f"[{x['reported_sd_ratio']:.3f}]")
            print(f"  {m:9s}" + "".join(f"{c:>26s}" for c in cells))
    print("--- mean |bias| over ROIs " + ", ".join(ROIS))
    print(f"  {'':9s}" + "".join(f"{m:>9s}" for m in SHOW) + "      all")
    for v in VARIANTS:
        vals = [np.mean([abs(get[(v, r, m)]["bias_ratio"]) for r in ROIS if (v, r, m) in get])
                for m in SHOW]
        print(f"  {v:9s}" + "".join(f"{x:9.3f}" for x in vals) + f"  {np.mean(vals):7.3f}")


if __name__ == "__main__":
    main()
