"""Score MRSpecLAB (from per-coil data) against SpectroSurfer on the sim_cortical 5 x 5 (RH, 2026-11-30).

Inputs (``~/Desktop/ideal_ref/sim_cortical_nifti/mrspeclab_coils``):

* ``inputs/<scan>/voxels.json``: the 25 acquired voxels MRSpecLAB was given, with
  their sub-voxel footprints and GM/WM fractions (``mrspeclab_grid_from_coils.py``);
* ``mrspeclab_<arm>_fits.csv``: its own chain (adaptive combination, alignment, ECC,
  bad-average removal, averaging) + LCModel per voxel (``mrspeclab_run.py coils``):
  ``matched`` (our basis + our control), ``default`` (its basis + control),
  ``matched_zp`` (+ its time-domain ZeroPadding node);
* ``spectrosurfer_<default|prewhiten>/``: our recon + fits on the same P-files
  (``spectrosurfer_box5.sh``): per sub-voxel, and the pre-fit regional sum ``box5``
  over the 5 x 5's footprint.

Truth: the cortical truth set mixed by each voxel's (or region's) GM/WM fractions
(``synthetic.score.roi_truth``), as ratio to tCr.

Per arm and metabolite (ratio to tCr):
* **per voxel** (25 per series): bias = mean(est - truth); SD = SD(est - truth) over
  voxels; reported = median of ratio x %SD; honesty = reported / SD. SpectroSurfer's
  per-voxel arm is its sub-voxel at ``2a`` (where the zero-filled grid keeps the acquired
  sample) -- 32 x 32 Fermi + post-ZF ECC, not the bare acquired voxel;
* **region**: MRSpecLAB has no pre-fit sum, so its region is the mean of its 25 voxel
  ratios (reported SE = sqrt(sum reported^2) / 25, which assumes independence);
  SpectroSurfer's is the ``box5`` fit, with LCModel's %SD (its SE).

    uv run --extra imaging python scripts/benchmark/score_mrspeclab_grid.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mrsi_pipeline.synthetic.score import roi_truth
from mrsi_pipeline.synthetic.study import load_truth_set

ROOT = Path("~/Desktop/ideal_ref/sim_cortical_nifti/mrspeclab_coils").expanduser()
SERIES = tuple(int(x) for x in __import__("os").environ.get("SERIES", "8 9 10 11 12 13").split())
#: shown -> LCModel parts (MRSpecLAB's CSV uses the renamed Osprey vocabulary: second tuple)
SHOW = {"tNAA": (("NAA", "NAAG"), ("NAA", "NAAG")), "tCho": (("GPC", "Pch"), ("GPC", "PCh")),
        "Glu": (("Glu",), ("Glu",)), "Gln": (("Gln",), ("Gln",)), "Glx": (("Glu", "Gln"), ("Glu", "Gln")),
        "mI": (("MYO",), ("mI",)), "GABA": (("GABA",), ("GABA",)), "GSH": (("GSH",), ("GSH",))}
TRUTH_NAME = {"tNAA": "NAA+NAAG", "tCho": "GPC+Pch", "Glu": "Glu", "Gln": "Gln", "Glx": "Glu+Gln",
              "mI": "MYO", "GABA": "GABA", "GSH": "GSH"}
MSL_ARMS = {"matched": "MRSpecLAB, our basis + control", "default": "MRSpecLAB default",
            "matched_zp": "MRSpecLAB, our basis + control + ZeroPadding",
            "matched_selfwref": "MRSpecLAB, our basis + control, own signal as water ref (ECC on; off label)"}
SS_ARMS = {"default": "SpectroSurfer", "prewhiten": "SpectroSurfer, prewhitened"}


def _ratio(conc: dict, parts, tcr) -> float:
    return sum(conc.get(p, 0.0) for p in parts) / sum(conc.get(p, 0.0) for p in tcr)


def _sd(conc: dict, sd: dict, parts) -> float:
    """Reported SD of a sum: LCModel %SD combined in quadrature (no covariance)."""
    v = [conc.get(p, 0.0) * sd.get(p, np.nan) / 100 for p in parts]
    return float(np.sqrt(np.nansum(np.square(v)))) if not all(np.isnan(v)) else np.nan


def truth(t, g, w, show):
    return roi_truth(t["gm"].mM, t["wm"].mM, g, w, TRUTH_NAME[show])[0]


def mrspeclab_voxels(arm, scan, vox, t) -> list[dict]:
    f = pd.read_csv(ROOT / f"mrspeclab_{arm}_fits.csv")
    f = f[f.condition == scan]
    rows = []
    for v in vox:
        idx = v["acq_row"] * 1000 + v["acq_col"]
        g = f[f.draw == idx]
        conc = dict(zip(g.metabolite, g.amplitude))
        sd = dict(zip(g.metabolite, g.relCRLB * 100))
        if not conc:
            continue
        tc = conc.get("Cr", 0) + conc.get("PCr", 0)
        for show, (_lc, parts) in SHOW.items():
            r = _ratio(conc, parts, ("Cr", "PCr"))
            rows.append(dict(voxel=v["name"], metabolite=show, est=r, truth=truth(t, v["gm"], v["wm"], show),
                             reported=_sd(conc, sd, parts) / tc if tc else np.nan))
    return rows


def spectrosurfer_voxels(arm, scan, vox, t) -> list[dict]:
    g = pd.read_csv(ROOT / f"spectrosurfer_{arm}" / f"{scan}_r_subcort.csv", skipinitialspace=True)
    g.columns = [c.strip() for c in g.columns]
    rows = []
    for v in vox:
        r = g[(g.Row == v["sub_row"]) & (g.Col == v["sub_col"])]
        if r.empty:
            continue
        r = r.iloc[0]
        names = [c for c in g.columns if c not in ("Col", "Row") and "%SD" not in c and "/" not in c]
        conc = {n: float(r[n]) for n in names}
        sd = {n: float(r[f"{n} %SD"]) for n in names if f"{n} %SD" in g.columns}
        tc = conc["Cre"] + conc["PCr"]
        for show, (parts, _o) in SHOW.items():
            rows.append(dict(voxel=v["name"], metabolite=show, est=_ratio(conc, parts, ("Cre", "PCr")),
                             truth=truth(t, v["gm"], v["wm"], show), reported=_sd(conc, sd, parts) / tc))
    return rows


def spectrosurfer_region(arm, scan, t) -> list[dict]:
    from mrsi_pipeline.lcmodel.tab import parse_tab
    reg = pd.read_csv(ROOT / f"spectrosurfer_{arm}" / f"{scan}_regional_results_all.csv")
    b = reg[reg.structure == "box5"].iloc[0]
    tab = parse_tab(next((ROOT / f"spectrosurfer_{arm}" / f"{scan}_regions").glob(f"{scan}_box5.tab")))
    conc = {x.metabolite: x.concentration for x in tab.concentrations}
    sd = {x.metabolite: x.pct_sd for x in tab.concentrations}
    tc = conc["Cre"] + conc["PCr"]
    out = []
    for show, (parts, _o) in SHOW.items():
        out.append(dict(metabolite=show, est=_ratio(conc, parts, ("Cre", "PCr")),
                        truth=truth(t, b.gm_frac, b.wm_frac, show), reported_se=_sd(conc, sd, parts) / tc,
                        snr=float(tab.snr), fwhm=float(tab.fwhm_ppm)))
    return out


def main() -> int:
    t = load_truth_set("cortical")
    vox_rows, reg_rows = [], []
    for s in SERIES:
        scan = f"sim_cortical_{s}"
        man = json.loads((ROOT / "inputs" / scan / "voxels.json").read_text())
        desc = json.loads((Path("~/Desktop/GUI_output").expanduser() / f"{scan}_recon_manifest.json")
                          .read_text())["quality_gate"]["series_desc"]
        cond = desc.split("sim ")[-1]
        vox = man["voxels"]
        arms = [(lab, mrspeclab_voxels(k, scan, vox, t)) for k, lab in MSL_ARMS.items()
                if (ROOT / f"mrspeclab_{k}_fits.csv").exists()]
        arms += [(lab, spectrosurfer_voxels(k, scan, vox, t)) for k, lab in SS_ARMS.items()
                 if (ROOT / f"spectrosurfer_{k}" / f"{scan}_r_subcort.csv").exists()]
        for lab, rows in arms:
            df = pd.DataFrame(rows)
            for show, d in df.groupby("metabolite", sort=False):
                e = d.est - d.truth
                vox_rows.append(dict(series=s, condition=cond, arm=lab, metabolite=show, n=len(d),
                                     bias=e.mean(), sd=e.std(ddof=1), reported=d.reported.median(),
                                     honesty=d.reported.median() / e.std(ddof=1)))
                if lab.startswith("MRSpecLAB"):
                    reg_rows.append(dict(series=s, condition=cond, arm=lab + " (mean of 25 fits)",
                                         metabolite=show, est=d.est.mean(), truth=d.truth.mean(),
                                         error=d.est.mean() - d.truth.mean(),
                                         reported_se=np.sqrt((d.reported ** 2).sum()) / len(d)))
        for k, lab in SS_ARMS.items():
            if (ROOT / f"spectrosurfer_{k}" / f"{scan}_regional_results_all.csv").exists():
                for r in spectrosurfer_region(k, scan, t):
                    reg_rows.append(dict(series=s, condition=cond, arm=lab + " (box5 pre-fit sum)",
                                         metabolite=r["metabolite"], est=r["est"], truth=r["truth"],
                                         error=r["est"] - r["truth"], reported_se=r["reported_se"],
                                         snr=r["snr"], fwhm=r["fwhm"]))
    v = pd.DataFrame(vox_rows)
    r = pd.DataFrame(reg_rows)
    r["z"] = r.error / r.reported_se
    v.to_csv(ROOT / "score_voxels.csv", index=False)
    r.to_csv(ROOT / "score_region.csv", index=False)
    pd.set_option("display.width", 200)
    print(v.groupby(["arm", "metabolite"], sort=False)[["bias", "sd", "reported", "honesty"]].mean()
          .round(3).unstack("metabolite").to_string())
    print()
    print(r.groupby(["arm", "metabolite"], sort=False)[["error"]].agg(["mean", lambda x: np.abs(x).max()])
          .round(3).unstack("metabolite").to_string())
    print(r.groupby("arm", sort=False).z.apply(lambda z: np.sqrt(np.mean(z ** 2))).round(2).to_string())
    print("wrote", ROOT / "score_voxels.csv", ROOT / "score_region.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
