"""Putamen tCr (mM) for the subcortical simulation's truth, from the L-BG single voxels
(RH, 2026-10-23).

The three water-referenced "SV L BG" voxels RH chose (testcsi26 svs12, 29 svs16,
35 svs12; 28 svs16 and 39 svs15 fail the spectral-quality gate) are each only
~20-27 % putamen, so their tCr is not the putamen's. Two estimates:

* **anchor style** (default; the rule that set the cortical truth's acc 9.89 mM):
  each voxel's tCr to its WM equivalent by the fixed GM/WM tCr ratio
  (:func:`mrsi_pipeline.quant.anchor.tissue_factor`, 1.3), then to the putamen
  region's own GM/WM mix (its mean over the five L-slab sessions);
* **as measured**: the voxels' mean, no tissue correction.

**Water T2 in the basal ganglia.** The water reference assumes literature GM water
T2 (``WATER_RELAX_3T``, 99 ms) for the voxel's GM, putamen included. BG water T2 is
shorter (iron); the script prints how much a shorter putamen water T2 lowers each
voxel's tCr (``--bg-water-t2``, default 65 ms, applied to the voxel's subcortical
GM share). That is a sensitivity, not a correction: neither estimate applies it.

**R2*-bounded band** (RH, 2026-10-23: "we do have water R2* differences in this
region"). Each session's putamen-minus-ACC R2* (``r2s_median`` of its L-BG and
cortical regional fits, mrsi-megre) bounds the putamen water R2 excess: R2 = 1/99 ms
+ k * dR2*, k the iron's R2 share of its R2* (R2 <= R2*, so k <= 1; k = 0.3-0.7
spans the range usually reported -- an assumption, stated, not measured). The
voxel's subcortical-GM share takes that T2; its cortical GM, WM and CSF keep theirs.

    uv run python scripts/ideal_ref/subcort_tcr.py
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from mrsi_pipeline.quant.anchor import GM_WM_TCR_RATIO, region_fraction, tissue_factor
from mrsi_pipeline.quant.relaxation import WATER_DENSITY, WATER_RELAX_3T

GUI = Path.home() / "Desktop" / "GUI_output"
VOXELS = (("testcsi26", "svs12"), ("testcsi29", "svs16"), ("testcsi35", "svs12"))
#: Each anchor session's L-BG slab and cortical (ACC) MRSI scans, for dR2*.
R2S_SCANS = {"testcsi26": ("testcsi26_6", "testcsi26_8"), "testcsi29": ("testcsi29_10", "testcsi29_12"),
             "testcsi35": ("testcsi35_6", "testcsi35_8")}
K_RANGE = (0.3, 0.5, 0.7, 1.0)
SESSIONS = ("testcsi26_6", "testcsi28_6", "testcsi29_10", "testcsi35_6", "testcsi39_6")
TCR = "Cre+PCr"


def water_att(fr: dict[str, float], te: float, gm_t2: float) -> float:
    """Signal-weighted water T2 attenuation of a GM/WM/CSF mix (T1 left out: it is the
    same in both arms of the comparison)."""
    t2 = {"gm": gm_t2, "wm": WATER_RELAX_3T["wm"][1], "csf": WATER_RELAX_3T["csf"][1]}
    w = {t: fr[t] * WATER_DENSITY[t] for t in t2}
    return sum(w[t] * math.exp(-te / t2[t]) for t in t2) / sum(w.values())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bg-water-t2", type=float, default=65.0,
                    help="putamen water T2 (ms) for the sensitivity line (default 65)")
    a = ap.parse_args()

    put = pd.concat([pd.read_csv(GUI / f"{s}_regional_results.csv").query("structure == 'put'")
                     .iloc[:1] for s in SESSIONS])
    g_put, w_put = float(put.gm_frac.mean()), float(put.wm_frac.mean())
    f_put = tissue_factor(g_put, w_put)
    print(f"putamen region over {len(put)} sessions: GM {g_put:.3f} WM {w_put:.3f} "
          f"-> f = {f_put:.3f} (GM/WM {GM_WM_TCR_RATIO:g})")
    rows = []
    for study, vox in VOXELS:
        res = pd.read_csv(GUI / f"{study}_svs_results.csv")
        r = res[(res.structure == vox) & (res.metabolite == TCR)].iloc[0]
        te = float(pd.read_csv(GUI / f"{study}_svs_voxels.csv").set_index("structure")
                   .loc[vox, "te_ms"])
        fr = {t: region_fraction(GUI, study, vox, t) for t in ("gm", "wm", "csf")}
        sub = region_fraction(GUI, study, vox, "subcort")
        f_vox = tissue_factor(fr["gm"], fr["wm"])
        wm_eq = float(r.conc_mM_af) / f_vox
        # sensitivity: the voxel's subcortical GM at the BG water T2, the rest at GM's
        gm_t2_eff = 1.0 / ((sub / fr["gm"]) / a.bg_water_t2
                           + (1 - sub / fr["gm"]) / WATER_RELAX_3T["gm"][1]) if fr["gm"] else 99.0
        t2_scale = water_att(fr, te, gm_t2_eff) / water_att(fr, te, WATER_RELAX_3T["gm"][1])
        rows.append(dict(voxel=f"{study} {vox}", put=region_fraction(GUI, study, vox, "put"),
                         gm=fr["gm"], wm=fr["wm"], csf=fr["csf"], subcort=sub,
                         quality_pass=r.quality_pass, crlb=r.crlb_af,
                         tcr_mM=float(r.conc_mM_af), wm_equiv=wm_eq, put_tcr=wm_eq * f_put,
                         bg_t2_scale=t2_scale))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    sd = lambda s: float(s.std(ddof=1))  # noqa: E731
    print(f"\nanchor style (default): putamen tCr = {t.put_tcr.mean():.2f} mM "
          f"(SD {sd(t.put_tcr):.2f}, n={len(t)})")
    w75 = pd.concat([pd.read_csv(GUI / f"{s}_regional_results.csv").query("structure == 'wm75'")
                     .iloc[:1] for s in SESSIONS])
    f_w75 = tissue_factor(float(w75.gm_frac.mean()), float(w75.wm_frac.mean()))
    print(f"slab wm75 (GM {w75.gm_frac.mean():.3f} WM {w75.wm_frac.mean():.3f}, f {f_w75:.3f}): "
          f"tCr = {t.wm_equiv.mean() * f_w75:.2f} mM (anchor style)")
    print(f"as measured:            voxel mean  = {t.tcr_mM.mean():.2f} mM "
          f"(SD {sd(t.tcr_mM):.2f})")
    print(f"sensitivity: putamen water T2 {a.bg_water_t2:g} ms (not {WATER_RELAX_3T['gm'][1]:g}) "
          f"would scale these by {t.bg_t2_scale.mean():.3f} "
          f"-> anchor style {t.put_tcr.mean() * t.bg_t2_scale.mean():.2f} mM")
    r2s_band(t, f_put)
    return 0


def regional_r2s(scan: str, region: str) -> float:
    t = pd.read_csv(GUI / f"{scan}_regional_results.csv")
    return float(t.loc[t.structure == region, "r2s_median"].iloc[0])


def r2s_band(t: pd.DataFrame, f_put: float) -> None:
    gm_r2 = 1000.0 / WATER_RELAX_3T["gm"][1]
    print(f"\nR2*-bounded water-T2 band (GM water R2 {gm_r2:.2f}/s; putamen R2 = that + k dR2*):")
    out = {k: [] for k in K_RANGE}
    for r in t.itertuples():
        study, vox = r.voxel.split()
        sub_scan, cort_scan = R2S_SCANS[study]
        d = regional_r2s(sub_scan, "put") - regional_r2s(cort_scan, "acc")
        te = float(pd.read_csv(GUI / f"{study}_svs_voxels.csv").set_index("structure")
                   .loc[vox, "te_ms"])
        fr = dict(gm=r.gm, wm=r.wm, csf=r.csf)
        share = r.subcort / r.gm if r.gm else 0.0
        line = f"  {r.voxel}: dR2* {d:+.1f}/s (put {regional_r2s(sub_scan, 'put'):.1f}, acc " \
               f"{regional_r2s(cort_scan, 'acc'):.1f})"
        for k in K_RANGE:
            t2_put = 1000.0 / (gm_r2 + k * d)
            gm_t2 = 1.0 / (share / t2_put + (1 - share) / WATER_RELAX_3T["gm"][1])
            scale = water_att(fr, te, gm_t2) / water_att(fr, te, WATER_RELAX_3T["gm"][1])
            out[k].append(r.put_tcr * scale)
            line += f" | k {k:g}: T2 {t2_put:.0f} ms x{scale:.3f}"
        print(line)
    for k in K_RANGE:
        v = pd.Series(out[k])
        print(f"  k {k:g}: putamen tCr {v.mean():.2f} mM (SD {v.std(ddof=1):.2f}; anchor style "
              f"{t.put_tcr.mean():.2f} uncorrected)")


if __name__ == "__main__":
    raise SystemExit(main())
