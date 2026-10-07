"""SVS tCr anchor schematic for the manual, from testcsi35 (V4) real data.

Writes the separate panel images (for the editable PPTX) and the assembled figure:
  anchor_svs_seg.png      the ACC voxel on the segmentation (the study's own figure)
  anchor_svs_comp.png     its composition: GM / WM / CSF and the named structures
  anchor_svs_fit.png      its water-referenced LCModel fit (cropped LCModel page)
  anchor_mrsi_seg.png     the MRSI grid on the segmentation, ACC-region cells shaded
  anchor_mrsi_fit.png     the ACC regional LCModel fit (cropped LCModel page)
  anchor_schematic.png    all of it, with the arithmetic, for the manual
Every number is read from the output tables, not typed in.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from _common import ANCHOR, DATA_ROOT, GUI_OUTPUT as OUT_ROOT

STUDY = DATA_ROOT / "testcsi35"
SCAN, VOXEL, REGION, EXAM = "testcsi35_8", "svs15", "acc", "25838"
OUT = ANCHOR
OUT.mkdir(parents=True, exist_ok=True)


def rows(path):
    return list(csv.DictReader(open(path)))


# --- numbers -------------------------------------------------------------
comp = {r["region"]: r["fraction"] for r in rows(OUT_ROOT / f"testcsi35_{VOXEL}_composition.csv")
        if r.get("fraction") not in (None, "")}
f = lambda k: float(comp[k])
svs = {r["metabolite"]: r for r in rows(OUT_ROOT / "testcsi35_svs_results.csv")
       if r["structure"] == VOXEL}
reg = {r["metabolite"]: r for r in rows(OUT_ROOT / f"{SCAN}_regional_results_all.csv")
       if r["structure"] == REGION}
t = reg["Cre+PCr"]
svs_gm = f("gm") / (f("gm") + f("wm"))
reg_gm = float(t["gm_frac"]) / (float(t["gm_frac"]) + float(t["wm_frac"]))
factor = (1 + 0.3 * reg_gm) / (1 + 0.3 * svs_gm)
svs_tcr_af = float(svs["Cre+PCr"]["conc_af"])
svs_tcr_mm = float(svs["Cre+PCr"]["conc_mM_af"])
reg_tcr_af = float(t["conc_af_est"])
reg_tcr_mm = float(t["anchor_tCr_mM"])
assert abs(svs_tcr_af * factor - reg_tcr_af) < 0.02, (svs_tcr_af * factor, reg_tcr_af)
N = dict(acc_pct=100 * f("acc"), gm=f("gm"), wm=f("wm"), csf=f("csf"),
         svs_gm=svs_gm, reg_gm=reg_gm, factor=factor, svs_tcr_af=svs_tcr_af,
         svs_tcr_mm=svs_tcr_mm, reg_tcr_af=reg_tcr_af, reg_tcr_mm=reg_tcr_mm,
         reg_gm_frac=float(t["gm_frac"]), reg_wm_frac=float(t["wm_frac"]),
         reg_csf_frac=float(t["csf_frac"]),
         naa_mm=float(reg["NAA+NAAG"]["conc_mM_est"]), glu_mm=float(reg["Glu"]["conc_mM_est"]),
         anchor=t["anchor"])
(OUT / "anchor_numbers.json").write_text(json.dumps(N, indent=2))
print(json.dumps(N, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- 1. the voxel on the segmentation: the study's own figure ------------
Image.open(OUT_ROOT / f"{EXAM}_figures/{EXAM}_{VOXEL}_seg.png").convert("RGB").save(
    OUT / "anchor_svs_seg.png")

# --- 2. composition ------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.2, 2.6), layout="constrained")
parts = [("GM", f("gm"), "#7f6fb3"), ("WM", f("wm"), "#d9d9d9"), ("CSF", f("csf"), "#7fb3d5")]
left = 0.0
for name, v, c in parts:
    ax.barh(1, v, left=left, color=c, edgecolor="k", lw=0.5)
    ax.text(left + v / 2, 1, f"{name}\n{100 * v:.0f}%", ha="center", va="center", fontsize=8)
    left += v
named = [(k, f(k)) for k in ("acc", "supfront", "pcc") if k in comp and f(k) > 0.005]
left = 0.0
for k, v in named:
    ax.barh(0, v, left=left, color="#2e9e6b" if k == "acc" else "#b5d9c4", edgecolor="k", lw=0.5)
    if v > 0.12:                      # label only what fits; the rest goes below
        ax.text(left + v / 2, 0, f"{k}\n{100 * v:.0f}%", ha="center", va="center",
                fontsize=8, color="w" if k == "acc" else "k")
    left += v
small = ", ".join(f"{k} {100 * v:.0f}%" for k, v in named if v <= 0.12)
if small:
    ax.text(left + 0.02, 0, small, ha="left", va="center", fontsize=7.5)
ax.set_yticks([1, 0], ["tissue", "structures"], fontsize=8)
ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"], fontsize=7)
ax.set_title(f"{VOXEL} composition (gm′ = {svs_gm:.2f})", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig(OUT / "anchor_svs_comp.png", dpi=200); plt.close(fig)


# --- 3 & 5. LCModel fits, cropped to the spectrum ------------------------
def crop_fit(src, dst):
    im = Image.open(src).convert("RGB")
    im.crop((90, 225, 1225, 1205)).save(dst)


crop_fit(OUT_ROOT / f"testcsi35_svs/testcsi35_{VOXEL}.png", OUT / "anchor_svs_fit.png")
crop_fit(OUT_ROOT / f"{SCAN}_regions/{SCAN}_{REGION}.png", OUT / "anchor_mrsi_fit.png")

# --- 4. MRSI grid on the segmentation, the region's cells shaded ---------
from mrsi_pipeline.imaging.dicom import load_dicom_series
from mrsi_pipeline.imaging.discover import discover_exam_inputs
from mrsi_pipeline.imaging.figures import render_panel_E
from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
from mrsi_pipeline.io.sources import resolve_data_dir, staged_mrsi_pfiles
from mrsi_pipeline.segmentation.project import load_label_volume

_s, staged, _ = resolve_data_dir(STUDY)
pfile = dict(staged_mrsi_pfiles(staged))["8"]
geom = read_mrsi_geometry(pfile)
t1 = load_dicom_series(discover_exam_inputs(staged, EXAM).t1)
labels = load_label_volume(OUT_ROOT / "testcsi35_seg/testcsi35/mri/aparc.DKTatlas+aseg.deep.mgz")
fig, info = render_panel_E(t1, labels, geom, title="")
ax = fig.axes[0]
plane = info["plane"] if isinstance(info, dict) and "plane" in info else None
weights = {int(r["mask_value"]): float(r["weight"])
           for r in rows(OUT_ROOT / f"{SCAN}_regions/{SCAN}_{REGION}_weights.csv")
           if str(r.get("included")) == "True"}
from matplotlib.patches import Polygon
cells = geom.analyzed_indices()
wmax = max(weights.values())
for mv, (ix, iy) in enumerate(cells, start=1):
    if mv in weights and plane is not None:
        uv = plane.world_to_pixel(geom.cell_corners(ix, iy))
        ax.add_patch(Polygon(uv, closed=True, facecolor="#ff3b30",
                             alpha=0.15 + 0.55 * weights[mv] / wmax, edgecolor="#ff3b30", lw=0.6))
ax.set_title(f"{SCAN}: {REGION} region, {len(weights)} cells (shade = weight)", fontsize=9)
fig.savefig(OUT / "anchor_mrsi_seg.png", dpi=160); plt.close(fig)
print("plane found:", plane is not None)
