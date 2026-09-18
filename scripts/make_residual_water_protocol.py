"""Build the residual-water test protocol as a styled .docx.

The document is a generated artifact (``*.docx``/``*.png`` are gitignored, like the
manual and the wsupp write-up); this script is its source. It re-measures the
default vs modified acquisitions with :mod:`mrsi_pipeline.residual_water` and
regenerates the figure, so a single command reproduces the whole deliverable and
the tables can never drift from the tool::

    uv run --with python-docx python scripts/make_residual_water_protocol.py

``python-docx`` is not a pipeline dependency -- it is pulled in only to author the
document, via ``uv run --with``. The measurement needs the ``imaging`` extra (recon)
and the study's P-files; point ``--study`` at the acquisition and ``--segmentation``
at its output dir (with ``<scan>_percentages_gm/wm/subcort.txt`` from ``mrsi-segment``).
Defaults are the first 3t2 test (troy_3t2_csf_null_9_14_26). Reconstructing both
MRSI runs takes a minute or two.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from mrsi_pipeline.residual_water import (
    _plot_mrsi, csf_fraction_grid, csf_slope,
    measure_mrsi_residual_water, measure_svs_residual_water,
)
from mrsi_pipeline.io.segmentation_txt import parse_segmentation_txt
from mrsi_pipeline.wsupp.model import SCHEMES, T1_3T, worst_case_stats
from mrsi_pipeline.wsupp.cli import _plot as _wsupp_plot

REPO = Path(__file__).resolve().parent.parent
DEFAULT_STUDY = Path("/Users/ralphh/Desktop/troy_3t2_csf_null_9_14_26")

# --- second test: harder-than-hard flips (3t2, 18 Sep 2026) ----------------
# Same slaser_null_csf sequence, TR 2000 / TE 30, delays re-measured on 3t2
# (SCHEMES["VAPOR"]). Two flip sets, both compiled into the sequence and labelled
# by scan order (default first, harder-than-hard second):
HARD_STUDY = Path("/Users/ralphh/Desktop/MRS_data/troy_3t2_csf_null_9_18_26")
HARD_SEG_ROOT = Path("/Users/ralphh/Desktop/GUI_output")
HARD_MRSI_SCAN = "troy_3t2_csf_null_9_18_26_8_1"   # oblique CSI default run (geometry + seg)
FLIPS_DEFAULT = [60.0, 60.0, 106.7, 60.0, 95.1, 60.0, 106.7, 106.7]
FLIPS_HARD = [97.9, 175.0, 96.0, 165.8, 33.4, 56.7, 165.1, 53.4]

INK = RGBColor(0x1A, 0x1A, 0x1A); ACCENT = RGBColor(0x1F, 0x4E, 0x79)
MUTED = RGBColor(0x5A, 0x5A, 0x5A); WHITE = RGBColor(0xFF, 0xFF, 0xFF)


# --- styling helpers -------------------------------------------------------
def shade(el, fill):
    s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), fill); el.append(s)


def run(p, t, *, size=10.5, color=INK, bold=False, italic=False, font="Calibri"):
    r = p.add_run(t); r.font.size = Pt(size); r.font.color.rgb = color
    r.bold = bold; r.italic = italic; r.font.name = font; return r


def para(doc, *, after=7, before=0, line=1.15):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_after = Pt(after); pf.space_before = Pt(before); pf.line_spacing = line
    return p


def heading(doc, t):
    p = para(doc, before=12, after=4); run(p, t, size=13, color=ACCENT, bold=True); return p


def code(doc, t):
    p = para(doc, after=2, line=1.1); shade(p._p.get_or_add_pPr(), "F2F4F7")
    run(p, t, size=9, color=RGBColor(0x23, 0x30, 0x3D), font="Consolas"); return p


def bullet(doc):
    p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12; return p


def table(doc, rows, widths):
    t = doc.add_table(rows=0, cols=len(widths)); t.alignment = WD_TABLE_ALIGNMENT.LEFT
    for ri, vals in enumerate(rows):
        cells = t.add_row().cells
        for ci, v in enumerate(vals):
            c = cells[ci]; c.width = widths[ci]
            cp = c.paragraphs[0]; cp.paragraph_format.space_after = Pt(2); cp.paragraph_format.space_before = Pt(2)
            head = ri == 0
            run(cp, v, size=9 if head else 9.5, color=WHITE if head else INK, bold=head)
            if head:
                shade(c._tc.get_or_add_tcPr(), "1F4E79")
            elif ri % 2 == 0:
                shade(c._tc.get_or_add_tcPr(), "F4F7FB")
    return t


def sci6(x: float) -> str:
    """Amplitude in units of 1e6, e.g. 3.11e6 -> '3.11×10⁶'."""
    return f"{x / 1e6:.2f}×10⁶"


def slope6(x: float) -> str:
    return f"{x / 1e6:+.2f}×10⁶"


# --- measurement -----------------------------------------------------------
def measure(study: Path, svs_pair, mrsi_pair, seg: Path, fig_out: Path) -> dict:
    """Re-measure both acquisitions and regenerate the figure; return the numbers."""
    svs = [measure_svs_residual_water(study / f) for f in svs_pair]
    mrsi = [measure_mrsi_residual_water(study / f) for f in mrsi_pair]
    csf = csf_fraction_grid(seg, mrsi[0].grid)
    _plot_mrsi(mrsi, ["default", "modified"], fig_out, csf)

    rich, paren = csf > 0.5, csf < 0.5
    good = np.isfinite(csf)
    x = csf[good]
    out = {"svs": [r.residual_pct for r in svs], "mrsi": []}
    for m in mrsi:
        y = m.water_iu[good]
        slope, r = csf_slope(m.water_iu, csf)
        out["mrsi"].append({
            "iu_med": float(np.median(m.water_iu)),
            "naa_med": float(np.median(m.naa_iu)),
            "over_naa": float(np.median(m.water_over_naa)),
            "csf_rich": float(np.median(m.water_iu[rich])) if rich.any() else float("nan"),
            "paren": float(np.median(m.water_iu[paren])) if paren.any() else float("nan"),
            "slope": slope, "r": r,
            "paren_lo": float(y[x < 0.1].mean()),   # parenchyma end of the slope
            "csf_hi": float(y[x > 0.8].mean()),     # deep-CSF end of the slope
        })
    d, mod = out["mrsi"]
    out["naa_scale"] = mod["naa_med"] / d["naa_med"]
    out["iu_ratio"] = mod["iu_med"] / d["iu_med"]
    out["slope_factor"] = mod["slope"] / d["slope"]
    out["falloff_pct"] = 100.0 * (1.0 - mod["csf_hi"] / mod["paren_lo"])
    out["grid"] = (mrsi[0].grid.n_rows, mrsi[0].grid.n_cols)
    return out


def _csf_grid_for(seg_root: Path, scan_id: str, grid) -> np.ndarray:
    """CSF fraction over ``grid`` from one scan's ``_percentages_*.txt``.

    Like :func:`csf_fraction_grid`, but keyed on the exact ``scan_id`` so it works
    against the shared ``GUI_output`` root that holds several studies' files at once
    (a bare ``*_percentages_gm.txt`` glob there is ambiguous).
    """
    def load(token: str):
        f = seg_root / f"{scan_id}_percentages_{token}.txt"
        if not f.exists():
            raise SystemExit(f"error: {f} not found")
        return parse_segmentation_txt(f)

    total = load("gm").add(load("wm"), fill_value=0.0).add(load("subcort"), fill_value=0.0)
    csf = (1.0 - total).clip(lower=0.0, upper=1.0)
    out = np.full((grid.n_rows, grid.n_cols), np.nan)
    for i in range(grid.n_rows):
        for j in range(grid.n_cols):
            mv = i * grid.n_cols + j + 1
            if mv in csf.index:
                out[i, j] = float(csf.loc[mv])
    return out


def measure_hard(study: Path, seg_root: Path, mrsi_scan: str, fig_out: Path) -> dict:
    """Measure the harder-than-hard test: PCC + ACC single voxels and the oblique CSI."""
    svs = lambda f: measure_svs_residual_water(study / f).residual_pct
    out = {
        "pcc": (svs("P20480.7"), svs("P20992.7")),          # default, harder
        "acc": (svs("P24064.7"), svs("P24576.7")),          # default, harder
        "acc_badshim": svs("P23040.7"),                     # series 4, moved after bad shim
    }
    mrsi = [measure_mrsi_residual_water(study / f) for f in ("P27648.7", "P28160.7")]
    csf = _csf_grid_for(seg_root, mrsi_scan, mrsi[0].grid)
    _plot_mrsi(mrsi, ["default", "harder"], fig_out, csf)

    rich, paren = csf > 0.5, csf < 0.5
    good = np.isfinite(csf)
    x = csf[good]
    rows = []
    for m in mrsi:
        y = m.water_iu[good]
        slope, r = csf_slope(m.water_iu, csf)
        rows.append({
            "iu_med": float(np.median(m.water_iu)),
            "naa_med": float(np.median(m.naa_iu)),
            "over_naa": float(np.median(m.water_over_naa)),
            "csf_rich": float(np.median(m.water_iu[rich])) if rich.any() else float("nan"),
            "paren": float(np.median(m.water_iu[paren])) if paren.any() else float("nan"),
            "slope": slope, "r": r,
            "paren_lo": float(y[x < 0.1].mean()),
            "csf_hi": float(y[x > 0.8].mean()) if (x > 0.8).any() else float("nan"),
        })
    d, mod = rows
    out["mrsi"] = rows
    out["naa_scale"] = mod["naa_med"] / d["naa_med"]
    out["iu_ratio"] = mod["iu_med"] / d["iu_med"]
    out["slope_factor"] = mod["slope"] / d["slope"]
    out["grid"] = (mrsi[0].grid.n_rows, mrsi[0].grid.n_cols)
    out["n_csf_rich"] = int(rich.sum())
    out["n_good"] = int(good.sum())
    return out


def predicted_vapor() -> dict:
    """mrsi-wsupp residual predictions for both flip sets (VAPOR, TR 2000).

    Nominal B1 (min/max over the literature T1 spread) plus the CSF worst corner
    over B1 +/-20% — the design's own numbers, so the table cannot drift.
    """
    vp = SCHEMES["VAPOR"]
    nominal = np.array([1.0])
    out = {}
    for key, tips in (("default", FLIPS_DEFAULT), ("hard", FLIPS_HARD)):
        nom = worst_case_stats(np.array(tips), vp, 2000.0, T1_3T, nominal)
        worst = worst_case_stats(np.array(tips), vp, 2000.0, T1_3T)  # B1 +/-20%
        out[key] = {t: (nom[t].lo, nom[t].hi) for t in ("GM", "WM", "CSF")}
        out[key]["CSF_worst"] = (worst["CSF"].lo, worst["CSF"].hi)
    return out


def wsupp_design_fig(out: Path) -> None:
    """Regenerate the residual-vs-T1 design figure (harder solid, default dashed)."""
    _wsupp_plot([("design", FLIPS_HARD)], SCHEMES["VAPOR"], 2000.0, out,
                current=("current default", FLIPS_DEFAULT))


# --- document --------------------------------------------------------------
def build(nums: dict, fig: Path, out: Path,
          hard: dict | None = None, pred: dict | None = None,
          fig_res2: Path | None = None, fig_design: Path | None = None) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin = sec.bottom_margin = Inches(0.8); sec.left_margin = sec.right_margin = Inches(0.9)
    nm = doc.styles["Normal"]; nm.font.name = "Calibri"; nm.font.size = Pt(10.5); nm.font.color.rgb = INK

    p = para(doc, after=2); run(p, "Residual-Water Test Protocol", size=20, bold=True)
    p = para(doc, after=2); run(p, "Default vs modified VAPOR — single voxel and focal MRSI", size=13, color=ACCENT)
    p = para(doc, after=5); run(p, "MRSI–LCModel pipeline   ·   mrsi-residual-water   ·   R. Hurd", size=9, color=MUTED)
    pPr = p._p.get_or_add_pPr(); pb = OxmlElement("w:pBdr"); b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "6"); b.set(qn("w:space"), "6"); b.set(qn("w:color"), "B9C6D6")
    pb.append(b); pPr.append(pb)

    heading(doc, "Purpose")
    p = para(doc)
    run(p, "The residual water each shot leaves is the eddy-current-correction (ECC) phase reference. The design "
           "keeps ")
    run(p, "2–5% residual in GM/WM and nulls CSF", bold=True)
    run(p, " (CSF water carries pulsatile phase that corrupts the reference). This protocol measures what the "
           "product and the modified per-pulse VAPOR each actually leave, so the two can be compared directly.")

    heading(doc, "Acquisitions")
    table(doc, [
        ("Acquisition", "Prescription", "Suppression"),
        ("Single voxel", "2×2×2 cm, half CSF / half tissue near frontal lobe; no OVS / sat bands. "
                         "Includes the standard unsuppressed water reference.", "default VAPOR, then modified"),
        ("Focal MRSI", "≈8:36 min; PRESS box 10×78×59 mm; 16×16, FOV 160 mm; voxel & CSI thickness 10 mm; "
                       "sited below cortex so some voxels contain CSF; no sat bands. No water-reference CSI.",
         "default VAPOR, then modified"),
    ], [Inches(1.35), Inches(4.15), Inches(1.35)])

    heading(doc, "What is measured")
    p = bullet(doc)
    run(p, "Single voxel — absolute Mz/M0. ", bold=True)
    run(p, "Residual water ÷ the acquisition's own unsuppressed water reference — exactly the 2–5% design "
           "target, and valid even in the half-CSF voxel (the reference is always acquired).")
    p = bullet(doc)
    run(p, "MRSI — per voxel, two ways. ", bold=True)
    run(p, "(a) Absolute residual water in institutional units (IU), comparable between the two scans at the "
           "same receiver gain — a NAA-scale check flags a mismatch. (b) Residual ÷ NAA. ")
    run(p, "IU is the primary read where CSF is in the box", bold=True)
    run(p, ": metabolites (incl. NAA) fall toward zero in CSF, so ÷NAA becomes ill-conditioned there.")
    p = bullet(doc)
    run(p, "Tissue split (MRSI). ", bold=True)
    run(p, "CSF = 1 − gm − wm − subcort from the segmentation. Residual water IU is reported for CSF-rich vs "
           "parenchyma voxels, and as the ")
    run(p, "within-sequence slope of residual water vs CSF fraction", bold=True)
    run(p, " — the direct test of whether a train nulls CSF. A steep negative slope (residual falling off toward "
           "CSF while parenchyma stays strong) is the CSF-null signature; it is a per-sequence quantity, so it is "
           "not confounded when the two trains leave a different overall reference amplitude.")

    heading(doc, "Analysis")
    code(doc, "mrsi-residual-water svs  --labels default modified  P_default.7 P_modified.7")
    code(doc, "mrsi-residual-water mrsi  P_default.7 P_modified.7 --labels default modified \\")
    code(doc, "    --segmentation <study_out_dir>  --out residual_map.png")

    heading(doc, "Reading the result")
    p = bullet(doc)
    run(p, "Single voxel: ", bold=True)
    run(p, "the modified VAPOR should hold the residual near the 2–5% band (a stronger, upright ECC reference) "
           "with the CSF half contributing little.")
    p = bullet(doc)
    run(p, "MRSI: ", bold=True)
    run(p, "the modified train should show a steeper negative residual-water-vs-CSF slope than default (residual "
           "falling off toward CSF), while keeping — or restoring — a healthy parenchyma reference. A flat slope "
           "means the suppression is not CSF-selective.")

    # ---- Results (measured) ----
    d, mod = nums["mrsi"]
    heading(doc, "Results — first test (3t2, 14 Sep 2026)")
    p = para(doc, after=6)
    run(p, "Study ", italic=True)
    run(p, "troy_3t2_csf_null_9_14_26", italic=True, font="Consolas", size=9.5)
    run(p, " (SIGNA Premier 3T, sLASER probe-sl_v1, TR 2000 / TE 30). The two runs of each acquisition carry no "
           "distinguishing header field — the modified train is compiled into the sequence — so they are labelled "
           "by scan order (default first, modified second). The data corroborate this: the modified run is the "
           "one that shows the CSF-null signature.", italic=True)

    p = para(doc, after=3); run(p, "Single voxel (Mz/M0)", bold=True, size=11)
    table(doc, [
        ("Sequence", "Residual water (Mz/M0)", "Reading"),
        ("default", f"{nums['svs'][0]:.2f}%", "below the 2–5% band — over-suppressed, weak ECC reference"),
        ("modified", f"{nums['svs'][1]:.2f}%", "at the band edge — reference restored"),
    ], [Inches(1.2), Inches(1.9), Inches(3.75)])

    gr = nums["grid"]
    p = para(doc, before=8, after=3)
    run(p, f"Focal MRSI ({gr[0]}×{gr[1]} grid; ventricular CSF mid-box)", bold=True, size=11)
    table(doc, [
        ("Sequence", "Residual IU (median)", "/NAA", "CSF-rich IU", "parenchyma IU", "slope vs CSF frac"),
        ("default", sci6(d["iu_med"]), f"{d['over_naa']:.3f}", sci6(d["csf_rich"]),
         sci6(d["paren"]), f"{slope6(d['slope'])} (r {d['r']:+.2f})"),
        ("modified", sci6(mod["iu_med"]), f"{mod['over_naa']:.3f}", sci6(mod["csf_rich"]),
         sci6(mod["paren"]), f"{slope6(mod['slope'])} (r {mod['r']:+.2f})"),
    ], [Inches(1.05), Inches(1.25), Inches(0.6), Inches(0.95), Inches(1.15), Inches(1.6)])

    p = para(doc, before=8)
    run(p, f"NAA-scale check {nums['naa_scale']:.2f}", bold=True)
    run(p, f" → receiver gains match, so the IU are directly comparable (the {nums['iu_ratio']:.1f}× rise is real "
           "residual water, not gain). The ")
    run(p, f"modified slope is {abs(nums['slope_factor']):.0f}× steeper", bold=True)
    run(p, f" ({slope6(mod['slope'])} vs {slope6(d['slope'])} /CSF-fraction): residual water falls "
           f"~{nums['falloff_pct']:.0f}% from parenchyma ({sci6(mod['paren_lo'])}) toward pure CSF "
           f"({sci6(mod['csf_hi'])}), while default is flat — no tissue selectivity. This is the CSF-null "
           "design working.")
    p = para(doc, after=6)
    run(p, "Caveat. ", bold=True, italic=True)
    run(p, "The null is relative: the modified train leaves slightly more absolute residual in CSF voxels than "
           "default, because it raises the parenchyma reference overall. That is what ECC wants — the reference "
           "now tracks tissue and CSF no longer dominates it. It validates the direction, not a specific angle set.",
        italic=True)

    doc.add_picture(str(fig), width=Inches(6.7))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = para(doc, before=1, after=6); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run(p, "Residual water per voxel (default | modified) and residual water vs CSF fraction. The modified "
           "sequence (orange) falls steeply with CSF fraction; default (blue) is flat.", size=8.5, color=MUTED, italic=True)

    # ---- Results: second test (harder-than-hard flips) ----
    if hard is not None:
        _build_hard_section(doc, hard, pred, fig_res2, fig_design)

    heading(doc, "Notes")
    p = bullet(doc)
    run(p, "Keep the receiver gain the same for default and modified so the MRSI IU are directly comparable "
           "(verify via the NAA-scale check printed by the tool).")
    p = bullet(doc)
    run(p, "No OVS / sat bands, per the design evaluation — OVS and the water-suppression bandwidth may shift "
           "the VAPOR inter-pulse timing (under confirmation), which changes the residual the angles leave.")

    foot = sec.footer.paragraphs[0]; foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = foot.add_run("mrsi-residual-water  ·  residual-water test protocol")
    r.font.size = Pt(8); r.font.color.rgb = MUTED

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out)); print("wrote", out)


def _build_hard_section(doc, h: dict, pred: dict | None,
                        fig_res: Path | None, fig_design: Path | None) -> None:
    d, mod = h["mrsi"]
    heading(doc, "Results — second test: harder-than-hard flips (3t2, 18 Sep 2026)")
    p = para(doc, after=6)
    run(p, "Study ", italic=True)
    run(p, "troy_3t2_csf_null_9_18_26", italic=True, font="Consolas", size=9.5)
    run(p, " (same slaser_null_csf sequence, TR 2000 / TE 30). A second, more aggressive flip set — "
           "97.9, 175.0, 96.0, 165.8, 33.4, 56.7, 165.1, 53.4 vs the product 60, 60, 106.7, 60, 95.1, 60, "
           "106.7, 106.7 — was pushed for a deeper CSF null while holding the GM/WM ECC reference. Acquired on a "
           "PCC single voxel, an ACC single voxel, and an oblique CSI; both runs are labelled by scan order "
           "(default first, harder second).", italic=True)

    p = para(doc, after=3); run(p, "Single voxel (Mz/M0)", bold=True, size=11)
    table(doc, [
        ("Voxel", "default", "harder", "Reading"),
        ("PCC", f"{h['pcc'][0]:.2f}%", f"{h['pcc'][1]:.2f}%",
         "parenchyma, little CSF — flat, so the ECC reference is preserved"),
        ("ACC", f"{h['acc'][0]:.2f}%", f"{h['acc'][1]:.2f}%",
         "more CSF nearby — the harder set nulls it deeper"),
    ], [Inches(0.9), Inches(1.0), Inches(1.0), Inches(3.95)])
    p = para(doc, after=6)
    run(p, f"The ACC voxel was re-sited slightly superior/posterior after the first ACC placement shimmed poorly "
           f"(residual {h['acc_badshim']:.2f}%). PCC (parenchyma) is unchanged between the two sets; ACC (CSF-adjacent) "
           "drops — the single-voxel signature of a deeper CSF null with the tissue reference kept.",
        italic=True, size=9.5, color=MUTED)

    gr = h["grid"]
    p = para(doc, before=8, after=3)
    run(p, f"Focal MRSI — oblique CSI ({gr[0]}×{gr[1]} grid)", bold=True, size=11)
    table(doc, [
        ("Sequence", "Residual IU (median)", "/NAA", "CSF-rich IU", "parenchyma IU", "slope vs CSF frac"),
        ("default", sci6(d["iu_med"]), f"{d['over_naa']:.3f}", sci6(d["csf_rich"]),
         sci6(d["paren"]), f"{slope6(d['slope'])} (r {d['r']:+.2f})"),
        ("harder", sci6(mod["iu_med"]), f"{mod['over_naa']:.3f}", sci6(mod["csf_rich"]),
         sci6(mod["paren"]), f"{slope6(mod['slope'])} (r {mod['r']:+.2f})"),
    ], [Inches(1.05), Inches(1.25), Inches(0.6), Inches(0.95), Inches(1.15), Inches(1.6)])

    p = para(doc, before=8)
    run(p, f"NAA-scale check {h['naa_scale']:.2f}", bold=True)
    run(p, f" → gains match, so the IU compare directly (the {h['iu_ratio']:.1f}× rise is real residual water). "
           f"Both sets show CSF selectivity on this box, and the harder set is ")
    run(p, f"{abs(h['slope_factor']):.1f}× steeper", bold=True)
    run(p, f" ({slope6(mod['slope'])} vs {slope6(d['slope'])} /CSF-fraction). The residual ÷ NAA is essentially "
           f"unchanged ({d['over_naa']:.3f} → {mod['over_naa']:.3f}): the parenchyma-referenced residual is held "
           "while CSF nulls deeper — the design intent.")
    p = para(doc, after=6)
    run(p, "Caveat. ", bold=True, italic=True)
    run(p, "The grid's high-CSF cells are largely edge/background — CSF here is the segmentation remainder "
           "(1 − gm − wm − subcort), which also captures non-brain — so the residual-vs-CSF slope is directional "
           "(moderate r) rather than a tight fit, and the ACC single voxel is the cleaner CSF-null evidence here.",
        italic=True)

    if fig_res is not None and Path(fig_res).exists():
        doc.add_picture(str(fig_res), width=Inches(6.7))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        p = para(doc, before=1, after=6); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run(p, "Residual water per voxel (default | harder) and residual water vs CSF fraction, oblique CSI. "
               "The harder set (orange) falls more steeply toward CSF while its parenchyma reference rises.",
            size=8.5, color=MUTED, italic=True)

    # Predicted vs measured (mrsi-wsupp design model)
    if pred is not None:
        p = para(doc, before=8, after=3)
        run(p, "Predicted (mrsi-wsupp, VAPOR, TR 2000, nominal B1)", bold=True, size=11)
        def rng(t): return f"{t[0]:.2f}–{t[1]:.2f}%"
        table(doc, [
            ("Tissue", "default residual", "harder residual"),
            ("GM (T1 1200–1500)", rng(pred["default"]["GM"]), rng(pred["hard"]["GM"])),
            ("WM (T1 800–1100)", rng(pred["default"]["WM"]), rng(pred["hard"]["WM"])),
            ("CSF (T1 3700–4500)", rng(pred["default"]["CSF"]), rng(pred["hard"]["CSF"])),
        ], [Inches(2.1), Inches(1.9), Inches(1.9)])
        cw_d, cw_h = pred["default"]["CSF_worst"], pred["hard"]["CSF_worst"]
        p = para(doc, before=6)
        run(p, "The model nulls CSF about 4× deeper", bold=True)
        run(p, f" ({rng(pred['default']['CSF'])} → {rng(pred['hard']['CSF'])} nominal; worst corner over B1 ±20% "
               f"{cw_d[1]:.2f}% → {cw_h[1]:.2f}%) while parenchyma barely moves. Measured and predicted agree on "
               "pattern and direction — parenchyma flat, every CSF-weighted measure down. Absolute measured "
               "residuals run ~1.5–2× the model, as expected: the ideal-pulse model is a lower bound that omits "
               "B0/shim imperfection and out-of-stop-band excitation. It tracks the change, not the floor.")
        if fig_design is not None and Path(fig_design).exists():
            doc.add_picture(str(fig_design), width=Inches(6.2))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            p = para(doc, before=1, after=6); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run(p, "mrsi-wsupp residual-vs-T1: harder-than-hard (solid) vs product default (dashed). The harder "
                   "set sits near zero across the CSF band while keeping GM/WM near 0.5–1%.",
                size=8.5, color=MUTED, italic=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", type=Path, default=DEFAULT_STUDY, help="Acquisition directory (holds the P-files).")
    ap.add_argument("--svs", nargs=2, default=["P13824.7", "P14336.7"], metavar=("DEFAULT", "MODIFIED"),
                    help="Single-voxel P-files, default then modified.")
    ap.add_argument("--mrsi", nargs=2, default=["P15360.7", "P15872.7"], metavar=("DEFAULT", "MODIFIED"),
                    help="MRSI P-files, default then modified.")
    ap.add_argument("--segmentation", type=Path, default=None,
                    help="Study output dir with <scan>_percentages_*.txt (default: <study>/out).")
    ap.add_argument("--fig", type=Path, default=REPO / "docs/assets/residual_water_test.png",
                    help="Where to (re)generate the figure.")
    ap.add_argument("--out", type=Path, default=REPO / "docs/Residual-Water-Test-Protocol.docx",
                    help="Output .docx.")
    ap.add_argument("--hard-study", type=Path, default=HARD_STUDY,
                    help="Harder-than-hard test study dir (18 Sep 2026); '' to omit the second section.")
    ap.add_argument("--hard-seg-root", type=Path, default=HARD_SEG_ROOT,
                    help="Output root holding the oblique CSI's <scan>_percentages_*.txt.")
    ap.add_argument("--hard-mrsi-scan", default=HARD_MRSI_SCAN,
                    help="scan_id of the oblique CSI default run (for its percentages).")
    ap.add_argument("--fig2", type=Path, default=REPO / "docs/assets/residual_water_hard.png",
                    help="Where to (re)generate the harder-than-hard residual map.")
    ap.add_argument("--fig-design", type=Path, default=REPO / "docs/assets/wsupp_csf_null.png",
                    help="Where to (re)generate the mrsi-wsupp residual-vs-T1 design figure.")
    args = ap.parse_args(argv)
    seg = args.segmentation or (args.study / "out")
    nums = measure(args.study, args.svs, args.mrsi, seg, args.fig)

    hard = pred = None
    if str(args.hard_study):
        hard = measure_hard(args.hard_study, args.hard_seg_root, args.hard_mrsi_scan, args.fig2)
        pred = predicted_vapor()
        wsupp_design_fig(args.fig_design)

    build(nums, args.fig, args.out, hard, pred, args.fig2, args.fig_design)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
