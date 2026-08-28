"""Build the water-suppression design write-up as a styled .docx.

The document is a generated artifact (``*.docx`` is gitignored, like the manual);
this script is its source. It regenerates the figures from the library first, so a
single command reproduces the whole deliverable::

    uv run --with python-docx python scripts/make_wsupp_docx.py

``python-docx`` is not a pipeline dependency -- it is pulled in only to author
the document, via ``uv run --with``. The tip angles in the tables are the
recommended CHESS and VAPOR soft/hard designs at TR 2000 ms; re-derive them any
time with ``mrsi-wsupp optimize``. The prose lives in
``docs/water-suppression-design.md``.
"""
from pathlib import Path

import numpy as np

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from mrsi_pipeline.wsupp import SCHEMES
from mrsi_pipeline.wsupp.cli import _plot  # regenerate the figures from the library

REPO = str(Path(__file__).resolve().parent.parent)
FIG = REPO + "/docs/assets/wsupp_chess_design.png"
FIG_VAPOR = REPO + "/docs/assets/wsupp_vapor_design.png"
OUT = REPO + "/docs/Water-Suppression-Design.docx"

# Recommended designs (worst-case over B1 +/-20% and the T1 spread), TR 2000 ms.
CHESS_SOFT = [100.3, 71.7, 122.6]
CHESS_HARD = [76.2, 85.1, 120.3]
VAPOR_SOFT = [124.5, 52.1, 152.4, 70.2, 114.9, 35.8, 135.1, 128.6]
VAPOR_HARD = [125.4, 69.8, 172.4, 42.4, 112.7, 30.4, 123.4, 139.7]

# Regenerate both figures (soft + hard, TR 2000) so the docx is never stale.
_plot([("soft", np.array(CHESS_SOFT)), ("hard", np.array(CHESS_HARD))],
      SCHEMES["CHESS"], 2000.0, Path(FIG))
_plot([("soft", np.array(VAPOR_SOFT)), ("hard", np.array(VAPOR_HARD))],
      SCHEMES["VAPOR"], 2000.0, Path(FIG_VAPOR))

INK = RGBColor(0x1A, 0x1A, 0x1A)
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
MUTED = RGBColor(0x5A, 0x5A, 0x5A)
CODEINK = RGBColor(0x23, 0x30, 0x3D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def shade(el, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    el.append(shd)


def p_border_bottom(p, color="B9C6D6", size="6"):
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "6")
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)
    pPr.append(pbdr)


def run(p, text, *, size=10.5, color=INK, bold=False, italic=False, font="Calibri"):
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.bold = bold
    r.italic = italic
    r.font.name = font
    return r


def para(doc, *, after=7, before=0, line=1.15, align=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(after)
    pf.space_before = Pt(before)
    pf.line_spacing = line
    if align:
        p.alignment = align
    return p


def heading(doc, text):
    p = para(doc, before=13, after=5)
    run(p, text, size=13.5, color=ACCENT, bold=True)
    return p


def code(doc, text):
    p = para(doc, after=2, line=1.1)
    shade(p._p.get_or_add_pPr(), "F2F4F7")
    run(p, text, size=9, color=CODEINK, font="Consolas")
    return p


def bullet(doc):
    p = doc.add_paragraph(style="List Bullet")
    pf = p.paragraph_format
    pf.space_after = Pt(4)
    pf.line_spacing = 1.15
    return p


def design_table(doc, rows, widths):
    table = doc.add_table(rows=0, cols=len(widths))
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    for ri, rowvals in enumerate(rows):
        cells = table.add_row().cells
        for ci, val in enumerate(rowvals):
            cell = cells[ci]
            cell.width = widths[ci]
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_after = Pt(2)
            cp.paragraph_format.space_before = Pt(2)
            head = ri == 0
            run(cp, val, size=9 if head else 9.5, color=WHITE if head else INK, bold=head)
            if head:
                shade(cell._tc.get_or_add_tcPr(), "1F4E79")
            elif ri % 2 == 0:
                shade(cell._tc.get_or_add_tcPr(), "F4F7FB")
    return table


def figure_block(doc, path, caption, width=6.2):
    p = para(doc, before=4, after=3, align=WD_ALIGN_PARAGRAPH.CENTER)
    p.add_run().add_picture(path, width=Inches(width))
    p = para(doc, after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    run(p, caption, size=8, color=MUTED, italic=True)


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = Inches(0.8)
sec.left_margin = sec.right_margin = Inches(0.9)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(10.5)
normal.font.color.rgb = INK

# ---- title block ----
p = para(doc, after=3)
run(p, "Residual-Water-by-Design", size=22, color=INK, bold=True)
p = para(doc, after=3)
run(p, "Nulling CSF for a clean ECC phase reference at 3 T", size=14, color=ACCENT)
p = para(doc, after=5)
run(p, "MRSI–LCModel pipeline   ·   mrsi-wsupp   ·   R. Hurd", size=9, color=MUTED)
p_border_bottom(p)

# ---- collaborator note ----
p = para(doc, after=9, line=1.2)
shade(p._p.get_or_add_pPr(), "EEF3F9")
run(p, "For the sequence programmer.  ", bold=True, color=ACCENT)
run(p, "Two schemes follow. CHESS needs only its three tip angles set (no sequence change). "
       "VAPOR needs its eight pulse amplitudes made ")
run(p, "individually", italic=True)
run(p, " programmable — today they move together under a single global transmit gain, which "
       "cannot do this job (see below). Per-pulse VAPOR is the better design if the sequence can be "
       "modified; CHESS is the drop-in fallback. All numbers are 3 T, TR 2000 ms.")

# ---- problem ----
heading(doc, "The problem")
p = para(doc)
run(p, "The residual water in each voxel is kept on purpose: it is the phase reference for ")
run(p, "eddy-current correction (ECC)", bold=True)
run(p, ". CSF water, however, is not merely spatially separate from the metabolite volume — "
       "pulsatile flow gives it unwanted, shot-to-shot phase. Where CSF contributes to the residual ")
run(p, "(ventricle-adjacent voxels)", italic=True)
run(p, " it corrupts the ECC reference exactly where the problem is worst.")
p = para(doc)
run(p, "Design goal at 3 T: retain ")
run(p, "2–5% residual water from GM and WM", bold=True)
run(p, ", ")
run(p, "null CSF", bold=True)
run(p, ", and hold that over ")
run(p, "B₁ ±20%", bold=True)
run(p, " and the literature spread of GM/WM/CSF T₁.")

# ---- why VAPOR global fails ----
heading(doc, "Why a global B₁ knob on VAPOR cannot do it")
p = para(doc)
run(p, "VAPOR is designed to null GM, WM and CSF ")
run(p, "uniformly", bold=True)
run(p, " — its residual-vs-T₁ curve is deliberately flat; that B₁/T₁ insensitivity is the "
       "whole point. Backing off B₁ to raise a residual lifts that flat curve as a whole, so GM, WM ")
run(p, "and CSF rise together", bold=True)
run(p, ". A single global scale on a T₁-flat pattern is mathematically degenerate with B₁ itself — "
       "it can only move the operating point, never make it T₁-selective. Selectivity requires the "
       "opposite of VAPOR’s goal: a residual high at GM/WM T₁ and near zero at CSF T₁. That needs ")
run(p, "per-pulse tip-angle control", bold=True)
run(p, " — available on CHESS today, and on VAPOR if its eight amplitudes are made individually "
       "programmable.")

# ---- model ----
heading(doc, "The model")
p = para(doc)
run(p, "Perfect-spoiling T₁-recovery (WET/VAPOR; Ogg 1994, Tkáč 1999). Only the longitudinal "
       "component survives each spoiled pulse; between events M")
run(p, "z", size=7.5)
run(p, " recovers by T₁. With m = M")
run(p, "z", size=7.5)
run(p, "/M₀:")
code(doc, "pulse(β):      m → m · cos(β · b1)          b1 = B1 scale (tissue-independent)")
code(doc, "recover(τ,T1): m → 1 − (1 − m) · exp(−τ/T1)")
p = para(doc)
run(p, "The suppression train sits at the end of TR, immediately before excitation; the cycle is iterated "
       "to steady state. This matters: at TR 2 s, T₁(CSF) ≈ 4 s barely recovers between shots, which "
       "is part of why CSF nulls easily. The interpulse delays are fixed by the sequence; the tip angles are "
       "the design variable. Every reported number is the ")
run(p, "worst corner", bold=True)
run(p, " over B₁ and the T₁ spread, not the nominal point.")

# ---- CHESS design ----
heading(doc, "Recommended design — CHESS (drop-in, 3 tip angles)")
p = para(doc)
run(p, "Interpulse delays 69 / 69 / 62.3 ms (max-point to max-point; the last interval carries the six "
       "default OVS pulses). Worst-case residual water M")
run(p, "z", size=7.5)
run(p, "/M₀ over B₁ ±20% and the T₁ spread:")
design_table(doc, [
    ("Design", "Tip angles (°)", "GM", "WM", "CSF"),
    ("soft null  (recommended)", "100.3, 71.7, 122.6", "+2.0…+3.7%", "+2.3…+5.0%", "≤ 1.86%"),
    ("hard null", "76.2, 85.1, 120.3", "+0.8…+3.0%", "+1.5…+5.0%", "≤ 0.69%"),
], [Inches(1.95), Inches(1.75), Inches(1.05), Inches(1.05), Inches(0.95)])
para(doc, after=3)
p = para(doc)
run(p, "Soft null keeps GM/WM safely in the usable band with CSF ~2–3× below parenchyma, all residuals "
       "positive (consistent phase). The hard null drives CSF to ≤0.7% but GM can dip to ~0.8% in a "
       "B₁/T₁ corner — likely too little water for a reliable reference. ")
run(p, "Prefer soft unless a study is CSF-heavy.", bold=True)
figure_block(doc, FIG,
    "CHESS: residual water vs. water T₁. Thick = B₁×1.0, thin = B₁ ±20%. GM/WM land in the "
    "2–5% target band; CSF is suppressed to a small tail.")

# ---- VAPOR design ----
heading(doc, "Recommended design — VAPOR (per-pulse; needs sequence modification)")
p = para(doc)
run(p, "Eight tip angles, one per VAPOR pulse (delays 160 / 110 / 132 / 116 / 112 / 87 / 96 / 40 ms). "
       "With eight degrees of freedom the parenchyma residual is far flatter against B₁ than CHESS can "
       "manage, and the CSF null is deeper — the hard null reaches ≤0.4% while GM stays ≥1.0% (usable):")
code(doc, "soft (recommended)  pulses 1→8 (°):  124.5, 52.1, 152.4, 70.2, 114.9, 35.8, 135.1, 128.6")
code(doc, "hard                pulses 1→8 (°):  125.4, 69.8, 172.4, 42.4, 112.7, 30.4, 123.4, 139.7")
p = para(doc, before=3)
run(p, "Worst-case residual water M")
run(p, "z", size=7.5)
run(p, "/M₀ over B₁ ±20% and the T₁ spread:")
design_table(doc, [
    ("Design", "GM", "WM", "CSF"),
    ("soft null  (recommended)", "+2.0…+2.8%", "+2.7…+4.3%", "≤ 0.83%"),
    ("hard null", "+1.0…+1.6%", "+1.4…+2.6%", "≤ 0.40%"),
], [Inches(1.95), Inches(1.3), Inches(1.3), Inches(1.1)])
figure_block(doc, FIG_VAPOR,
    "VAPOR (per-pulse): residual water vs. water T₁. The B₁ ±20% lines (thin) hug the nominal "
    "curve through the GM/WM bands far more tightly than CHESS — the payoff of eight degrees of freedom.")

# ---- caveats ----
heading(doc, "Two honest caveats")
p = bullet(doc)
run(p, "Soft, not a placed zero. ", bold=True)
run(p, "The residual-vs-T₁ curve is monotone in this regime, so “null” means a small tail at CSF T₁, "
       "not a designed zero-crossing. That tail is the T₁ selectivity VAPOR lacks. A true zero-crossing null "
       "is possible with an over-flip design but costs GM/WM headroom.")
p = bullet(doc)
run(p, "TR-specific. ", bold=True)
run(p, "Part of the CSF suppression is a gift of TR/T₁(CSF): CSF nulls deeper at shorter TR, and GM/WM "
       "residual tracks with it. Retune the tip angles if the working TR is not 2000 ms.")

# ---- reproducing ----
heading(doc, "Reproducing this")
p = para(doc)
run(p, "The tool ships as ")
run(p, "mrsi-wsupp", font="Consolas", size=9.5)
run(p, " in the pipeline (module ")
run(p, "mrsi_pipeline.wsupp", font="Consolas", size=9.5)
run(p, "). It optimizes, evaluates and plots any scheme/TR/T₁ set:")
code(doc, "mrsi-wsupp optimize --scheme VAPOR --tr 2000 --mode soft")
code(doc, "mrsi-wsupp evaluate --scheme VAPOR --tr 2000 \\")
code(doc, "    --tips 124.5,52.1,152.4,70.2,114.9,35.8,135.1,128.6")
code(doc, "mrsi-wsupp plot     --scheme VAPOR --tr 2000 --out vapor_design.png")
p = para(doc)
run(p, "Override T₁ references with ")
run(p, "--t1 NAME:CENTRAL:LO:HI", font="Consolas", size=9.5)
run(p, " (repeatable), the robustness range with ")
run(p, "--b1-spread", font="Consolas", size=9.5)
run(p, ", and the working TR with ")
run(p, "--tr", font="Consolas", size=9.5)
run(p, ". Defaults: 3 T GM 1350/1200/1500, WM 950/800/1100, CSF 4000/3700/4500 ms; B₁ ±20%. The "
       "optimizer is a seeded differential evolution — re-run ")
run(p, "optimize", font="Consolas", size=9.5)
run(p, " to reproduce or retune the angles above.")

# ---- footer with page number ----
footer_p = sec.footer.paragraphs[0]
footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = footer_p.add_run("mrsi-wsupp  ·  water-suppression design  ·  page ")
r.font.size = Pt(8)
r.font.color.rgb = MUTED
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), "PAGE")
footer_p._p.append(fld)

doc.save(OUT)
print("wrote", OUT)
