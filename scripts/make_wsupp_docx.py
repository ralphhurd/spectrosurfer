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
from mrsi_pipeline.wsupp.cli import _plot, _plot_map  # regenerate figures from the library

REPO = str(Path(__file__).resolve().parent.parent)
FIG = REPO + "/docs/assets/wsupp_chess_design.png"
FIG_VAPOR = REPO + "/docs/assets/wsupp_vapor_design.png"
FIG_OPTS = REPO + "/docs/assets/wsupp_vapor_options.png"
FIG_INPUT = REPO + "/docs/assets/wsupp_vapor_inputflip.png"
FIG_TR = REPO + "/docs/assets/wsupp_tr_saturation.png"
FIG_PROP = REPO + "/docs/assets/wsupp_proposed_vs_default.png"
FIG_MAP_CHESS = REPO + "/docs/assets/wsupp_map_chess.png"
FIG_MAP_VAPOR = REPO + "/docs/assets/wsupp_map_vapor.png"
OUT = REPO + "/docs/Water-Suppression-Design.docx"

# Recommended designs (worst-case over B1 +/-20% and the T1 spread), TR 2000 ms.
# VAPOR angles re-optimized for the CONFIRMED 3t2 delays (160/110/132/115/112/
# 71/88/23 ms); the earlier angles were tuned to the pre-measurement timing and
# leave too little residual under the shorter final gaps. The HARD set is the one
# RH ran on 3t2 as the "modified" sequence and validated (see the 3t2 section).
CHESS_SOFT = [100.3, 71.7, 122.6]
CHESS_HARD = [76.2, 85.1, 120.3]
VAPOR_SOFT = [32.1, 75.6, 56.9, 59.5, 96.1, 73.0, 145.9, 55.8]
VAPOR_HARD = [125.7, 132.1, 30.2, 95.0, 115.1, 64.1, 174.9, 30.6]

# The current sequence defaults, overlaid (grey dashed) for reference.
CHESS_CUR = [105.0, 80.0, 145.0]
VAPOR_CUR = [60.0, 60.0, 106.7, 60.0, 95.1, 60.0, 106.7, 106.7]
# The minimal-change option: the scanner default with only pulse 5 set to 60.
VAPOR_MIN = [60.0, 60.0, 106.7, 60.0, 60.0, 60.0, 106.7, 106.7]


def plot_options(out):
    """The three-option comparison: nominal line + B1 +/-20% envelope for each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mrsi_pipeline.wsupp.model import DEG, steady_state_read

    t1s = np.linspace(400, 5200, 300)
    b1s = np.linspace(0.8, 1.2, 9)
    opts = [("scanner default (p5=95.1)", VAPOR_CUR, "#6b6b6b"),
            ("minimal change (p5=60)", VAPOR_MIN, "#e08214"),
            ("per-pulse redesign (soft)", VAPOR_SOFT, "#1f77b4")]
    bands = {"WM": (800, 1100, "#2c7fb5"), "GM": (1200, 1500, "#31a354"),
             "CSF": (3700, 4500, "#d95f0e")}
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.axhspan(2, 5, color="0.9", zorder=0, label="target 2-5%")
    for n, (lo, hi, c) in bands.items():
        ax.axvspan(lo, hi, color=c, alpha=0.12, zorder=0)
        ax.text((lo + hi) / 2, 7.4, n, ha="center", color=c, fontweight="bold")
    for label, tips, col in opts:
        t = np.array(tips) * DEG
        lo = np.array([min(100 * steady_state_read(t, SCHEMES["VAPOR"], x, b1, 2000.0)
                           for b1 in b1s) for x in t1s])
        hi = np.array([max(100 * steady_state_read(t, SCHEMES["VAPOR"], x, b1, 2000.0)
                           for b1 in b1s) for x in t1s])
        nom = np.array([100 * steady_state_read(t, SCHEMES["VAPOR"], x, 1.0, 2000.0)
                        for x in t1s])
        ax.fill_between(t1s, lo, hi, color=col, alpha=0.15, zorder=1)
        ax.plot(t1s, nom, color=col, lw=2.3, label=label, zorder=2)
    ax.set_title("VAPOR: three options (3T, TR2000)\n"
                 "line = B1x1.0, shaded = B1 +/-20% spread", fontweight="bold")
    ax.set_xlabel("water T1 (ms)")
    ax.set_ylabel("residual water  Mz/M0  (%)")
    ax.set_ylim(-0.5, 8)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=135)


def plot_input_flip(out):
    """Residual vs the scanner's single input flip (pulse-1 flip scales all pulses).

    Design pulse-1 flip is 60 deg (= B1 x1.0); the whole VAPOR pattern scales with
    it. Markers: 60 (as designed), 65 (RH backed-off), 75 (scanner default,
    overdriven).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mrsi_pipeline.wsupp.model import DEG, steady_state_read

    base = np.array(VAPOR_CUR)  # design pattern, pulse 1 = 60 deg

    def r(flip1, t1):
        return 100 * steady_state_read(base * (flip1 / 60.0) * DEG,
                                       SCHEMES["VAPOR"], t1, 1.0, 2000.0)

    flips = np.linspace(45, 95, 220)
    tissues = {"GM": ("#31a354", 1350), "WM": ("#2c7fb5", 950), "CSF": ("#d95f0e", 4000)}
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.axhspan(2, 5, color="0.9", zorder=0, label="target 2-5%")
    for n, (c, t1) in tissues.items():
        ax.plot(flips, [r(f, t1) for f in flips], color=c, lw=2.3, label=n)
    for xf, lab, cl in [(60, "as designed", "#444444"),
                        (65, "backed-off", "#1a9850"),
                        (75, "default (overdriven)", "#d73027")]:
        ax.axvline(xf, color=cl, ls="--", lw=1.4)
        ax.text(xf + 0.5, 6.4, f"{xf}°  {lab}", rotation=90, va="top",
                ha="left", fontsize=8, color=cl, fontweight="bold")
    ax.set_title("VAPOR residual vs the scanner input flip\n"
                 "(pulse-1 flip scales all pulses; design 60° = B1 x1.0)",
                 fontweight="bold")
    ax.set_xlabel("input flip angle (deg)")
    ax.set_ylabel("residual water  Mz/M0  (%)")
    ax.set_ylim(0, 8)
    ax.grid(alpha=0.25)
    ax2 = ax.twiny()
    ax2.set_xlim(45 / 60, 95 / 60)
    ax2.set_xlabel("B1 scale")
    ax.legend(loc="center right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=135)


def plot_tr_saturation(out):
    """CSF residual vs TR: VAPOR default (flat = no saturation gift) vs CHESS soft
    (rises with TR = its CSF suppression is partly a short-TR effect)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mrsi_pipeline.wsupp.model import DEG, steady_state_read

    csf = 4000.0
    trs = np.linspace(1500, 6000, 120)
    v = np.array(VAPOR_CUR) * DEG
    c = np.array(CHESS_SOFT) * DEG
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.plot(trs, [100 * steady_state_read(v, SCHEMES["VAPOR"], csf, 1.0, t) for t in trs],
            color="#6b6b6b", lw=2.6, label="VAPOR default")
    ax.plot(trs, [100 * steady_state_read(c, SCHEMES["CHESS"], csf, 1.0, t) for t in trs],
            color="#1f77b4", lw=2.6, label="CHESS soft")
    for x in (2000, 5000):
        ax.axvline(x, color="0.7", ls=":", lw=1.0)
    ax.set_title("CSF residual vs TR (T1_CSF = 4000 ms, B1 x1.0)\n"
                 "VAPOR is flat — CSF suppression is NOT a short-TR gift; CHESS rises with TR",
                 fontweight="bold")
    ax.set_xlabel("TR (ms)")
    ax.set_ylabel("CSF residual water  Mz/M0  (%)")
    ax.set_ylim(0, 3)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=135)


def plot_proposed_vs_default(out):
    """Capstone: the recommended hard per-pulse VAPOR (validated on 3t2) vs the
    current default, TR 2000, with B1 +/-20% bands -- the B1-insensitive,
    parenchyma-dominated reference; soft overlaid (nominal) as the alternative."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mrsi_pipeline.wsupp.model import DEG, residual_curve

    hard = np.array(VAPOR_HARD) * DEG
    soft = np.array(VAPOR_SOFT) * DEG
    default = np.array(VAPOR_CUR) * DEG
    t1s = np.linspace(400, 5200, 420)
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.axhspan(2, 5, color="0.9", zorder=0, label="target residual 2-5%")
    ax.axhline(0, color="0.4", lw=0.8)
    for lo, hi, c, n in [(800, 1100, "#2c7fb5", "WM"), (1200, 1500, "#31a354", "GM"),
                         (3700, 4500, "#d95f0e", "CSF")]:
        ax.axvspan(lo, hi, color=c, alpha=0.12)
        ax.text((lo + hi) / 2, 7.4, n, ha="center", color=c, fontweight="bold")

    def draw(tips, col, lab, ls="-"):
        for b1, lw, a in ((0.8, 0.9, 0.55), (1.0, 2.4, 1.0), (1.2, 0.9, 0.55)):
            y = residual_curve(tips, SCHEMES["VAPOR"], t1s, b1, 2000.0) * 100.0
            ax.plot(t1s, y, color=col, lw=lw, ls=ls, alpha=a, label=(lab if b1 == 1.0 else None))

    draw(default, "#6b6b6b", "current default", ls="--")
    draw(hard, "#1f77b4", "recommended (per-pulse, hard)")
    ax.plot(t1s, residual_curve(soft, SCHEMES["VAPOR"], t1s, 1.0, 2000.0) * 100.0,
            color="#1f77b4", lw=1.2, ls=":", alpha=0.9, label="soft alternative (B1x1.0)")
    ax.set_title("Recommended per-pulse VAPOR (hard) vs. current default (3T, TR 2000)\n"
                 "thick = B1x1.0, thin = B1 +/-20%", fontweight="bold")
    ax.set_xlabel("water T1 (ms)")
    ax.set_ylabel("residual water  Mz/M0  (%)")
    ax.set_ylim(-1.5, 8)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=135)


# Regenerate all figures (TR 2000) so the docx is never stale.
_plot([("soft", np.array(CHESS_SOFT)), ("hard", np.array(CHESS_HARD))],
      SCHEMES["CHESS"], 2000.0, Path(FIG), current=("current default", np.array(CHESS_CUR)))
_plot([("soft", np.array(VAPOR_SOFT)), ("hard", np.array(VAPOR_HARD))],
      SCHEMES["VAPOR"], 2000.0, Path(FIG_VAPOR), current=("current default", np.array(VAPOR_CUR)))
plot_options(FIG_OPTS)
plot_input_flip(FIG_INPUT)
plot_tr_saturation(FIG_TR)
plot_proposed_vs_default(FIG_PROP)
# Off-resonance x B1 inversion maps at GM T1 (where the ECC-reference parenchyma lives).
_plot_map(CHESS_CUR, SCHEMES["CHESS"], 1350.0, 2000.0, 60.0, 25.0, 0.7, 1.4, Path(FIG_MAP_CHESS))
_plot_map(VAPOR_SOFT, SCHEMES["VAPOR"], 1350.0, 2000.0, 60.0, 25.0, 0.7, 1.4, Path(FIG_MAP_VAPOR))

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
    "CHESS: residual water vs. water T₁. Thick = B₁×1.0, thin = B₁ ±20%. Grey dashed = the current "
    "default (105, 80, 145°). GM/WM land in the 2–5% target band for the redesign; note the current "
    "default’s B₁ ±20% lines swing through zero and invert.")

# ---- VAPOR design ----
heading(doc, "Recommended design — VAPOR (per-pulse; needs sequence modification)")
p = para(doc)
run(p, "Eight tip angles, one per VAPOR pulse (delays 160 / 110 / 132 / 115 / 112 / 71 / 88 / 23 ms, "
       "measured and confirmed on 3t2). With eight degrees of freedom the parenchyma residual is far "
       "flatter against B₁ than CHESS can manage, and the CSF null is deeper. The ")
run(p, "hard design is the recommendation", bold=True)
run(p, " — it is the one run and validated on 3t2 (below): it drives CSF to ≤0.29% while holding GM "
       "≥0.9% (usable, and ~2% at realistic B₁). The soft design is the alternative when a study is "
       "CSF-light and more parenchyma headroom is wanted (GM +2–3%) at a looser CSF null (≤0.80%):")
code(doc, "hard (recommended, tested)  pulses 1→8 (°):  125.7, 132.1, 30.2, 95.0, 115.1, 64.1, 174.9, 30.6")
code(doc, "soft (more GM headroom)     pulses 1→8 (°):  32.1, 75.6, 56.9, 59.5, 96.1, 73.0, 145.9, 55.8")
p = para(doc, before=3)
run(p, "Worst-case residual water M")
run(p, "z", size=7.5)
run(p, "/M₀ over B₁ ±20% and the T₁ spread:")
design_table(doc, [
    ("Design", "GM", "WM", "CSF"),
    ("hard null  (recommended — validated 3t2)", "+0.9…+2.1%", "+1.4…+4.0%", "≤ 0.29%"),
    ("soft null  (alternative — more GM)", "+2.0…+3.0%", "+2.8…+4.9%", "≤ 0.80%"),
], [Inches(2.55), Inches(1.1), Inches(1.1), Inches(1.0)])
figure_block(doc, FIG_VAPOR,
    "VAPOR (per-pulse): residual water vs. water T₁. Grey dashed = the current default pattern "
    "(60/60/106.7/60/95.1/60/106.7/106.7°) at B₁ 0.8/1.0/1.2. The redesign’s B₁ ±20% lines (thin, "
    "coloured) hug the nominal curve through the GM/WM bands far more tightly — the payoff of eight "
    "degrees of freedom.")

# ---- minimal-change option ----
heading(doc, "A minimal-change option — pulse 5 → 60°")
p = para(doc)
run(p, "If retuning all eight flips isn’t practical, one free change helps a little: set ")
run(p, "pulse 5 to 60°", bold=True)
run(p, " (the scanner already sets it — to 95.1°). At the confirmed timing it lifts the GM residual "
       "floor from +0.1% to +0.6%, but that is still below the 2–5% band, and it does not selectively "
       "null CSF — being a near-uniform VAPOR, it lifts CSF along with the parenchyma. It is worth "
       "doing where the sequence cannot be reprogrammed, but it is not a substitute for the per-pulse "
       "redesign. Three options, in increasing cost:")
design_table(doc, [
    ("Option", "GM", "WM", "CSF", "CSF/GM"),
    ("scanner default (p5=95.1)", "+0.1…+2.5%", "+0.2…+3.8%", "0.84%", "5.7"),
    ("minimal: pulse 5 → 60°", "+0.6…+2.6%", "+0.8…+3.8%", "0.85%", "1.38"),
    ("per-pulse redesign (soft)", "+2.0…+3.0%", "+2.8…+4.9%", "0.80%", "0.40"),
], [Inches(2.35), Inches(1.25), Inches(1.25), Inches(0.95), Inches(0.9)])
para(doc, after=3)
p = para(doc)
run(p, "At the confirmed 3t2 timing the shorter final gaps leave less regrowth, so the near-uniform "
       "options now ")
run(p, "under-supply parenchyma", bold=True)
run(p, ": the scanner default’s GM residual falls to +0.1% at a B₁ corner (its CSF/GM tell blows up to "
       "5.7 — CSF is fine, GM has collapsed), and pulse 5 → 60° only lifts the GM floor to +0.6%. Both "
       "sit below the 2–5% ECC band across B₁. The ")
run(p, "per-pulse redesign", bold=True)
run(p, " is the only option that holds GM/WM in the band ")
run(p, "and", italic=True)
run(p, " keeps CSF/GM at 0.40 — the parenchyma reference the ECC needs, with CSF suppressed well below "
       "it. This is the regime the 3t2 test then confirmed (next section).")
figure_block(doc, FIG_OPTS,
    "The three options. Line = nominal B₁; shaded = B₁ ±20% spread (its width is the B₁-robustness). "
    "In the CSF band, the redesign (blue) sits lowest and tightest; the minimal change (orange) lifts "
    "GM/WM but carries CSF up with it.")

# ---- the scanner input flip ----
heading(doc, "The scanner’s flip control is a global B₁ scale")
p = para(doc)
run(p, "The scanner exposes a single flip-angle input — the ")
run(p, "pulse-1 flip", bold=True)
run(p, " — and it scales every pulse in the train together. As designed it is ")
run(p, "60°", bold=True)
run(p, " (that is B₁ ×1.0 here); the stock scanner ")
run(p, "default overdrives it to 75°", bold=True)
run(p, " (B₁ ×1.25), and it was backed off to ")
run(p, "65°", bold=True)
run(p, " (B₁ ×1.08). At the confirmed 3t2 timing all three sit ")
run(p, "below the ECC band and fall further as the flip rises", bold=True)
run(p, " (nominal GM, central T₁):")
design_table(doc, [
    ("Input flip", "B₁×", "GM", "WM", "CSF"),
    ("60°  (as designed)", "1.00", "0.56%", "0.78%", "0.19%"),
    ("65°  (backed-off)", "1.08", "0.32%", "0.42%", "0.12%"),
    ("75°  (default, overdriven)", "1.25", "0.11%", "0.09%", "0.07%"),
], [Inches(2.35), Inches(0.85), Inches(1.15), Inches(1.15), Inches(1.0)])
figure_block(doc, FIG_INPUT,
    "Residual vs the scanner input flip, confirmed 3t2 timing. Even the as-designed 60° leaves only "
    "~0.6% GM, and overdriving toward 75° drives it toward zero — the global flip only makes an already "
    "over-suppressed parenchyma reference weaker. No inversion until ~110°.")
p = para(doc)
run(p, "Three consequences. ", bold=True)
run(p, "(1) ")
run(p, "Overdriving to 75° gives the least residual water, not the most", bold=True)
run(p, " — residual falls monotonically as the flip rises, so backing off toward 60° is what leaves "
       "more water. (2) ")
run(p, "No inversion", bold=True)
run(p, " across the used flip range (the GM residual only crosses zero past ~110°), so the inverted "
       "water seen in vivo is not produced by this knob (it points back at flow / off-resonance). (3) The knob ")
run(p, "cannot null CSF selectively", bold=True)
run(p, " — CSF just tracks GM/WM down the curve — and at this timing cannot give a residual that is "
       "even healthy, let alone B₁-robust: the as-designed 60° already sits at ~0.6% GM, so reaching "
       "2–5% would mean dropping well below 60° into the steep, B₁-sensitive regime. Healthy and robust "
       "is the per-pulse case. (The retuned pulse 5 shows per-pulse values are settable in the sequence, "
       "even though the UI exposes only the global flip.)")

# ---- where CHESS today sits ----
heading(doc, "Where CHESS’s default sits")
p = para(doc)
run(p, "CHESS today (105, 80, 145°, grey dashed on the CHESS figure) is ")
run(p, "not B₁-robust", bold=True)
run(p, ". At nominal B₁ it is reasonable (GM +2.3%, WM +2.6%, CSF +1.2%), but across B₁ ±20% the "
       "GM/WM residual swings from +2.4% down through zero to −3.7% — a sign flip is a 180° error in "
       "the ECC phase reference. The redesign stays positive and in-band across the whole B₁ range.")

# ---- inversion maps ----
heading(doc, "Off-resonance and B₁: where the water inverts")
p = para(doc)
run(p, "The concern that started this — ")
run(p, "inverted, over-rotated water", bold=True)
run(p, " — is a CHESS effect, and the map locates it. At one water T₁ (GM, 1350 ms) it sweeps the "
       "residual over off-resonance (Δf) and B₁. For the current CHESS default, an ")
run(p, "inverted lobe", bold=True)
run(p, " (blue, Mz<0) opens at raised B₁ near resonance: the water is over-rotated past its null. "
       "That is a B₁-hotspot effect, not off-resonance itself — beyond ~±18 Hz the water simply "
       "escapes suppression (dark red). About 4.5% of this Δf×B₁ box inverts.")
figure_block(doc, FIG_MAP_CHESS,
    "CHESS default (105, 80, 145°): residual over off-resonance × B₁ at GM T₁. The blue lobe (Mz<0, "
    "inside the null contour) is the over-rotated, inverted water — it appears where B₁ is high, near "
    "resonance.")
p = para(doc)
run(p, "The proposed per-pulse VAPOR, on the same axes, inverts ")
run(p, "nowhere", bold=True)
run(p, " in the box — 0% — and its low-residual band is vertical, i.e. B₁-insensitive. That is the "
       "robustness that keeps the ECC reference upright across B₁ inhomogeneity, off-resonance, and "
       "pulsatile shifts — the multi-pulse train has no over-rotation lobe to fall into.")
figure_block(doc, FIG_MAP_VAPOR,
    "Proposed per-pulse VAPOR: same axes. No inversion anywhere (0% of the box); the low-residual band "
    "is B₁-insensitive. The off-resonance width is set by the RF pulse duration (25 ms here, ~40 Hz) "
    "and is a hard-pulse approximation; Δf=0 is exact.")

# ---- CSF suppression and TR ----
heading(doc, "Is the CSF suppression a short-TR effect?")
p = para(doc)
run(p, "A reasonable worry: is CSF’s low residual just a gift of short TR — at TR 2000, CSF "
       "(T₁ ≈ 4 s) barely recovers between shots? For VAPOR, ")
run(p, "no", bold=True)
run(p, ". Its eight-pulse train attenuates the incoming water by ~10⁴×, so it forgets whatever "
       "recovered — the residual is set by regrowth during the fixed inter-pulse delays (a T₁ effect) "
       "and is essentially TR-independent: CSF residual is 0.59% at TR 2000 and 0.59% at TR 5000, even "
       "though the available CSF water before the train swings from 25% to 65%.")
p = para(doc)
run(p, "CHESS is the opposite. ", bold=True)
run(p, "Three pulses do not fully saturate, so CHESS keeps TR memory: its CSF residual rises from "
       "1.4% to 2.4% between TR 2000 and 5000. For CHESS, part of the CSF suppression genuinely is a "
       "short-TR gift, and the tip angles are TR-specific.")
figure_block(doc, FIG_TR,
    "CSF residual vs TR. VAPOR (grey) is flat — its CSF suppression is not a short-TR effect. CHESS "
    "(blue) rises with TR, so part of its CSF suppression is saturation. (In vivo, CSF also gains a "
    "TR-dependent inflow term — fresh unsuppressed CSF — that this static model does not capture.)")

# ---- bottom line ----
heading(doc, "Bottom line — a B₁-insensitive, CSF-clean reference")
p = para(doc)
run(p, "The figure below is the case in one picture. Across ")
run(p, "B₁ ±20%", bold=True)
run(p, " (thin bands), the recommended hard per-pulse design holds a tight, usable GM/WM residual — a ")
run(p, "B₁-insensitive", bold=True)
run(p, " reference — while driving CSF hard below it (worst-case CSF/GM 0.31, versus a product "
       "default whose GM residual itself collapses toward zero at B₁ corners). The ECC reference is "
       "therefore built almost entirely from ")
run(p, "static GM/WM water", bold=True)
run(p, "; CSF, which carries the pulsatile shot-to-shot phase, contributes little. That is exactly "
       "what a clean, ")
run(p, "pulsation-free ECC phase reference", bold=True)
run(p, " needs — and the current default, with its wider B₁ spread and larger relative CSF term, "
       "does not deliver.")
figure_block(doc, FIG_PROP,
    "Recommended hard per-pulse VAPOR (blue solid, B₁ ±20% bands) vs. current default (grey dashed), "
    "TR 2000; the soft alternative is the blue dotted line. The hard design holds a usable, "
    "B₁-insensitive GM/WM residual (~1–2%) while driving CSF hardest of all — the default sits lower "
    "in parenchyma and carries a much larger relative CSF term.")

# ---- 3t2 validation ----
heading(doc, "Validated on the scanner (3t2, September 2026)")
p = para(doc)
run(p, "The design was tested on 3t2 (SIGNA Premier, sLASER, TR 2000, TE 30). Two acquisitions — a ")
run(p, "single voxel", bold=True)
run(p, " (2 cm, sited half-CSF / half-tissue over the ventricles) and a ")
run(p, "focal MRSI slab", bold=True)
run(p, " with ventricular CSF in the PRESS box — were each run with the ")
run(p, "product default flips", bold=True)
run(p, " (60, 60, 106.7, 60, 95.1, 60, 106.7, 106.7°) and with the ")
run(p, "per-pulse hard redesign", bold=True)
run(p, " (125.7, 132.1, 30.2, 95.0, 115.1, 64.1, 174.9, 30.6°). Both sequences ran the confirmed timing "
       "above; only the flip angles differed. Residual water was measured with ")
run(p, "mrsi-residual-water", font="Consolas", size=9.5)
run(p, " (single voxel: absolute M")
run(p, "z", size=7.5)
run(p, "/M₀ against the acquired water reference; MRSI: per-voxel amplitude split by CSF fraction).")
design_table(doc, [
    ("Quantity", "Predicted", "Measured"),
    ("Single-voxel residual — default", "~0.5–1% (GM 0.56% nom.)", "1.04%"),
    ("Single-voxel residual — modified", "~1–2% (GM +0.9…2.1%)", "1.98%"),
    ("Parenchyma reference, modified ÷ default", "≈ 2.3×", "1.9× (SVS), 1.86× (MRSI)"),
    ("CSF null (modified)", "CSF ≤ 0.29% worst-case", "residual↓ with CSF, slope 10× default"),
], [Inches(2.7), Inches(1.95), Inches(2.05)])
para(doc, after=3)
p = para(doc)
run(p, "The measurement matched the model where it counts — ", )
run(p, "direction and ratio", bold=True)
run(p, ". The redesign roughly doubled the parenchyma reference versus the product flips (predicted "
       "≈2.3×, measured ≈1.9×) and, in the MRSI, drove residual water down steeply with CSF fraction "
       "(10× the default’s slope) while the default stayed flat — the CSF-selective null the global "
       "knob cannot make. Note the corollary the default acquisition confirmed directly: at the "
       "confirmed timing the ")
run(p, "product flips leave only ~1% parenchyma residual", bold=True)
run(p, " — below the 2–5% ECC band — which the redesign restored.")
p = para(doc)
run(p, "One honest gap. ", bold=True, italic=True)
run(p, "The absolute single-voxel residuals ran ~2× the nominal-B₁ prediction (1.04 / 1.98% vs a "
       "half-CSF proxy of ~0.4 / 0.9%), but inside the B₁ ±20% worst-case bands — consistent with "
       "in-vivo B₁ above nominal, plus off-resonance and imperfect-spoiling water the nominal model "
       "omits. The relative comparison, which is what the design turns on, is unaffected.", italic=True)

# ---- caveats ----
heading(doc, "Two honest caveats")
p = bullet(doc)
run(p, "Soft, not a placed zero. ", bold=True)
run(p, "The residual-vs-T₁ curve is monotone in this regime, so “null” means a small tail at CSF T₁, "
       "not a designed zero-crossing. That tail is the T₁ selectivity VAPOR lacks. A true zero-crossing null "
       "is possible with an over-flip design but costs GM/WM headroom.")
p = bullet(doc)
run(p, "TR — scheme-specific. ", bold=True)
run(p, "VAPOR’s residual is essentially TR-independent (its train saturates the incoming water); "
       "CHESS’s is not — its CSF suppression is partly a short-TR effect, so retune the CHESS angles "
       "if TR changes (see the section above). In vivo, CSF additionally has a TR-dependent inflow "
       "term this static model omits.")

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
code(doc, "    --tips 32.1,75.6,56.9,59.5,96.1,73.0,145.9,55.8")
code(doc, "mrsi-wsupp plot     --scheme VAPOR --tr 2000 --out vapor_design.png")
code(doc, "mrsi-wsupp plot     --scheme CHESS --tr 2000 --compare-tips 105,80,145 \\")
code(doc, "    --out chess_vs_current.png   # overlay today's default (grey dashed)")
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
