"""Schematic of the simulation pipeline (RH, 2026-10-23): PNG preview + editable PPTX.

Five steps, left to right, after RH's sketch (~/Desktop/simulation.pdf):

1. the ground truth: the five-session average ACC and wm75 spectra, each fitted,
   with its metabolite part and its non-metabolite background;
2. the synthetic study: the MNI152 T1 in the template's scanner frame, the
   truth labels and the MRSI grid with its simulated spectra (panel CE);
3. the six MRSI conditions: the ACC regional fit of each;
4. the SVS anchor: the box on the truth labels and its water-referenced fit;
5. the standard reference: a regional table against the ideal sim truth, cells
   beyond the estimate's own SD highlighted.

    uv run --with python-pptx python scripts/synthetic/sim_schematic.py SRC OUT [subcort]

``subcort`` (RH, 2026-10-23) draws the subcortical study instead: ``sim_subcort``
(putamen, L basal-ganglia slab), its putamen / slab-wm75 truths, the putamen fits of
series 8-13, its SV L BG anchor (``9907_svs15_seg.png``, ``sim_subcort_svs15.png``)
and a putamen table; outputs ``*_subcort``.

SRC holds the fitted outputs it draws (``sim_cortical_<s>_acc.png`` for s = 8..13,
``sim_cortical_svs15.png``, ``sim_cortical_8_panelCE.png``, ``9901_svs15_seg.png``,
``sim_cortical_10_regional_results_all.csv``); the ideal truths are read from
``synthetic.study.default_truth_dir()``. OUT receives ``sim_schematic.png`` and
``Simulation_schematic.pptx``. Everything drawn is synthetic or an average of
spectra; no subject image appears.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from PIL import Image  # noqa: E402

from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrsi_pipeline.synthetic.study import default_truth_dir  # noqa: E402

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SET = sys.argv[3] if len(sys.argv) > 3 else "cortical"
OUT.mkdir(parents=True, exist_ok=True)

#: Per study: name, exam, region, the two truths drawn, and the six conditions in
#: series order (linewidth, S/N fraction).
SETS = {
    "cortical": dict(study="sim_cortical", exam=9901, region="acc", suffix="",
                     truths=(("ideal_acc.COORD", "ACC"), ("ideal_wm75.COORD", "white matter (wm75)")),
                     conditions={8: ("0.029", "1"), 9: ("0.029", "½"), 10: ("0.029", "⅓"),
                                 11: ("0.050", "1"), 12: ("0.050", "½"), 13: ("0.050", "⅓")}),
    "subcort": dict(study="sim_subcort", exam=9907, region="put", suffix="_subcort",
                    truths=(("ideal_put.COORD", "putamen (L)"),
                            ("ideal_wm75_subslab.COORD", "white matter (wm75, L basal-ganglia slab)")),
                    conditions={8: ("0.038", "1"), 9: ("0.038", "½"), 10: ("0.038", "⅓"),
                                11: ("0.057", "1"), 12: ("0.057", "½"), 13: ("0.057", "⅓")}),
}
C = SETS[SET]
STUDY, REGION = C["study"], C["region"]
CONDITIONS = C["conditions"]
TABLE_SCAN, TABLE_REGION = f"{STUDY}_10", REGION
CORE = ["NAA", "Glu", "Gln", "GPC+Pch", "MYO", "Gly+MYO", "GABA"]
BLUE, ORANGE = "#1f4e79", "#FFE0B2"


def crop_fit(src: Path, dst: Path) -> Path:
    """An LCModel plot cropped to its spectrum (the anchor schematic's crop)."""
    Image.open(src).convert("RGB").crop((90, 225, 1225, 1205)).save(dst)
    return dst


# ---------------------------------------------------------------- panels
def truth_panel(dst: Path) -> Path:
    """The two fitted averages: data, metabolite fit, non-metabolite background."""
    d = default_truth_dir()
    fig, axs = plt.subplots(2, 1, figsize=(4.2, 4.4), sharex=True)
    for ax, (name, label) in zip(axs, C["truths"]):
        c = read_coord(d / name)
        ppm = np.asarray(c.ppm)
        scale = np.max(np.asarray(c.data))
        ax.plot(ppm, np.asarray(c.data) / scale, color="0.15", lw=0.8, label="5-session average")
        ax.plot(ppm, np.asarray(c.fit) / scale, color="#c0392b", lw=1.0, label="LCModel fit")
        ax.plot(ppm, np.asarray(c.composite()) / scale, color="#2e86ab", lw=1.0,
                label="non-metabolite background")
        ax.set_xlim(4.2, 0.2); ax.set_yticks([])
        ax.set_title(label, fontsize=9, loc="left")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axs[0].legend(fontsize=6.5, frameon=False, loc="upper right")
    axs[1].set_xlabel("ppm", fontsize=8)
    fig.tight_layout()
    fig.savefig(dst, dpi=200); plt.close(fig)
    return dst


def conditions_panel(dst: Path) -> Path:
    """The regional fit of each condition, 2 rows (linewidth) x 3 columns (S/N)."""
    fig, axs = plt.subplots(2, 3, figsize=(6.0, 3.9))
    for ax, (s, (fwhm, frac)) in zip(axs.ravel(), CONDITIONS.items()):
        ax.imshow(Image.open(SRC / f"{STUDY}_{s}_{REGION}.png").convert("RGB")
                  .crop((90, 225, 1225, 1205)))
        ax.set_axis_off()
        ax.set_title(f"series {s}: {fwhm} ppm, S/N × {frac}", fontsize=7.5)
    fig.tight_layout(pad=0.3, h_pad=1.0)
    fig.savefig(dst, dpi=200); plt.close(fig)
    return dst


def table_panel(dst: Path) -> Path:
    """Core rows of one region against the ideal sim truth, exceeding cells shaded."""
    t = pd.read_csv(SRC / f"{TABLE_SCAN}_regional_results_all.csv")
    t = t[(t.structure == TABLE_REGION) & t.metabolite.isin(CORE)].copy()
    t["order"] = t.metabolite.map({m: i for i, m in enumerate(CORE)})
    t = t.sort_values("order")
    cols = ["metabolite", "conc_mM_est", "ref_mM", "delta_mM", "sd_mM"]
    head = ["metabolite", "est. mM", "truth mM", "Δ mM", "SD mM"]
    cells = [[r.metabolite] + [f"{getattr(r, c):.2f}" for c in cols[1:]] for r in t.itertuples()]
    fig, ax = plt.subplots(figsize=(4.4, 0.32 * (len(cells) + 1) + 0.35))
    ax.set_axis_off()
    tb = ax.table(cellText=cells, colLabels=head, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.25)
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if i == 0:
            cell.set_facecolor("#e8eef5"); cell.set_text_props(fontweight="bold")
        elif j == 3 and str(t.iloc[i - 1].exceeds_sd) == "True":
            cell.set_facecolor(ORANGE); cell.set_text_props(fontweight="bold")
    ax.set_title(f"{TABLE_SCAN}, {TABLE_REGION}, vs ideal sim truth", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(dst, dpi=220); plt.close(fig)
    return dst


P = {
    "truth": truth_panel(OUT / "p1_truth.png"),
    "ce": SRC / f"{STUDY}_8_panelCE.png",
    "conds": conditions_panel(OUT / "p3_conditions.png"),
    "svs_seg": SRC / f"{C['exam']}_svs15_seg.png",
    "svs_fit": crop_fit(SRC / f"{STUDY}_svs15.png", OUT / "p4_svs_fit.png"),
    "table": table_panel(OUT / "p5_table.png"),
}

TXT = {
    "t1": ("1  Ground truth (in vivo)",
           "• Average the anatomically segmented ACC and wm75 spectra of five focal-MRSI "
           "studies with exemplary spectral quality.\n"
           "• Fit each average: its metabolites are the truth, its spline + MM + lipid the "
           "non-metabolite background.\n"
           "• Unmix the two regions into pure grey and white matter."),
    "t2": ("2  Synthetic study",
           "MNI152 T1 placed in a real session's scanner frame; its labels assign each "
           "voxel GM / WM / CSF content and the matching truth."),
    "t3": ("3  32-channel GE P-files from the truth",
           "Six MRSI series: two linewidths × three S/N, with measured B0, eddy-current "
           "phase, coil sensitivities and coil noise. Processed by the same recon and "
           "LCModel as in vivo data."),
    "t4": ("4  SVS anchor + T1",
           "A simulated ACC voxel with water reference sets the mM scale; the "
           "open-source T1 is the anatomy."),
    "t5": ("5  Standard reference",
           "• Highlight differences from the truth that exceed the estimate's own SD.\n"
           "• Expose bias from S/N, linewidth, non-metabolite background, reconstruction "
           "and fitting choices."),
}
TITLE = "Simulated MRSI with a known truth: from in vivo spectra to a standard reference"
if SET == "subcort":
    TITLE = ("Simulated subcortical MRSI (left basal ganglia, putamen): from in vivo spectra "
             "to a standard reference")
    TXT.update({
        "t1": ("1  Ground truth (in vivo)",
               "• Average the segmented putamen and wm75 spectra of five left basal-ganglia "
               "MRSI studies (legacy 14 × 14 slab).\n"
               "• Fit each average: its metabolites are the truth, its spline + MM + lipid the "
               "non-metabolite background.\n"
               "• Unmix into subcortical grey and white matter; cortical grey keeps the ACC "
               "truth. Putamen tCr 10.0 mM from three water-referenced BG voxels, corrected "
               "for its shorter water T2 (R2* above ACC)."),
        "t2": ("2  Synthetic study",
               "The same MNI152 T1 and scanner frame as the cortical study; its labels assign "
               "each voxel cortical GM / subcortical GM / WM / CSF and the matching truth."),
        "t3": ("3  32-channel GE P-files from the truth",
               "Six series of the left subcortical slab: putamen FWHM 0.038 / 0.057 ppm × "
               "S/N 1, ½, ⅓ of the average's (37), with B0, eddy-current phase, coil "
               "sensitivities and coil noise. Same recon and LCModel as in vivo."),
        "t4": ("4  SVS anchor + T1",
               "A simulated SV L BG voxel with water reference sets the mM scale; the "
               "open-source T1 is the anatomy."),
        "t5": ("5  Standard reference",
               "• Highlight differences from the truth that exceed the estimate's own SD.\n"
               "• Lower resolution than the cortical slab: Glu / Gln follow the background "
               "split; tCho and Gly+MYO are robust."),
    })

# ---------------------------------------------------------------- PNG preview
fig = plt.figure(figsize=(13.333, 7.5))
ax_at = lambda x, y, w, h: fig.add_axes([x, y, w, h])


def show(rect, path):
    a = ax_at(*rect); a.imshow(Image.open(path)); a.set_axis_off()


T = fig.add_axes([0, 0, 1, 1]); T.set_axis_off(); T.set_xlim(0, 1); T.set_ylim(0, 1)


def caption(x, y, w, key, size=9):
    head, body = TXT[key]
    T.text(x, y, head, fontsize=10.5, fontweight="bold", color=BLUE, va="top")
    import textwrap
    lines = []
    for par in body.split("\n"):
        lines += textwrap.wrap(par, width=int(w * 165), subsequent_indent="  "
                               if par.startswith("•") else "")
    T.text(x, y - 0.035, "\n".join(lines), fontsize=size, va="top", linespacing=1.25)


T.text(0.5, 0.975, TITLE, ha="center", va="top", fontsize=15, fontweight="bold")
show((0.01, 0.42, 0.22, 0.46), P["truth"]); caption(0.015, 0.40, 0.21, "t1")
show((0.24, 0.44, 0.165, 0.42), P["ce"]); caption(0.245, 0.40, 0.165, "t2")
show((0.415, 0.43, 0.33, 0.45), P["conds"]); caption(0.42, 0.40, 0.32, "t3")
show((0.755, 0.67, 0.11, 0.20), P["svs_seg"]); show((0.865, 0.67, 0.13, 0.20), P["svs_fit"])
caption(0.76, 0.655, 0.235, "t4")
caption(0.76, 0.47, 0.235, "t5")
show((0.75, 0.01, 0.245, 0.28), P["table"])
arrow = lambda a, b: T.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16,
                                                lw=1.8, color=BLUE))
arrow((0.228, 0.66), (0.243, 0.66)); arrow((0.405, 0.66), (0.418, 0.66))
arrow((0.745, 0.76), (0.758, 0.76)); arrow((0.74, 0.465), (0.757, 0.465))
fig.savefig(OUT / f"sim_schematic{C['suffix']}.png", dpi=170)
print("wrote", OUT / f"sim_schematic{C['suffix']}.png")

# ---------------------------------------------------------------- PPTX
from lxml import etree  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
s = prs.slides.add_slide(prs.slide_layouts[6])


def pic(path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def text(key_or_text, x, y, w, h, size=11, title=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    head, body = TXT[key_or_text] if key_or_text in TXT else (None, key_or_text)
    lines = ([head] if head else []) + body.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        for r in p.runs:
            r.font.size = Pt(18 if title else (12 if (head and i == 0) else size))
            r.font.bold = title or (head is not None and i == 0)
            r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79) if (head and i == 0) else RGBColor(0x1A, 0x1A, 0x1A)


def arrow_pp(x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = RGBColor(0x1F, 0x4E, 0x79); c.line.width = Pt(2.25)
    etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd")).set("type", "triangle")


text(TITLE, 0.3, 0.1, 12.7, 0.5, title=True)
pic(P["truth"], 0.15, 0.85, w=2.95); text("t1", 0.15, 4.05, 2.95, 2.8, size=10)
pic(P["ce"], 3.25, 0.95, w=2.2); text("t2", 3.25, 3.3, 2.2, 1.6, size=10)
pic(P["conds"], 5.6, 0.85, w=4.3); text("t3", 5.6, 3.7, 4.3, 1.4, size=10)
pic(P["svs_seg"], 10.05, 0.85, w=1.45); pic(P["svs_fit"], 11.55, 0.85, w=1.65)
text("t4", 10.05, 2.35, 3.2, 1.2, size=10)
text("t5", 10.05, 3.45, 3.2, 1.6, size=10)
pic(P["table"], 10.0, 4.95, w=3.25)
arrow_pp(3.1, 2.2, 3.25, 2.2); arrow_pp(5.45, 2.2, 5.6, 2.2); arrow_pp(9.9, 1.6, 10.05, 1.6)
prs.save(OUT / f"Simulation_schematic{C['suffix']}.pptx")
print("wrote", OUT / f"Simulation_schematic{C['suffix']}.pptx")
