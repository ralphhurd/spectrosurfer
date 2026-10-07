"""Assemble the SVS tCr anchor schematic (PNG for the manual, editable PPTX)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

from _common import ANCHOR as D
N = json.loads((D / "anchor_numbers.json").read_text())
img = lambda n: Image.open(D / n)

CARRY = (f"× (1 + 0.3·{N['reg_gm']:.2f})\n÷ (1 + 0.3·{N['svs_gm']:.2f})"
         f"\n= × {N['factor']:.3f}")
SVS_BOX = (f"SVS tCr (water-referenced)\n{N['svs_tcr_af']:.2f} mM apparent\n"
           f"{N['svs_tcr_mm']:.2f} mM T2-corrected")
MRSI_BOX = (f"MRSI acc tCr (estimated)\n{N['reg_tcr_af']:.2f} mM apparent\n"
            f"{N['reg_tcr_mm']:.2f} mM T2-corrected")
APPLY = (f"every metabolite M in the region:\n"
         f"conc_af_est(M) = ratio(M/tCr) × {N['reg_tcr_af']:.2f}\n"
         f"conc_mM_est(M) = conc_af_est(M) / e^(−TE/T2_M)\n"
         f"e.g. NAA+NAAG {N['naa_mm']:.1f} mM, Glu {N['glu_mm']:.2f} mM")
GM_NOTE = (f"gm′ = gm/(gm+wm): voxel {N['svs_gm']:.2f}, region {N['reg_gm']:.2f}\n"
           "tCr(GM) = 1.3 × tCr(WM)")

# ---------------------------------------------------------------- PNG
fig = plt.figure(figsize=(13, 7.6))
W = lambda x, y, w, h: fig.add_axes([x, y, w, h])
boxstyle = dict(boxstyle="round,pad=0.5", fc="#fff8dc", ec="#b8860b", lw=1.2)

def show(ax, im, title):
    ax.imshow(im); ax.set_axis_off(); ax.set_title(title, fontsize=10, fontweight="bold")

show(W(0.01, 0.52, 0.22, 0.42), img("anchor_svs_seg.png"),
     f"1  SVS anchor: ACC voxel ({N['acc_pct']:.0f} % acc)")
show(W(0.25, 0.56, 0.20, 0.34), img("anchor_svs_comp.png"), "2  Its composition")
show(W(0.47, 0.54, 0.30, 0.40), img("anchor_svs_fit.png"), "3  Water-referenced LCModel fit")
show(W(0.01, 0.03, 0.22, 0.42), img("anchor_mrsi_seg.png"), "4  MRSI grid: acc region cells")
show(W(0.47, 0.04, 0.30, 0.40), img("anchor_mrsi_fit.png"), "5  acc regional fit (tCr ratios)")

T = fig.add_axes([0, 0, 1, 1]); T.set_axis_off(); T.set_xlim(0, 1); T.set_ylim(0, 1)
T.text(0.885, 0.76, SVS_BOX, ha="center", va="center", fontsize=10.5, bbox=boxstyle)
T.text(0.885, 0.26, MRSI_BOX, ha="center", va="center", fontsize=10.5, bbox=boxstyle)
T.text(0.93, 0.505, "tissue correction\n" + CARRY, ha="center", va="center", fontsize=9)
T.text(0.35, 0.47, GM_NOTE, ha="center", va="center", fontsize=9,
       bbox=dict(boxstyle="round,pad=0.4", fc="#f2f2f2", ec="#999999"))
T.text(0.86, 0.075, APPLY, ha="center", va="center", fontsize=8.5)
arrow = lambda a, b, **k: T.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14,
                                                     lw=1.6, color="#1f4e79", **k))
arrow((0.775, 0.75), (0.818, 0.75))                       # SVS fit -> tCr
arrow((0.775, 0.25), (0.818, 0.25))                       # MRSI fit -> tCr
arrow((0.835, 0.685), (0.835, 0.335))                     # carry down
arrow((0.235, 0.73), (0.255, 0.73))                       # seg -> composition
arrow((0.235, 0.24), (0.47, 0.24))                        # region -> its fit
fig.suptitle("SVS anchor: estimated mM for cortical MRSI — testcsi35, MRSI series 8, SVS series 15",
             fontsize=12, y=0.995)
fig.savefig(D / "anchor_schematic.png", dpi=170)
print("wrote", D / "anchor_schematic.png")

# ---------------------------------------------------------------- PPTX
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.util import Inches, Pt

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
s = prs.slides.add_slide(prs.slide_layouts[6])

def pic(name, x, y, w):
    s.shapes.add_picture(str(D / name), Inches(x), Inches(y), width=Inches(w))

def text(t, x, y, w, h, size=12, box=False, bold_first=False):
    shp = (s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
           if box else s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)))
    if box:
        shp.fill.solid(); shp.fill.fore_color.rgb = RGBColor(0xFF, 0xF8, 0xDC)
        shp.line.color.rgb = RGBColor(0xB8, 0x86, 0x0B)
    tf = shp.text_frame; tf.word_wrap = True
    for i, line in enumerate(t.split("\n")):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.text = line
        for r in para.runs:
            r.font.size = Pt(size); r.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
            r.font.bold = bold_first and i == 0
    return shp

def arrow(x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = RGBColor(0x1F, 0x4E, 0x79); c.line.width = Pt(2)
    ln = c.line._get_or_add_ln()
    from pptx.oxml.ns import qn
    from lxml import etree
    tail = etree.SubElement(ln, qn("a:tailEnd")); tail.set("type", "triangle")

text("SVS anchor: estimated mM for cortical MRSI — testcsi35, MRSI series 8, SVS series 15",
     0.3, 0.05, 12.5, 0.4, size=16)
text(f"1  SVS anchor: ACC voxel ({N['acc_pct']:.0f} % acc)", 0.2, 0.45, 3.2, 0.3, size=11)
pic("anchor_svs_seg.png", 0.2, 0.75, 2.9)
text("2  Its composition", 3.3, 0.45, 2.6, 0.3, size=11)
pic("anchor_svs_comp.png", 3.3, 0.85, 2.6)
text("3  Water-referenced LCModel fit", 6.2, 0.45, 3.8, 0.3, size=11)
pic("anchor_svs_fit.png", 6.2, 0.75, 3.8)
text(SVS_BOX, 10.4, 1.15, 2.7, 1.0, size=12, box=True, bold_first=True)
text("tissue correction\n" + CARRY, 11.9, 3.0, 1.4, 1.2, size=10)
text(GM_NOTE, 3.3, 3.1, 2.7, 0.8, size=10)
text(f"4  MRSI grid: acc region cells", 0.2, 3.95, 3.2, 0.3, size=11)
pic("anchor_mrsi_seg.png", 0.2, 4.25, 2.9)
text("5  acc regional fit (tCr ratios)", 6.2, 3.95, 3.8, 0.3, size=11)
pic("anchor_mrsi_fit.png", 6.2, 4.25, 3.8)
text(MRSI_BOX, 10.4, 4.7, 2.7, 1.0, size=12, box=True, bold_first=True)
text(APPLY, 10.0, 5.9, 3.3, 1.3, size=9)
arrow(3.1, 2.0, 3.3, 2.0); arrow(10.0, 1.65, 10.4, 1.65); arrow(10.0, 5.2, 10.4, 5.2)
arrow(11.75, 2.2, 11.75, 4.65); arrow(3.1, 5.6, 6.2, 5.6)
prs.save(D / "SVS_anchor_schematic.pptx")
print("wrote", D / "SVS_anchor_schematic.pptx")
