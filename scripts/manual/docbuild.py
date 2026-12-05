"""Shared helpers: build a docx on the old manual's styles from simple blocks.

Inline markup in text: **bold**, *italic*, `code`.
"""
import copy
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from _common import TEMPLATE
TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)")


def new_document():
    """The template with its body emptied (styles, numbering, page setup kept)."""
    doc = Document(str(TEMPLATE))
    body = doc.element.body
    sect = body.find(qn("w:sectPr"))
    for child in list(body):
        if child is not sect:
            body.remove(child)
    zoom = doc.settings.element.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    return doc


def runs(par, text, size=None, color=None):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"
            r.font.size = Pt(9)
        elif part.startswith("*"):
            r = par.add_run(part[1:-1]); r.italic = True
        else:
            r = par.add_run(part)
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
    return par


def _spacing(par, after):
    par.paragraph_format.space_after = Pt(after / 20)


def h1(doc, t, page_break=False):
    p = doc.add_paragraph(style="Heading 1")
    if page_break:
        p.paragraph_format.page_break_before = True
    runs(p, t)


def h2(doc, t):
    runs(doc.add_paragraph(style="Heading 2"), t)


def para(doc, t):
    p = doc.add_paragraph(); _spacing(p, 120); runs(p, t)
    return p


def bullets(doc, items):
    for t in items:
        p = doc.add_paragraph(style="List Bullet"); runs(p, t)


def code(doc, lines):
    lines = lines.strip("\n").split("\n") if isinstance(lines, str) else lines
    for i, line in enumerate(lines):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0 if i < len(lines) - 1 else 8)
        if i < len(lines) - 1:
            p.paragraph_format.keep_with_next = True
        p.paragraph_format.left_indent = Inches(0.25)
        r = p.add_run(line); r.font.name = "Consolas"; r.font.size = Pt(9)
        r._element.rPr.rFonts.set(qn("w:hAnsi"), "Consolas")


def image(doc, path, width_in, caption=None):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = bool(caption)
    p.add_run().add_picture(str(path), width=Inches(width_in))
    if caption:
        c = doc.add_paragraph(); _spacing(c, 200)
        runs(c, caption, size=9, color="444444")
        for r in c.runs:
            r.italic = True


def table(doc, rows, widths=None, bold_rows=()):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    try:
        t.style = "Table Grid"
    except Exception:
        pass
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            runs(p, str(val), size=9)
            if len(rows) <= 12 and i < len(rows) - 1:
                p.paragraph_format.keep_with_next = True   # a short table stays on one page
            if i == 0 or i in bold_rows:
                for r in p.runs:
                    r.bold = True
            if widths:
                cell.width = Inches(widths[j])
        if i == 0:
            for cell in t.rows[0].cells:
                tcPr = cell._element.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto")
                shd.set(qn("w:fill"), "E8EDF3")
                tcPr.append(shd)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def cover(doc, logo, title, subtitle, line3):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(logo), width=Inches(4.2))
    for text, size, color, bold in ((title, 22, None, True), (subtitle, 12, "444444", False),
                                    (line3, 10, "777777", False)):
        q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = q.add_run(text); r.font.size = Pt(size); r.bold = bold
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
