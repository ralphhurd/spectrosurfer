"""Montage slides of the regional LCModel fits, 20 per slide (5 x 4), per region (RH, 2026-10-23).

For each region, the MRSI acquisitions (or, with ``--svs``, the single voxels) of ``<region>_lcmodel_fits.xlsx`` (same rows,
same order; rejected studies already out) are tiled from their fit pages
``<scan>_regions/<scan>_<region>.png`` (``<scan>_svs/<scan>_<voxel>.png``), each captioned with the scan, S/N, FWHM and
the quality gate. Tiles that failed the gate get an amber frame. One deck holds
every region, a title strip per slide naming the region and the slide's range.

    uv run --with python-pptx python scripts/regional_tables/fit_montage.py put pal caud ins thal

Output holds subject data: ``--out`` (default ``~/Desktop/region_tables``), never git.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

GUI = Path.home() / "Desktop" / "GUI_output"
COLS, ROWS = 5, 4
NAMES = {"put": "Putamen", "pal": "Pallidum", "caud": "Caudate", "ins": "Insula",
         "thal": "Thalamus", "acc": "ACC", "nacc": "Nucleus accumbens"}
AMBER = RGBColor(0xE0, 0x9A, 0x00)


def tile(png: Path, scratch: Path, width: int = 1300) -> Path:
    """The fit page without its empty top margin, downsampled for the deck."""
    im = Image.open(png).convert("RGB")
    w, h = im.size
    im = im.crop((int(0.04 * w), int(0.09 * h), w, h))      # keep the title line
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    out = scratch / f"{png.stem}.png"
    im.quantize(colors=32, method=Image.Quantize.MEDIANCUT).save(out, optimize=True)  # line art
    return out


def build(regions: list[str], tables: Path, out: Path, kind: str = "MRSI") -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    top, gap, cap = 0.45, 0.06, 0.2
    cell_w = (13.333 - 0.2) / COLS
    cell_h = (7.5 - top - 0.05) / ROWS
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for region in regions:
            mrsi = pd.read_excel(tables / f"{region}_lcmodel_fits.xlsx", sheet_name=kind)
            n = len(mrsi)
            for start in range(0, n, COLS * ROWS):
                chunk = mrsi.iloc[start:start + COLS * ROWS]
                slide = prs.slides.add_slide(blank)
                tb = slide.shapes.add_textbox(Inches(0.15), Inches(0.05), Inches(13), Inches(0.35))
                p = tb.text_frame.paragraphs[0]
                what = "MRSI regional fits" if kind == "MRSI" else "single-voxel fits"
                key = "" if kind == "MRSI" else f"; caption: testcsi number, voxel, {region} fraction"
                p.text = (f"{NAMES.get(region, region)} ({region}) — {what} "
                          f"{start + 1}–{start + len(chunk)} of {n}   "
                          f"(amber frame: failed the spectral-quality gate{key})")
                p.font.size, p.font.bold = Pt(16), True
                for k, r in enumerate(chunk.itertuples()):
                    x = 0.1 + (k % COLS) * cell_w
                    y = top + (k // COLS) * cell_h
                    if kind == "MRSI":
                        png = GUI / f"{r.scan}_regions" / f"{r.scan}_{region}.png"
                        label = r.scan
                    else:
                        png = GUI / f"{r.scan}_svs" / f"{r.scan}_{r.voxel}.png"
                        label = f"{r.scan.removeprefix('testcsi')} {r.voxel} {getattr(r, f'{region}_frac'):.0%}"
                    img_h = cell_h - cap - gap - 0.04
                    if png.is_file():
                        t = tile(png, scratch)
                        with Image.open(t) as im:
                            aspect = im.width / im.height
                        w = min(cell_w - gap, img_h * aspect)
                        h = w / aspect
                        pic = slide.shapes.add_picture(str(t), Inches(x + (cell_w - w) / 2),
                                                       Inches(y), Inches(w), Inches(h))
                        if str(r.quality_pass) == "False":
                            pic.line.color.rgb = AMBER
                            pic.line.width = Pt(2.5)
                    cb = slide.shapes.add_textbox(Inches(x), Inches(y + img_h + 0.04), Inches(cell_w),
                                                  Inches(cap))
                    cb.text_frame.margin_top = cb.text_frame.margin_bottom = 0
                    q = cb.text_frame.paragraphs[0]
                    gate = "" if str(r.quality_pass) != "False" else ("  gate fail" if kind == "MRSI" else "  FAIL")
                    q.text = (f"{label}  S/N {r.snr:g}  FWHM {r.fwhm_ppm:.3f}{gate}"
                              if png.is_file() else f"{label}: no fit page")
                    q.font.size = Pt(8.5)
                    if gate:
                        q.font.color.rgb = AMBER
                        q.font.bold = True
        out.parent.mkdir(parents=True, exist_ok=True)
        prs.save(out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("regions", nargs="+")
    ap.add_argument("--tables", type=Path, default=Path.home() / "Desktop" / "region_tables")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--svs", action="store_true",
                    help="tile the single-voxel fits (the workbook's SVS sheet) instead")
    a = ap.parse_args()
    tables = a.tables.expanduser()
    kind = "SVS" if a.svs else "MRSI"
    out = a.out or tables / f"{kind.lower()}_fit_montage_{'_'.join(a.regions)}.pptx"
    print("wrote", build(a.regions, tables, out, kind))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
