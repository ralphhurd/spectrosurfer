"""testcsi35's MRSinMRS document as the builder's choices make it, and its first page
as a PNG for the manual (section 12.6).

Writes into WORK only: the document is built from the permitted-only output root and
exported to PDF through Microsoft Word (not LibreOffice, which substitutes fonts).
Run make_roots.py first; needs PyMuPDF (`uv run --with pymupdf`).
"""
import subprocess

from _common import ROOT_DATA, ROOT_OUT, SHOTS, WORK

docx = WORK / "mrsinmrs_testcsi35.docx"
pdf = docx.with_suffix(".pdf")
SHOTS.mkdir(parents=True, exist_ok=True)
for f in (docx, pdf):
    f.unlink(missing_ok=True)
subprocess.run(["uv", "run", "--extra", "report", "mrsi-mrsinmrs", "--study", "testcsi35",
                "--out-root", str(ROOT_OUT), "--data-root", str(ROOT_DATA),
                "--use-selection", "--out", str(docx)], check=True)
# Word is sandboxed: export from a copy in its own container, which needs no file-access
# grant, then move the PDF back. Where that folder cannot be written (a sandboxed
# shell), export in place: Word asks once for access to the folder, then remembers it.
import shutil
from pathlib import Path
box = Path.home() / "Library/Containers/com.microsoft.Word/Data/Documents/export"
try:
    box.mkdir(parents=True, exist_ok=True)
    cdocx, cpdf = box / docx.name, box / pdf.name
    shutil.copy(docx, cdocx)
    cpdf.unlink(missing_ok=True)
except PermissionError:
    box, cdocx, cpdf = None, docx, pdf
script = f'''
tell application "Microsoft Word"
    open POSIX file "{cdocx}"
    set d to active document
    save as d file name (POSIX file "{cpdf}" as string) file format format PDF
    close d saving no
end tell
'''
subprocess.run(["osascript", "-e", script], check=True)
if box is not None:
    shutil.move(cpdf, pdf)
    cdocx.unlink()
png = SHOTS / "mrsinmrs_docx_p1.png"
import fitz   # PyMuPDF (uv run --with pymupdf): page 1 at 200 dpi
with fitz.open(pdf) as d:
    d[0].get_pixmap(dpi=200).save(png)
print("wrote", png)
