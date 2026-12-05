"""Paths and helpers shared by the manual build scripts (see README.md).

Everything the scripts write goes under WORK, outside the repo: the screenshots
and panels show subject brains and must never be committed.
"""
import os
import time
from pathlib import Path

#: Scratch folder for every generated image and the built manual.
WORK = Path(os.environ.get("MANUAL_WORK", Path.home() / "Desktop/manual_build")).expanduser()
#: The real data and output roots. Read only: nothing here writes into them.
DATA_ROOT = Path.home() / "Desktop/MRS_data/cni/spectrowips"
GUI_OUTPUT = Path.home() / "Desktop/GUI_output"
#: Word template (styles, numbering, page setup): RH's 2026-10-01 draft, else (it was
#: tidied away by 12-04) the newest manual already built in WORK, which carries the
#: same styles; only its styles are used, the body is emptied.
_RH_TEMPLATE = Path.home() / "Desktop/MRSI_Pipeline_Manual_10012026reh.docx"
_BUILT = sorted((Path.home() / "Desktop/manual_build").glob("SpectroSurfer_Manual_*.docx"),
                key=lambda p: p.stat().st_mtime)
TEMPLATE = Path(os.environ.get(
    "MANUAL_TEMPLATE", _RH_TEMPLATE if _RH_TEMPLATE.exists() or not _BUILT else _BUILT[-1])).expanduser()

#: Sessions whose images may appear: every testcsi volunteer session (RH, 2026-12-04:
#: "all of the testcsi studies are from volunteers with full permission to use"; until
#: then only V2-V8). Each maps to its exam number, the prefix of its ``<exam>_figures``
#: folder: the exam folder of a Flywheel download, or, for a session Flywheel exported
#: as ``unknown``, the prefix of its zip names.
def _exam(study: Path) -> str | None:
    for d in sorted(study.iterdir()):
        if d.is_dir() and d.name.isdigit():
            return d.name
    for z in sorted(study.glob("unknown/*/*.zip")):
        head = z.name.split("_", 1)[0]
        if head.isdigit():
            return head
    return None


PERMITTED = {d.name: e for d in sorted(DATA_ROOT.glob("testcsi*"))
             if d.is_dir() and d.name[7:].isdigit() and (e := _exam(d))}

#: The simulated studies (synthetic: no subject, no permission needed) and their
#: container under the data root, with the ground truth beside them in truth/.
SIMS_ROOT = Path.home() / "Desktop/MRS_data/mrsi_sims"
SIMS = {"sim_cortical": "9901"}

#: The permitted-only roots made by make_roots.py, for the screenshots.
ROOT_DATA, ROOT_OUT = WORK / "data", WORK / "out"
#: The private root (Scratch and Private workspaces) served beside them (scratch_fit.py).
PRIVATE = WORK / "private"
SHOTS, PANELS, PANELS39, ANCHOR = (WORK / n for n in ("shots", "panels", "panels39", "anchor"))
#: What screenshots show in place of the scratch roots.
SHOWN_DATA, SHOWN_OUT = "~/Desktop/MRS_data", "~/Desktop/GUI_output"


def pump(app, seconds=0.5):
    """Run the Qt event loop for a while."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)


def unfocusable(win):
    """Show a window that never takes keyboard focus, so typing in another app
    while the screenshots run cannot land in its fields."""
    from PySide6.QtCore import Qt
    win.setAttribute(Qt.WA_ShowWithoutActivating, True)
    win.setWindowFlag(Qt.WindowDoesNotAcceptFocus, True)
