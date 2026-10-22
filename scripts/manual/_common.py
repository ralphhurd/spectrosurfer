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
#: Word template (styles, numbering, page setup): RH's 2026-10-01 draft.
TEMPLATE = Path(os.environ.get(
    "MANUAL_TEMPLATE", Path.home() / "Desktop/MRSI_Pipeline_Manual_10012026reh.docx")).expanduser()

#: The seven matched volunteers (V2–V8) with permission for figures, and each
#: session's exam number (the prefix of its ``<exam>_figures`` folder).
PERMITTED = {
    "testcsi25": "25364", "testcsi26": "25401", "testcsi27": "25677", "testcsi28": "25701",
    "testcsi29": "25716", "testcsi30": "25741", "testcsi31": "25745", "testcsi32": "25756",
    "testcsi34": "25832", "testcsi35": "25838", "testcsi36": "25844", "testcsi37": "25875",
    "testcsi39": "25953", "testcsi40": "25986",
}

#: The simulated studies (synthetic: no subject, no permission needed) and their
#: container under the data root, with the ground truth beside them in truth/.
SIMS_ROOT = Path.home() / "Desktop/MRS_data/mrsi_sims"
SIMS = {"sim_cortical": "9901"}

#: The permitted-only roots made by make_roots.py, for the screenshots.
ROOT_DATA, ROOT_OUT = WORK / "data", WORK / "out"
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
