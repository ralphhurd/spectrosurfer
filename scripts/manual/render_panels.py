"""Figure panels for the manual, drawn with the current code into WORK.

* ``panels39/``: panels A, B, D, E and C+E of testcsi39_8 drawn live; panel C
  and the megre figure copied from the study's ``<exam>_figures``.
* ``panels/``: testcsi35's SVS box/segmentation and SVS megre figures, copied.
GUI_output is only read.
"""
import shutil
import sys

from PySide6.QtWidgets import QApplication

from _common import DATA_ROOT, GUI_OUTPUT, PANELS, PANELS39, PERMITTED, pump
from mrsi_pipeline.ui.app import AppWindow

SIZES = {"A": (8, 4.4), "B": (8.6, 4.4), "D": (6, 6), "E": (6, 6)}
app = QApplication(sys.argv); w = AppWindow()
w.recon.out_dir_edit.setText(str(GUI_OUTPUT))          # read-only use
w.recon.data_dir_edit.setText(str(DATA_ROOT / "testcsi39"))
pump(app, 2)
img = w.imaging; img.refresh_fits()
img.fit_combo.setCurrentText("testcsi39_8"); img._selected_scan_id = "testcsi39_8"
img.discover(); img.render()
for _ in range(240):                                   # the render runs in the background
    pump(app, 0.5)
    if getattr(img, "_result", None) is not None:
        break
else:
    raise SystemExit("the panels did not render within 2 minutes")
print("phase used:", img.phase_combo.currentText())

PANELS39.mkdir(parents=True, exist_ok=True)
r = img._result
for name, fig in (("A", r.figA), ("B", r.figB), ("D", r.figD), ("E", r.figE)):
    if fig is not None:
        fig.set_size_inches(*SIZES[name])
        fig.savefig(PANELS39 / f"panel{name}.png", dpi=150, bbox_inches="tight", pad_inches=0.05)
ce = img._panel_ce_live()                              # drawn fresh, current title
if ce is not None:
    ce.set_size_inches(6, 6)
    ce.savefig(PANELS39 / "panelCE.png", dpi=150, bbox_inches="tight", pad_inches=0.05)
src = GUI_OUTPUT / f"{PERMITTED['testcsi39']}_figures"
for name in ("panelC", "megre"):
    shutil.copyfile(src / f"testcsi39_8_{name}.png", PANELS39 / f"{name}.png")

PANELS.mkdir(parents=True, exist_ok=True)
exam = PERMITTED["testcsi35"]
src = GUI_OUTPUT / f"{exam}_figures"
shutil.copyfile(src / f"{exam}_svs15_megre.png", PANELS / "svs15_megre.png")
for n in ("box", "seg"):
    shutil.copyfile(src / f"{exam}_svs11_{n}.png", PANELS / f"svs11_{n}.png")
print(sorted(p.name for p in PANELS39.iterdir()), sorted(p.name for p in PANELS.iterdir()))
