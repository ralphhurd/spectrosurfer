"""Desktop-app screenshots for the manual, on the permitted-only roots.

Anatomy, the Draw ROI window (on roi_example.py's root) and Recon + fit on testcsi35;
Results and Figures on testcsi39_8.
The window never takes keyboard focus (see ``_common.unfocusable``).
"""
import sys

from PySide6.QtWidgets import QApplication, QLabel

from _common import DATA_ROOT, GUI_OUTPUT, ROOT_OUT, SHOTS, SHOWN_OUT, SIMS_ROOT, WORK, pump, unfocusable

ROI_OUT = WORK / "roi_out"
from mrsi_pipeline import APP_NAME
from mrsi_pipeline.ui.app import AppWindow, app_icon

SHOTS.mkdir(parents=True, exist_ok=True)
app = QApplication(sys.argv); app.setApplicationName(APP_NAME); app.setWindowIcon(app_icon())
win = AppWindow()
lbl = win.anatomy.out_label          # display only: the default root, not the scratch copy
lbl.setText = lambda _t: QLabel.setText(lbl, str(GUI_OUTPUT))
unfocusable(win)
win.resize(1100, 860); win.show()
# Common, whatever workspace the app last saved; then point it at the scratch copy.
win.workspace_combo.setCurrentIndex(win.workspace_combo.findData("common")); pump(app, 0.3)
win.recon.out_dir_edit.setText(str(ROOT_OUT))


def study(name):
    win.recon.data_dir_edit.setText(str(DATA_ROOT / name)); pump(app, 3)


def grab(name, idx):
    win.tabs.setCurrentIndex(idx); pump(app, 0.8)
    edit = win.recon.out_dir_edit
    real = edit.text()
    edit.blockSignals(True); edit.setText(SHOWN_OUT)
    pump(app, 0.3); win.grab().save(str(SHOTS / f"{name}.png"))
    edit.setText(real); edit.blockSignals(False)
    print("saved", name, win.width(), win.height())


study("testcsi35")
grab("gui_anatomy", 0)
grab("gui_recon", 1)

# The Draw ROI window on the ROI example (roi_example.py): series 8's box, slice 5 of 10.
win.recon.out_dir_edit.setText(str(ROI_OUT)); pump(app, 1)
win.tabs.setCurrentIndex(0); pump(app, 0.5)
print("manual ROI:", win.anatomy.roi_label.text())
win.anatomy.roi_btn.click(); pump(app, 3)
ed = win.anatomy._roi_editor
unfocusable(ed); ed.resize(1000, 820); pump(app, 0.5)
ed.box_combo.setCurrentIndex(ed.box_combo.findText("series 8")); ed.go_to_box()
for _ in range(4):
    ed.next_btn.click()
pump(app, 0.5); ed.canvas.draw(); pump(app, 0.5)
print("editor:", ed.box_readout())
ed.grab().save(str(SHOTS / "gui_roi_editor.png")); print("saved gui_roi_editor")
ed.editor.dirty = False; ed.close(); pump(app, 0.3)
win.recon.out_dir_edit.setText(str(ROOT_OUT)); pump(app, 1)

study("testcsi39")
res = win.segmentation
res.refresh_fits()
res.fit_combo.setCurrentText("testcsi39_8"); res.scan_id_edit.setText("testcsi39_8")
res.run(); pump(app, 3); print("results:", res.status.text())
grab("gui39_results", 2)

img = win.imaging
img.refresh_fits()
img.fit_combo.setCurrentText("testcsi39_8"); img._selected_scan_id = "testcsi39_8"
img.discover(); pump(app, 1)
print("figures inputs:", img.t1_label.text(), img.pfile_label.text(), "|", img.phase_combo.currentText())
img.render()
for _ in range(240):
    pump(app, 0.5)
    if img.fig_tabs.count():
        break
names = [img.fig_tabs.tabText(i) for i in range(img.fig_tabs.count())]
if "Panel D" in names:
    img.fig_tabs.setCurrentIndex(names.index("Panel D")); grab("gui39_figures_D", 3)

# The simulated study on Recon + fit, with its stored reference (ideal sim truth)
# shown in the Reference panel, and the Reference dialog itself.
win.recon.data_dir_edit.setText(str(SIMS_ROOT / "sim_cortical")); pump(app, 3)
win.recon.refresh_reference(); pump(app, 1)
panel = win.recon.reference_panel
if panel.scan.findText("sim_cortical_8") >= 0:
    panel.scan.setCurrentText("sim_cortical_8"); pump(app, 0.5)
win.resize(1100, 1300); pump(app, 1)        # room for the comparison table
print("reference panel:", panel.status.text())
grab("gui_sim_reference", 1)
from mrsi_pipeline.ui.reference_panel import ReferenceDialog
dlg = ReferenceDialog(ROOT_OUT, win, current={"kind": "truth"})
unfocusable(dlg); dlg.show(); pump(app, 0.5)
dlg.grab().save(str(SHOTS / "gui_reference_dialog.png")); print("saved gui_reference_dialog")
dlg.close()
win.close()
