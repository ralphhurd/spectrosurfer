"""The tumor ROI drawing window (Anatomy tab, "Draw tumor ROI…").

Draws on the study's reference series (``imaging.reference``; the T1 by default)
in its native slices, so what is painted is never interpolated. Three classes
(enhancing, necrotic, edema); brush, eraser, polygon fill, undo; FastSurfer label
outlines and the MRSI/SVS boxes as guides; NIfTI import for masks drawn elsewhere.
Saving writes ``<out>/<scan>_seg/tumor_roi.nii.gz`` + ``tumor_roi.json``
(:mod:`mrsi_pipeline.segmentation.tumor`); the fractions change at the next fit,
which re-projects the labels onto the grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
)

from ..imaging.dicom import Volume
from ..segmentation import tumor
from ..segmentation.roi_draw import (VIEWS, MaskEditor, SliceMapper, disc_pixels,
                                     polygon_pixels)

#: Editor order of the classes, with their mask values.
CLASSES = [(tok, tumor.TOKEN_MASK_VALUE[tok]) for tok in ("tumor_enh", "tumor_nec", "tumor_edema")]


def _mask_rgba(mask2d: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    rgba = np.zeros(mask2d.shape + (4,))
    for tok, value in CLASSES:
        sel = mask2d == value
        if sel.any():
            rgba[sel, :3] = tumor.TUMOR_COLORS[tumor.TUMOR_LABELS[tok]]
            rgba[sel, 3] = alpha
    return rgba


def _edges(ids: np.ndarray) -> np.ndarray:
    """Pixels on a boundary between two different labels (either side nonzero)."""
    e = np.zeros(ids.shape, bool)
    d0 = ids[1:, :] != ids[:-1, :]
    d1 = ids[:, 1:] != ids[:, :-1]
    e[1:, :] |= d0
    e[:, 1:] |= d1
    return e & (ids > 0)


def _box_inside(points: np.ndarray, geom) -> np.ndarray:
    """Which world points lie inside ``geom``'s PRESS box."""
    d = points - np.asarray(geom.press_center, float)
    half = np.asarray(geom.press_size, float) / 2.0
    out = np.ones(points.shape[:-1], bool)
    for axis, h in zip((geom.row_dir, geom.col_dir, geom.normal), half):
        out &= np.abs(d @ np.asarray(axis, float)) <= h
    return out


class ImportMappingDialog(QDialog):
    """Map each value in an imported mask to a tumor class (or drop it)."""

    def __init__(self, values: list[int], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Import mask: label values")
        form = QFormLayout(self)
        form.addRow(QLabel("Assign each value in the file to a class. Defaults follow "
                           "BraTS (1 necrotic, 2 edema, 3 or 4 enhancing)."))
        self.combos: dict[int, QComboBox] = {}
        for v in values:
            c = QComboBox()
            c.addItem("(ignore)", None)
            for tok, _ in CLASSES:
                c.addItem(tumor.CLASS_NAMES[tok], tok)
            default = tumor.BRATS_MAPPING.get(v)
            if default is not None:
                c.setCurrentIndex(c.findData(default))
            self.combos[v] = c
            form.addRow(f"Value {v}", c)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def mapping(self) -> dict[int, str]:
        return {v: c.currentData() for v, c in self.combos.items() if c.currentData()}


class RoiEditor(QDialog):
    """Draw / edit the study's tumor ROI on the reference series."""

    def __init__(self, reference: Volume, *, out_root: Path, scan_id: str,
                 reference_choice=None, reference_label: str = "T1",
                 clip=None, labels: Volume | None = None, geometries=(),
                 existing: tumor.TumorROI | None = None, on_saved=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Tumor ROI — {scan_id}")
        self.reference = reference
        self.out_root, self.scan_id = Path(out_root), scan_id
        self.reference_choice = reference_choice
        self.labels = labels
        self.geometries = list(geometries)
        self.on_saved = on_saved
        self.map = SliceMapper(reference.affine, np.asarray(reference.data).shape)
        start = np.zeros(self.map.shape, np.uint8)
        self._note = ""
        if existing is not None:
            if not tumor.same_grid(existing.mask, reference):
                self._note = ("The saved ROI was drawn on another series; it has been "
                              "resampled (nearest neighbor) onto this one.")
            start = np.asarray(tumor.resample_mask(existing.mask, reference).data)
            water = existing.water
        else:
            water = dict(tumor.DEFAULT_TUMOR_WATER)
        self.editor = MaskEditor(start)
        from ..imaging.figures import resolve_window

        self._win = resolve_window(np.asarray(reference.data, float), clip=clip)
        self._view = "axial"
        self._index = {v: self.map.n_slices(v) // 2 for v in VIEWS}
        # Start on the slice through the ROI, else through the MRSI box.
        self._center_on_content()
        self._polygon: list[tuple[float, float]] = []
        self._painting = False
        self._lab_cache: dict = {}
        self._build_ui(reference_label, water)
        self._redraw(full=True)

    # --- layout ------------------------------------------------------------
    def _build_ui(self, reference_label: str, water: dict[str, float]) -> None:
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.view_combo = QComboBox()
        for v in VIEWS:
            self.view_combo.addItem(v.capitalize(), v)
        self.view_combo.currentIndexChanged.connect(self._on_view)
        bar.addWidget(QLabel("View"))
        bar.addWidget(self.view_combo)
        self.class_combo = QComboBox()
        for tok, value in CLASSES:
            self.class_combo.addItem(tumor.CLASS_NAMES[tok], value)
        bar.addWidget(QLabel("Class"))
        bar.addWidget(self.class_combo)
        self.tool_group = QButtonGroup(self)
        for i, name in enumerate(("Brush", "Erase", "Polygon")):
            b = QRadioButton(name)
            b.setChecked(i == 0)
            self.tool_group.addButton(b, i)
            bar.addWidget(b)
        self.tool_group.idClicked.connect(lambda _i: self._cancel_polygon())
        self.radius_spin = QDoubleSpinBox()
        self.radius_spin.setRange(0.5, 30.0)
        self.radius_spin.setValue(3.0)
        self.radius_spin.setSuffix(" mm")
        bar.addWidget(QLabel("Radius"))
        bar.addWidget(self.radius_spin)
        bar.addStretch(1)
        root.addLayout(bar)

        guides = QHBoxLayout()
        self.outline_check = QCheckBox("FastSurfer outlines")
        self.outline_check.setChecked(self.labels is not None)
        self.outline_check.setEnabled(self.labels is not None)
        self.box_check = QCheckBox("MRSI boxes")
        self.box_check.setChecked(bool(self.geometries))
        self.box_check.setEnabled(bool(self.geometries))
        for c in (self.outline_check, self.box_check):
            c.toggled.connect(lambda _on: self._redraw(full=True))
            guides.addWidget(c)
        guides.addWidget(QLabel(f"Drawing on: {reference_label}"))
        guides.addStretch(1)
        root.addLayout(guides)

        mid = QHBoxLayout()
        self.figure = Figure(figsize=(6, 6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.ax = self.figure.add_subplot(111)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        mid.addWidget(self.canvas, stretch=1)
        self.slice_slider = QSlider(Qt.Vertical)
        self.slice_slider.valueChanged.connect(self._on_slider)
        mid.addWidget(self.slice_slider)
        root.addLayout(mid, stretch=1)

        self.slice_label = QLabel("")
        self.volume_label = QLabel("")
        info = QHBoxLayout()
        info.addWidget(self.slice_label)
        info.addStretch(1)
        info.addWidget(self.volume_label)
        root.addLayout(info)

        wbox = QGroupBox("Water content per class (fraction of pure water; an assumption, "
                         "used by the single-voxel water scaling)")
        wlay = QHBoxLayout(wbox)
        self.water_spins: dict[str, QDoubleSpinBox] = {}
        for tok, _ in CLASSES:
            sp = QDoubleSpinBox()
            sp.setRange(0.5, 1.0)
            sp.setDecimals(2)
            sp.setSingleStep(0.01)
            sp.setValue(float(water.get(tok, tumor.DEFAULT_TUMOR_WATER[tok])))
            sp.valueChanged.connect(self._mark_dirty)
            self.water_spins[tok] = sp
            wlay.addWidget(QLabel(tumor.CLASS_NAMES[tok]))
            wlay.addWidget(sp)
        wlay.addStretch(1)
        root.addWidget(wbox)

        actions = QHBoxLayout()
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.setShortcut("Ctrl+Z")
        self.undo_btn.clicked.connect(self._undo)
        clear = QPushButton("Clear class")
        clear.setToolTip("Erase every voxel of the selected class (undoable).")
        clear.clicked.connect(self._clear_class)
        imp = QPushButton("Import NIfTI…")
        imp.setToolTip("Load a mask drawn in ITK-SNAP, 3D Slicer or a BraTS tool.")
        imp.clicked.connect(self._import)
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(self.save)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for w in (self.undo_btn, clear, imp):
            actions.addWidget(w)
        actions.addStretch(1)
        self.status = QLabel(self._note or "Left-drag paints; the wheel changes slice. "
                             "Polygon: click vertices, right-click to fill.")
        self.status.setWordWrap(True)
        actions.addWidget(self.status, stretch=4)
        actions.addWidget(self.save_btn)
        actions.addWidget(close)
        root.addLayout(actions)
        self.resize(900, 900)
        self._sync_slider()

    # --- state -------------------------------------------------------------
    def _center_on_content(self) -> None:
        painted = np.argwhere(self.editor.mask > 0)
        if painted.size:
            ijk = painted.mean(0)
        elif self.geometries:
            ijk = Volume(data=self.reference.data, affine=self.reference.affine).world_to_voxel(
                np.asarray(self.geometries[0].press_center, float))
        else:
            return
        for v in VIEWS:
            s = self.map.axes(v).slice_axis
            self._index[v] = int(np.clip(round(float(ijk[s])), 0, self.map.n_slices(v) - 1))

    def _mark_dirty(self, *_a) -> None:
        self.editor.dirty = True

    def _sync_slider(self) -> None:
        self.slice_slider.blockSignals(True)
        self.slice_slider.setRange(0, self.map.n_slices(self._view) - 1)
        self.slice_slider.setValue(self._index[self._view])
        self.slice_slider.blockSignals(False)

    def _on_view(self, _i: int) -> None:
        self._view = self.view_combo.currentData()
        self._cancel_polygon()
        self._sync_slider()
        self._redraw(full=True)

    def _on_slider(self, value: int) -> None:
        self._index[self._view] = int(value)
        self._cancel_polygon()
        self._redraw(full=True)

    def set_slice(self, value: int) -> None:
        self.slice_slider.setValue(int(np.clip(value, 0, self.map.n_slices(self._view) - 1)))

    def _on_scroll(self, event) -> None:
        self.set_slice(self._index[self._view] + (1 if event.button == "up" else -1))

    # --- drawing -----------------------------------------------------------
    def _tool(self) -> str:
        return ("brush", "erase", "polygon")[self.tool_group.checkedId()]

    def _value(self) -> int:
        return int(self.class_combo.currentData())

    def paint_at(self, row: float, col: float, erase: bool = False) -> int:
        rows, cols = disc_pixels((row, col), self.radius_spin.value(),
                                 self.map.pixel_mm(self._view),
                                 self.map.display_shape(self._view))
        idx = self.map.voxels(self._view, self._index[self._view], rows, cols)
        return self.editor.erase(idx) if erase else self.editor.paint(idx, self._value())

    def fill_polygon(self, vertices_xy) -> int:
        rows, cols = polygon_pixels(vertices_xy, self.map.display_shape(self._view))
        idx = self.map.voxels(self._view, self._index[self._view], rows, cols)
        return self.editor.paint(idx, self._value())

    def _on_press(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None:
            return
        tool = self._tool()
        if tool == "polygon":
            if event.button == 3:
                if len(self._polygon) >= 3:
                    self.fill_polygon(self._polygon)
                self._cancel_polygon()
                self._redraw()
            elif event.button == 1:
                self._polygon.append((event.xdata, event.ydata))
                self._redraw()
            return
        if event.button != 1:
            return
        self._painting = True
        self.editor.begin_stroke()
        self.paint_at(event.ydata, event.xdata, erase=tool == "erase")
        self._redraw()

    def _on_motion(self, event) -> None:
        if not self._painting or event.inaxes is not self.ax or event.xdata is None:
            return
        if self.paint_at(event.ydata, event.xdata, erase=self._tool() == "erase"):
            self._redraw()

    def _on_release(self, _event) -> None:
        if self._painting:
            self._painting = False
            self.editor.end_stroke()
            self._update_info()

    def _cancel_polygon(self) -> None:
        self._polygon = []

    def _undo(self) -> None:
        if self.editor.undo():
            self._redraw()

    def _clear_class(self) -> None:
        n = self.editor.clear(self._value())
        self.status.setText(f"Cleared {n} voxels of {self.class_combo.currentText().lower()} "
                            "(Undo restores them).")
        self._redraw()

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import tumor mask", "",
                                              "NIfTI (*.nii *.nii.gz)")
        if not path:
            return
        try:
            values = tumor.mask_values_in(path)
        except Exception as exc:
            QMessageBox.warning(self, "Import", f"Could not read {Path(path).name}: {exc}")
            return
        if not values:
            QMessageBox.information(self, "Import", "The mask is empty.")
            return
        dlg = ImportMappingDialog(values, self)
        if dlg.exec() != QDialog.Accepted:
            return
        self.import_file(path, dlg.mapping())

    def import_file(self, path, mapping: dict[int, str]) -> int:
        vol = tumor.import_mask(path, self.reference, mapping)
        data = np.asarray(vol.data)
        idx = np.nonzero(data != self.editor.mask)
        n = self.editor.paint(idx, data[idx])
        self.status.setText(f"Imported {Path(path).name}: {int((data > 0).sum())} voxels "
                            "(replaces the drawing; Undo restores it).")
        self._center_on_content()
        self._sync_slider()
        self._redraw(full=True)
        return n

    # --- rendering ---------------------------------------------------------
    def _guides(self):
        key = (self._view, self._index[self._view], self.outline_check.isChecked(),
               self.box_check.isChecked())
        if key in self._lab_cache:
            return self._lab_cache[key]
        edges = boxes = None
        if (self.outline_check.isChecked() and self.labels is not None) or \
                (self.box_check.isChecked() and self.geometries):
            pts = self.map.world_points(self._view, self._index[self._view])
            if self.outline_check.isChecked() and self.labels is not None:
                lv = np.rint(self.labels.world_to_voxel(pts)).astype(int)
                shape = np.array(np.asarray(self.labels.data).shape)
                inside = np.all((lv >= 0) & (lv < shape), axis=-1)
                ids = np.zeros(pts.shape[:2], np.int32)
                ids[inside] = np.asarray(self.labels.data)[lv[inside, 0], lv[inside, 1],
                                                          lv[inside, 2]]
                edges = _edges(ids)
            if self.box_check.isChecked() and self.geometries:
                boxes = [_box_inside(pts, g).astype(float) for g in self.geometries]
        self._lab_cache = {key: (edges, boxes)}
        return edges, boxes

    def _redraw(self, full: bool = False) -> None:
        v, k = self._view, self._index[self._view]
        img = self.map.get_slice(self.reference.data, v, k).astype(float)
        grey = np.clip((img - self._win.vmin) / max(self._win.vmax - self._win.vmin, 1e-9), 0, 1)
        dh, dv = self.map.pixel_mm(v)
        self.ax.clear()
        self.ax.imshow(grey, cmap="gray", origin="lower", aspect=dv / dh,
                       interpolation="nearest", vmin=0, vmax=1)
        edges, boxes = self._guides()
        if edges is not None:
            rgba = np.zeros(edges.shape + (4,))
            rgba[edges] = (0.3, 0.8, 1.0, 0.55)
            self.ax.imshow(rgba, origin="lower", aspect=dv / dh, interpolation="nearest")
        if boxes:
            for b in boxes:
                if b.any() and not b.all():
                    self.ax.contour(b, levels=[0.5], colors="yellow", linewidths=1.2)
        self.ax.imshow(_mask_rgba(self.map.get_slice(self.editor.mask, v, k)),
                       origin="lower", aspect=dv / dh, interpolation="nearest")
        if self._polygon:
            p = np.asarray(self._polygon)
            self.ax.plot(p[:, 0], p[:, 1], "-o", color="white", ms=3, lw=1)
        self.ax.set_axis_off()
        self._orientation(v)
        self.canvas.draw_idle()
        self._update_info()

    def _orientation(self, view: str) -> None:
        left, right, top, bottom = {"axial": ("R", "L", "A", "P"),
                                    "coronal": ("R", "L", "S", "I"),
                                    "sagittal": ("A", "P", "S", "I")}[view]
        kw = dict(transform=self.ax.transAxes, color="white", fontsize=10,
                  ha="center", va="center", fontweight="bold")
        self.ax.text(0.03, 0.5, left, **kw)
        self.ax.text(0.97, 0.5, right, **kw)
        self.ax.text(0.5, 0.97, top, **kw)
        self.ax.text(0.5, 0.03, bottom, **kw)

    def _update_info(self) -> None:
        self.slice_label.setText(f"{self._view} slice {self._index[self._view] + 1} / "
                                 f"{self.map.n_slices(self._view)}")
        vols = tumor.mask_volumes_ml(Volume(data=self.editor.mask, affine=self.reference.affine))
        self.volume_label.setText("   ".join(f"{tumor.CLASS_NAMES[t]} {vols[t]:.2f} mL"
                                            for t, _ in CLASSES))
        self.undo_btn.setEnabled(self.editor.can_undo)

    # --- save / close ------------------------------------------------------
    def water(self) -> dict[str, float]:
        return {tok: float(sp.value()) for tok, sp in self.water_spins.items()}

    def save(self) -> bool:
        try:
            path = tumor.write_roi(self.out_root, self.scan_id,
                                   Volume(data=self.editor.mask, affine=self.reference.affine),
                                   reference=self.reference_choice, water=self.water())
        except Exception as exc:
            QMessageBox.warning(self, "Save tumor ROI", f"Could not save: {exc}")
            return False
        self.editor.dirty = False
        if self.editor.mask.any():
            self.status.setText(f"Saved {path}. Re-run the fit (Recon tab) to re-project "
                                "the tissue fractions.")
        else:
            self.status.setText("Empty ROI: the saved ROI was removed. Re-run the fit to "
                                "restore the FastSurfer-only fractions.")
        if self.on_saved is not None:
            self.on_saved()
        return True

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self.editor.dirty:
            ans = QMessageBox.question(
                self, "Tumor ROI", "Save the changes to the tumor ROI?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
            if ans == QMessageBox.Cancel or (ans == QMessageBox.Save and not self.save()):
                event.ignore()
                return
        event.accept()
