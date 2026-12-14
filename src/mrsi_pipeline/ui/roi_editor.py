"""The manual ROI drawing window (Anatomy tab, "Draw ROI…").

Draws on the study's reference series (``imaging.reference``; the T1 by default)
in its native slices, so what is painted is never interpolated. Up to three ROIs,
each named by the user (``lesion``, ``edema``…); brush, eraser, polygon fill, undo;
slice-by-slice stepping with a readout of where the slice sits in the MRSI box;
FastSurfer label outlines and the MRSI boxes as guides; NIfTI import for masks
drawn elsewhere. Saving writes ``<out>/<scan>_seg/manual_roi.nii.gz`` +
``manual_roi.json`` (:mod:`mrsi_pipeline.segmentation.manual_roi`); the fractions,
and each ROI's own regional fit, follow at the next fit.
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
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
)

from ..imaging.dicom import Volume
from ..segmentation import manual_roi as mr
from ..segmentation.roi_draw import (VIEWS, MaskEditor, SliceMapper, disc_pixels,
                                     polygon_pixels)

SLOTS = sorted(mr.SLOT_LABELS)


def _mask_rgba(mask2d: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    rgba = np.zeros(mask2d.shape + (4,))
    for s in SLOTS:
        sel = mask2d == s
        if sel.any():
            rgba[sel, :3] = mr.SLOT_COLORS[s]
            rgba[sel, 3] = alpha
    return rgba


def _edges(ids: np.ndarray) -> np.ndarray:
    """Pixels on a boundary between two different labels (either side nonzero)."""
    e = np.zeros(ids.shape, bool)
    e[1:, :] |= ids[1:, :] != ids[:-1, :]
    e[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    return e & (ids > 0)


def _box_inside(points: np.ndarray, geom) -> np.ndarray:
    """Which world points lie inside ``geom``'s PRESS box."""
    d = points - np.asarray(geom.press_center, float)
    half = np.asarray(geom.press_size, float) / 2.0
    out = np.ones(points.shape[:-1], bool)
    for axis, h in zip((geom.row_dir, geom.col_dir, geom.normal), half):
        out &= np.abs(d @ np.asarray(axis, float)) <= h
    return out


def box_slice_range(mapper: SliceMapper, view: str, geom) -> tuple[int, int] | None:
    """First and last slice (inclusive) of ``view`` that cut ``geom``'s PRESS box."""
    hr, hc, hn = np.asarray(geom.press_size, float) / 2.0
    c0 = np.asarray(geom.press_center, float)
    corners = np.array([c0 + a * hr * np.asarray(geom.row_dir) + b * hc * np.asarray(geom.col_dir)
                        + c * hn * np.asarray(geom.normal)
                        for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    vox = Volume(data=np.zeros(1), affine=mapper.affine).world_to_voxel(corners)
    s = mapper.axes(view).slice_axis
    lo = int(np.ceil(vox[:, s].min() - 1e-6))
    hi = int(np.floor(vox[:, s].max() + 1e-6))
    lo, hi = max(lo, 0), min(hi, mapper.shape[s] - 1)
    return (lo, hi) if hi >= lo else None


class ImportMappingDialog(QDialog):
    """Map each value in an imported mask to an ROI slot (or drop it)."""

    def __init__(self, values: list[int], names: dict[int, str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Import mask: label values")
        form = QFormLayout(self)
        form.addRow(QLabel("Assign each value in the file to an ROI. Values 1-3 go to "
                           "ROI 1-3 by default (BraTS 4 = enhancing goes to ROI 3)."))
        self.combos: dict[int, QComboBox] = {}
        for v in values:
            c = QComboBox()
            c.addItem("(ignore)", None)
            for s in SLOTS:
                c.addItem(f"ROI {s}: {names[s]}", s)
            default = mr.BRATS_SLOTS.get(v)
            if default is not None:
                c.setCurrentIndex(c.findData(default))
            self.combos[v] = c
            form.addRow(f"Value {v}", c)
        self.brats_names = QCheckBox("Name the ROIs necrotic / edema / enhancing (BraTS)")
        form.addRow(self.brats_names)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def mapping(self) -> dict[int, int]:
        return {v: c.currentData() for v, c in self.combos.items() if c.currentData()}


class RoiEditor(QDialog):
    """Draw / edit the study's manual ROIs on the reference series."""

    def __init__(self, reference: Volume, *, out_root: Path, scan_id: str,
                 reference_choice=None, reference_label: str = "T1",
                 clip=None, labels: Volume | None = None, geometries=(),
                 existing: mr.ManualROI | None = None, on_saved=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Manual ROI — {scan_id}")
        self.reference = reference
        self.out_root, self.scan_id = Path(out_root), scan_id
        self.reference_choice = reference_choice
        self.labels = labels
        # geometries: [(label, MRSIGeometry)] (a bare geometry is labeled by position)
        self.geometries = [g if isinstance(g, tuple) else (f"MRSI {i + 1}", g)
                           for i, g in enumerate(geometries)]
        self.on_saved = on_saved
        self.map = SliceMapper(reference.affine, np.asarray(reference.data).shape)
        start = np.zeros(self.map.shape, np.uint8)
        self._note = ""
        names, water = dict(mr.DEFAULT_NAMES), {s: 0.0 for s in SLOTS}
        if existing is not None:
            if not mr.same_grid(existing.mask, reference):
                self._note = ("The saved ROI was drawn on another series; it has been "
                              "resampled (nearest neighbor) onto this one.")
            start = np.asarray(mr.resample_mask(existing.mask, reference).data)
            names, water = existing.names, existing.water
        self.editor = MaskEditor(start)
        from ..imaging.figures import resolve_window

        self._win = resolve_window(np.asarray(reference.data, float), clip=clip)
        self._view = "axial"
        self._index = {v: self.map.n_slices(v) // 2 for v in VIEWS}
        self._polygon: list[tuple[float, float]] = []
        self._painting = False
        self._guide_cache: dict = {}
        self._build_ui(reference_label, names, water)
        self._center_on_content()
        self._sync_slider()
        self._redraw()

    # --- layout ------------------------------------------------------------
    def _build_ui(self, reference_label: str, names: dict[int, str],
                  water: dict[int, float]) -> None:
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
            c.toggled.connect(lambda _on: self._redraw())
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
        self.canvas.mpl_connect("key_press_event", self._on_key)
        mid.addWidget(self.canvas, stretch=1)
        self.slice_slider = QSlider(Qt.Vertical)
        self.slice_slider.valueChanged.connect(self._on_slider)
        mid.addWidget(self.slice_slider)
        root.addLayout(mid, stretch=1)

        # Slice stepping: one slice at a time, with where it sits in the MRSI box.
        nav = QHBoxLayout()
        self.prev_btn = QPushButton("◀")
        self.prev_btn.setToolTip("Previous slice (or ← / ↓ with the image focused)")
        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn = QPushButton("▶")
        self.next_btn.setToolTip("Next slice (or → / ↑ with the image focused)")
        self.next_btn.clicked.connect(lambda: self.step(1))
        self.slice_label = QLabel("")
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.next_btn)
        nav.addWidget(self.slice_label)
        self.box_combo = QComboBox()
        for label, _g in self.geometries:
            self.box_combo.addItem(label)
        self.box_combo.currentIndexChanged.connect(lambda _i: self._redraw())
        self.box_btn = QPushButton("Go to box")
        self.box_btn.setToolTip("Jump to the first slice through the chosen MRSI box")
        self.box_btn.clicked.connect(self.go_to_box)
        for w in (self.box_combo, self.box_btn):
            w.setVisible(bool(self.geometries))
        self.box_label = QLabel("")
        nav.addStretch(1)
        nav.addWidget(self.box_label)
        nav.addWidget(self.box_combo)
        nav.addWidget(self.box_btn)
        root.addLayout(nav)

        # The ROIs: which one paints, its name, its water content, its volume.
        rbox = QGroupBox("ROIs  (each becomes its own region, roi_<name>, with its own fit)")
        grid = QGridLayout(rbox)
        for col, head in enumerate(("Paint", "Name", "Water content", "Volume")):
            h = QLabel(head)
            h.setStyleSheet("color: gray;")
            grid.addWidget(h, 0, col)
        self.slot_group = QButtonGroup(self)
        self.name_edits: dict[int, QLineEdit] = {}
        self.water_spins: dict[int, QDoubleSpinBox] = {}
        self.vol_labels: dict[int, QLabel] = {}
        for row, s in enumerate(SLOTS, start=1):
            r, g, b = (int(255 * c) for c in mr.SLOT_COLORS[s])
            pick = QRadioButton(f"ROI {s}")
            pick.setStyleSheet(f"QRadioButton {{ color: rgb({r},{g},{b}); font-weight: bold; }}")
            pick.setChecked(s == SLOTS[0])
            self.slot_group.addButton(pick, s)
            name = QLineEdit(names.get(s, mr.DEFAULT_NAMES[s]))
            name.setMaxLength(24)
            name.setToolTip("Region name: letters, digits and _ (saved lowercase).")
            name.textEdited.connect(self._mark_dirty)
            sp = QDoubleSpinBox()
            sp.setRange(0.0, 1.0)
            sp.setDecimals(2)
            sp.setSingleStep(0.01)
            sp.setSpecialValueText("unset")
            sp.setValue(float(water.get(s, 0.0)))
            sp.setToolTip("Visible-water fraction for the single-voxel water scaling. "
                          "Unset (0): the FastSurfer tissue underneath is used.")
            sp.valueChanged.connect(self._mark_dirty)
            vol = QLabel("")
            grid.addWidget(pick, row, 0)
            grid.addWidget(name, row, 1)
            grid.addWidget(sp, row, 2)
            grid.addWidget(vol, row, 3)
            self.name_edits[s], self.water_spins[s], self.vol_labels[s] = name, sp, vol
        grid.setColumnStretch(1, 1)
        root.addWidget(rbox)

        actions = QHBoxLayout()
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.setShortcut("Ctrl+Z")
        self.undo_btn.clicked.connect(self._undo)
        clear = QPushButton("Clear ROI")
        clear.setToolTip("Erase every voxel of the selected ROI (undoable).")
        clear.clicked.connect(self._clear_slot)
        imp = QPushButton("Import NIfTI…")
        imp.setToolTip("Load a mask drawn in ITK-SNAP, 3D Slicer or a BraTS tool.")
        imp.clicked.connect(self._import)
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(self.save)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for w in (self.undo_btn, clear, imp):
            actions.addWidget(w)
        self.status = QLabel(self._note or "Left-drag paints; the wheel or ◀ ▶ change "
                             "slice. Polygon: click corners, right-click to fill.")
        self.status.setWordWrap(True)
        actions.addWidget(self.status, stretch=4)
        actions.addWidget(self.save_btn)
        actions.addWidget(close)
        root.addLayout(actions)
        self.resize(900, 980)

    # --- slices ------------------------------------------------------------
    def _geom(self):
        if not self.geometries:
            return None
        return self.geometries[max(self.box_combo.currentIndex(), 0)][1]

    def box_range(self) -> tuple[int, int] | None:
        g = self._geom()
        return None if g is None else box_slice_range(self.map, self._view, g)

    def _center_on_content(self) -> None:
        painted = np.argwhere(self.editor.mask > 0)
        if painted.size:
            ijk = painted.mean(0)
        elif self._geom() is not None:
            ijk = Volume(data=np.zeros(1), affine=self.reference.affine).world_to_voxel(
                np.asarray(self._geom().press_center, float))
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
        self._redraw()

    def _on_slider(self, value: int) -> None:
        self._index[self._view] = int(value)
        self._cancel_polygon()
        self._redraw()

    def set_slice(self, value: int) -> None:
        self.slice_slider.setValue(int(np.clip(value, 0, self.map.n_slices(self._view) - 1)))

    def step(self, delta: int) -> None:
        self.set_slice(self._index[self._view] + int(delta))

    def go_to_box(self) -> None:
        rng = self.box_range()
        if rng is not None:
            self.set_slice(rng[0])

    def _on_scroll(self, event) -> None:
        self.step(1 if event.button == "up" else -1)

    def _on_key(self, event) -> None:
        if event.key in ("right", "up"):
            self.step(1)
        elif event.key in ("left", "down"):
            self.step(-1)

    # --- drawing -----------------------------------------------------------
    def _tool(self) -> str:
        return ("brush", "erase", "polygon")[self.tool_group.checkedId()]

    def _slot(self) -> int:
        return int(self.slot_group.checkedId())

    def select_slot(self, slot: int) -> None:
        self.slot_group.button(slot).setChecked(True)

    def paint_at(self, row: float, col: float, erase: bool = False) -> int:
        rows, cols = disc_pixels((row, col), self.radius_spin.value(),
                                 self.map.pixel_mm(self._view),
                                 self.map.display_shape(self._view))
        idx = self.map.voxels(self._view, self._index[self._view], rows, cols)
        return self.editor.erase(idx) if erase else self.editor.paint(idx, self._slot())

    def fill_polygon(self, vertices_xy) -> int:
        rows, cols = polygon_pixels(vertices_xy, self.map.display_shape(self._view))
        idx = self.map.voxels(self._view, self._index[self._view], rows, cols)
        return self.editor.paint(idx, self._slot())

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

    def _clear_slot(self) -> None:
        s = self._slot()
        n = self.editor.clear(s)
        self.status.setText(f"Cleared {n} voxels of ROI {s} (Undo restores them).")
        self._redraw()

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import ROI mask", "",
                                              "NIfTI (*.nii *.nii.gz)")
        if not path:
            return
        try:
            values = mr.mask_values_in(path)
        except Exception as exc:
            QMessageBox.warning(self, "Import", f"Could not read {Path(path).name}: {exc}")
            return
        if not values:
            QMessageBox.information(self, "Import", "The mask is empty.")
            return
        dlg = ImportMappingDialog(values, self.names(), self)
        if dlg.exec() != QDialog.Accepted:
            return
        if dlg.brats_names.isChecked():
            for s, n in mr.BRATS_NAMES.items():
                self.name_edits[s].setText(n)
        self.import_file(path, dlg.mapping())

    def import_file(self, path, mapping: dict[int, int]) -> int:
        vol = mr.import_mask(path, self.reference, mapping)
        data = np.asarray(vol.data)
        idx = np.nonzero(data != self.editor.mask)
        n = self.editor.paint(idx, data[idx])
        self.status.setText(f"Imported {Path(path).name}: {int((data > 0).sum())} voxels "
                            "(replaces the drawing; Undo restores it).")
        self._center_on_content()
        self._sync_slider()
        self._redraw()
        return n

    # --- rendering ---------------------------------------------------------
    def _guides(self):
        key = (self._view, self._index[self._view], self.outline_check.isChecked(),
               self.box_check.isChecked())
        if key in self._guide_cache:
            return self._guide_cache[key]
        edges, boxes = None, []
        want_lab = self.outline_check.isChecked() and self.labels is not None
        want_box = self.box_check.isChecked() and bool(self.geometries)
        if want_lab or want_box:
            pts = self.map.world_points(self._view, self._index[self._view])
            if want_lab:
                lv = np.rint(self.labels.world_to_voxel(pts)).astype(int)
                shape = np.array(np.asarray(self.labels.data).shape)
                inside = np.all((lv >= 0) & (lv < shape), axis=-1)
                ids = np.zeros(pts.shape[:2], np.int32)
                ids[inside] = np.asarray(self.labels.data)[lv[inside, 0], lv[inside, 1],
                                                          lv[inside, 2]]
                edges = _edges(ids)
            if want_box:
                boxes = [_box_inside(pts, g).astype(float) for _l, g in self.geometries]
        self._guide_cache = {key: (edges, boxes)}
        return edges, boxes

    def _redraw(self) -> None:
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
        chosen = max(self.box_combo.currentIndex(), 0)
        for i, b in enumerate(boxes):
            if b.any() and not b.all():
                self.ax.contour(b, levels=[0.5], colors="yellow",
                                linewidths=1.6 if i == chosen else 0.7,
                                alpha=1.0 if i == chosen else 0.5)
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

    def box_readout(self) -> str:
        rng = self.box_range()
        if rng is None:
            return ""
        k = self._index[self._view]
        n = rng[1] - rng[0] + 1
        if rng[0] <= k <= rng[1]:
            return f"MRSI box slice {k - rng[0] + 1} / {n}"
        return f"outside the MRSI box ({n} slices)"

    def _update_info(self) -> None:
        self.slice_label.setText(f"{self._view} slice {self._index[self._view] + 1} / "
                                 f"{self.map.n_slices(self._view)}")
        self.box_label.setText(self.box_readout())
        vols = mr.mask_volumes_ml(Volume(data=self.editor.mask, affine=self.reference.affine))
        for s in SLOTS:
            self.vol_labels[s].setText(f"{vols[s]:.2f} mL")
        self.undo_btn.setEnabled(self.editor.can_undo)

    # --- save / close ------------------------------------------------------
    def names(self) -> dict[int, str]:
        return {s: mr.clean_name(e.text()) or mr.DEFAULT_NAMES[s]
                for s, e in self.name_edits.items()}

    def water(self) -> dict[int, float]:
        return {s: float(sp.value()) for s, sp in self.water_spins.items()}

    def save(self) -> bool:
        names = self.names()
        for s, e in self.name_edits.items():
            e.setText(names[s])
        try:
            path = mr.write_roi(self.out_root, self.scan_id,
                                Volume(data=self.editor.mask, affine=self.reference.affine),
                                names=names, water=self.water(),
                                reference=self.reference_choice)
        except Exception as exc:
            QMessageBox.warning(self, "Save ROI", f"Could not save: {exc}")
            return False
        self.editor.dirty = False
        if self.editor.mask.any():
            self.status.setText(f"Saved {path}. Re-run the fit (Recon tab) to project and "
                                "fit the ROIs.")
        else:
            self.status.setText("Empty: the saved ROI was removed. Re-run the fit to "
                                "restore the FastSurfer-only regions.")
        if self.on_saved is not None:
            self.on_saved()
        return True

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self.editor.dirty:
            ans = QMessageBox.question(
                self, "Manual ROI", "Save the changes to the ROIs?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
            if ans == QMessageBox.Cancel or (ans == QMessageBox.Save and not self.save()):
                event.ignore()
                return
        event.accept()
