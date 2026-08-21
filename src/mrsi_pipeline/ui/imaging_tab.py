"""GUI tab: AC/DC Figure-2 panels (A/B/D) from a T1, a phase map, and a P-file.

Inputs are discovered from a data directory + exam number (e.g. 32599). Window/
level is adjusted live (updates the displayed images without re-rendering). Heavy
imaging dependencies are imported lazily so the tab degrades gracefully when the
optional ``imaging`` extra is not installed.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


def default_gui_output_dir(data_dir: str | None) -> str:
    """Default folder for GUI exports: a ``GUI_out`` sibling of the input parent.

    For a study picked at ``~/Desktop/mrsi_data/<study>`` this yields
    ``~/Desktop/GUI_out`` — keeping the ``mrsi_data`` input tree clean, next to the
    CLI ``out`` / ``server_out`` folders. Falls back sensibly for shallow paths.
    """
    if data_dir and data_dir.strip():
        p = Path(data_dir).expanduser()
        base = p.parent.parent if p.parent.parent != p.parent else p.parent
    else:
        base = Path.home()
    return str(base / "GUI_out")


def _imaging_available() -> bool:
    try:
        import matplotlib.backends.backend_qtagg  # noqa: F401
        import pydicom  # noqa: F401
        import spec2nii  # noqa: F401
        return True
    except Exception:
        return False


class ImagingTab(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._result = None
        self._geom = None
        #: The MRSI series chosen on the Recon tab. Panels A/B/D/E are drawn
        #: from the P-file's prescription, so a study with several series draws
        #: the wrong box unless this follows the choice. ⚠️ Panel C is COPIED
        #: from the recon and is right regardless, which is what made the
        #: mismatch look like "only panel C works".
        self.series_getter = None
        self._exam = None
        self._show_subvoxels = True
        self._gray_images: list = []
        self._canvases: list = []
        #: Base folder chosen for the last export (the GUI_out the user picked);
        #: the Segmentation tab defaults its CSV there, beside <exam>_figures/.
        self.last_export_dir: str | None = None
        #: Supplied by AppWindow: where the recon put panel C, the spectral
        #: array. It is produced there because it needs the FIDs, not images.
        self.panel_c_getter = None
        #: Supplied by AppWindow: the labelled volume this study has, from the
        #: Anatomy tab. Panel E is the check that the anatomy being counted is
        #: where the spectra are sampled, so it is drawn from the volume
        #: actually used — hence a getter, which follows a re-segmentation.
        self.labels_getter = None
        self._labels_key = None
        self._labels = None
        self._auto_wl = (300.0, 600.0)
        self._vol_key = None
        self._vols = None  # cached (geom, t1, phase, magnitude)
        if not _imaging_available():
            lay = QVBoxLayout(self)
            lay.addWidget(QLabel(
                "The imaging extra is not installed.\n\n"
                "Install it to render Figure-2 panels:\n"
                "    uv sync --extra imaging"
            ))
            self.dir_edit = None
            return
        self._build_ui()

    # --- construction -----------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(self._inputs_box(), stretch=1)
        top.addWidget(self._options_box(), stretch=1)
        root.addLayout(top)

        root.addWidget(self._window_level_box())

        actions = QHBoxLayout()
        self.render_btn = QPushButton("Render panels")
        self.render_btn.clicked.connect(self.render)
        self.export_btn = QPushButton("Export…")
        self.export_btn.clicked.connect(self._export)
        self.export_btn.setEnabled(False)
        self.status = QLabel("")
        actions.addWidget(self.render_btn)
        actions.addWidget(self.export_btn)
        actions.addWidget(self.status, stretch=1)
        root.addLayout(actions)

        self.fig_tabs = QTabWidget()
        root.addWidget(self.fig_tabs, stretch=1)

    def _inputs_box(self) -> QGroupBox:
        box = QGroupBox("Inputs (data directory + exam number)")
        form = QFormLayout(box)
        self.dir_edit = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_dir)
        row = QHBoxLayout()
        row.addWidget(self.dir_edit)
        row.addWidget(browse)
        row_w = QWidget()
        row_w.setLayout(row)
        form.addRow("Data directory", row_w)
        self.exam_edit = QLineEdit()
        self.exam_edit.setPlaceholderText("e.g. 32599")
        form.addRow("Exam number", self.exam_edit)
        discover = QPushButton("Discover inputs")
        discover.clicked.connect(self.discover)
        form.addRow(discover)
        self.t1_label = QLabel("T1: —")
        self.pfile_label = QLabel("P-file: —")
        form.addRow(self.t1_label)
        form.addRow(self.pfile_label)
        self.phase_combo = QComboBox()
        form.addRow("Phase series", self.phase_combo)
        return box

    def _options_box(self) -> QGroupBox:
        box = QGroupBox("Render options")
        of = QFormLayout(box)
        self.mask_spin = self._spin(0.08, 0.0, 1.0, 0.01)
        self.phase_range_spin = self._spin(219, 1, 1000, 1)
        self.fov_obl_spin = self._spin(100, 20, 300, 5)
        self.fov_ort_spin = self._spin(200, 50, 400, 5)
        self.ab_plane_combo = QComboBox()
        self.ab_plane_combo.addItem("MRSI plane", "oblique")  # default
        self.ab_plane_combo.addItem("Axial (native)", "axial")
        self.subvox_check = QCheckBox("Show voxel grid outlines in D")
        self.subvox_check.setChecked(True)
        self.macro_check = QCheckBox("Show color-coded 3×3 boxes in D")
        self.macro_check.setChecked(True)
        of.addRow("Brain-mask fraction", self.mask_spin)
        of.addRow("Phase range ±Hz", self.phase_range_spin)
        of.addRow("Oblique FOV (mm)", self.fov_obl_spin)
        of.addRow("Orthogonal FOV (mm)", self.fov_ort_spin)
        of.addRow("A/B second view", self.ab_plane_combo)
        of.addRow(self.subvox_check)
        of.addRow(self.macro_check)
        # Display toggles re-render fast from cached volumes.
        self.subvox_check.toggled.connect(self._on_display_toggle)
        self.macro_check.toggled.connect(self._on_display_toggle)
        self.ab_plane_combo.currentIndexChanged.connect(self._on_display_toggle)
        return box

    def _window_level_box(self) -> QGroupBox:
        box = QGroupBox("Display window / level (live)")
        h = QHBoxLayout(box)
        self.level_slider = QSlider(Qt.Horizontal)
        self.window_slider = QSlider(Qt.Horizontal)
        for s in (self.level_slider, self.window_slider):
            s.setRange(0, 2000)
            s.valueChanged.connect(self._apply_window)
        self.level_val = QLabel("—")
        self.window_val = QLabel("—")
        auto = QPushButton("Auto")
        auto.clicked.connect(self._reset_window)
        h.addWidget(QLabel("Level"))
        h.addWidget(self.level_slider, stretch=2)
        h.addWidget(self.level_val)
        h.addSpacing(12)
        h.addWidget(QLabel("Window"))
        h.addWidget(self.window_slider, stretch=2)
        h.addWidget(self.window_val)
        h.addWidget(auto)
        return box

    @staticmethod
    def _spin(value, lo, hi, step) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(2 if step < 1 else 0)
        s.setValue(value)
        return s

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose exam data directory")
        if d:
            self.dir_edit.setText(d)

    def set_default_dir(self, path: str) -> None:
        """Prefill the data directory (e.g. from the Segmentation tab) if empty."""
        if getattr(self, "dir_edit", None) is not None and not self.dir_edit.text().strip():
            self.set_data_dir(path)

    def set_data_dir(self, path: str) -> None:
        """Set the data directory and auto-fill the exam number from its contents."""
        if getattr(self, "dir_edit", None) is None:
            return
        if self.dir_edit.text() != path:
            self.dir_edit.setText(path)
        from pathlib import Path

        if Path(path).expanduser().is_dir():
            from ..imaging.discover import detect_exam

            exam = detect_exam(path)
            if exam:
                self.exam_edit.setText(exam)

    # --- discovery / render ----------------------------------------------

    def discover(self):
        from ..imaging.discover import discover_exam_inputs

        data_dir = self.dir_edit.text().strip()
        exam = self.exam_edit.text().strip()
        if not data_dir or not exam:
            self.status.setText("Set a data directory and exam number.")
            return None
        ex = discover_exam_inputs(data_dir, exam)
        series = self.series_getter() if self.series_getter else None
        if series is not None:
            from ..io.config import discover_pfile

            chosen = discover_pfile(data_dir, series=series)
            if chosen is not None:
                ex = ex.__class__(**{**ex.__dict__, "pfile": chosen})
        self._exam = ex
        self.t1_label.setText(f"T1: {ex.t1.name if ex.t1 else '— not found'}")
        self.pfile_label.setText(
            f"P-file: {ex.pfile.parent.name + '/' + ex.pfile.name if ex.pfile else '— not found'}"
        )
        self.phase_combo.clear()
        for c in ex.phase_candidates:
            self.phase_combo.addItem(c.label, c.path)
        miss = ex.missing()
        self.status.setText("Inputs found." if not miss else f"Missing: {', '.join(miss)}")
        return ex

    def current_options(self):
        from ..imaging.render import RenderOptions

        # Window/level is applied live after render, so the initial render uses auto.
        return RenderOptions(
            fov_oblique=self.fov_obl_spin.value(),
            fov_ortho=self.fov_ort_spin.value(),
            phase_range=self.phase_range_spin.value(),
            mask_frac=self.mask_spin.value(),
            show_subvoxels=self.subvox_check.isChecked(),
            show_macro=self.macro_check.isChecked(),
            ab_plane=self.ab_plane_combo.currentData() or "oblique",
        )

    def _load_labels(self):
        """The segmentation volume for panel E, cached by path.

        Returns ``None`` when the study has not been segmented — panel E is then
        simply absent, exactly as panel B is without a phase map. A failure to
        *read* a volume that is there is also swallowed: a bad label file must
        not cost the user panels A, B and D as well.
        """
        getter = getattr(self, "labels_getter", None)
        path = getter() if getter else None
        if path is None:
            self._labels_key, self._labels = None, None
            return None
        if str(path) == self._labels_key:
            return self._labels
        try:
            from ..segmentation.project import load_label_volume

            self._labels = load_label_volume(path)
            self._labels_key = str(path)
        except Exception:
            self._labels_key, self._labels = None, None
        return self._labels

    def _on_display_toggle(self):
        """Re-render (fast, from cached volumes) when a display-only toggle changes."""
        if self._result is not None:
            self.render()

    def render(self):
        ex = self._exam or self.discover()
        if ex is None or not (ex.pfile and ex.t1):
            self.status.setText("Discover valid inputs first.")
            return
        opts = self.current_options()
        phase_path = self.phase_combo.currentData() or ex.phase
        key = (str(ex.pfile), str(ex.t1), str(phase_path), opts.mask_frac > 0)
        new_load = key != self._vol_key

        self.render_btn.setEnabled(False)
        try:
            from ..imaging.render import generate_figures

            if new_load:
                self.status.setText("Rendering… (loading DICOM/P-file)")
                self.repaint()
                from ..imaging.dicom import load_b0map, load_dicom_series
                from ..imaging.pfile import read_mrsi_geometry

                geom = read_mrsi_geometry(ex.pfile)
                t1 = load_dicom_series(ex.t1)
                phase = magnitude = None
                if phase_path:
                    phase, magnitude = load_b0map(phase_path)
                    if opts.mask_frac <= 0:
                        magnitude = None
                self._vol_key, self._vols = key, (geom, t1, phase, magnitude)
                self._t1max = float(t1.data.max())
            geom, t1, phase, magnitude = self._vols
            result = generate_figures(geom, t1, phase, magnitude, opts,
                                      labels=self._load_labels())
        except Exception as exc:
            self._vol_key = None
            self.status.setText(f"Error: {exc}")
            if self.isVisible():
                QMessageBox.warning(self, "Render error", str(exc))
            return
        finally:
            self.render_btn.setEnabled(True)

        self._result, self._geom = result, geom
        self._show_subvoxels = opts.show_subvoxels
        self._collect_gray_images(result)
        self._display(result)
        if new_load:
            self._init_window_sliders(result)  # reset window/level for a new study
        else:
            self._apply_window()  # preserve the user's window/level across toggles
        self.export_btn.setEnabled(True)
        # Name what was drawn *and* what was not: a missing panel is normal (no
        # phase map, not segmented yet) and must not read as a silent failure.
        drawn = ["A", "D"] + (["B"] if result.figB is not None else []) \
            + (["E"] if result.figE is not None else [])
        text = "Rendered " + ", ".join(sorted(drawn))
        if result.figB is not None:
            text += " + phase stats"
        missing = [name for name, got in (("B (no phase map)", result.figB),
                                          ("E (not segmented)", result.figE))
                   if got is None]
        if missing:
            text += " — skipped " + ", ".join(missing)
        self.status.setText(text)

    def _collect_gray_images(self, result):
        self._gray_images = list(result.infoA.get("gray", []))
        if result.infoB is not None:
            self._gray_images += list(result.infoB.get("gray", []))
        self._gray_images += list(result.infoD.get("gray", []))

    def _init_window_sliders(self, result):
        win = result.infoA["window"]
        level = (win.vmin + win.vmax) / 2.0
        window = max(1.0, win.vmax - win.vmin)
        self._auto_wl = (level, window)
        hi = max(int(self._t1max), int(win.vmax) + 1, 1)
        for s in (self.level_slider, self.window_slider):
            s.blockSignals(True)
        self.level_slider.setRange(0, hi)
        self.window_slider.setRange(1, 2 * hi)
        self.level_slider.setValue(int(level))
        self.window_slider.setValue(int(window))
        for s in (self.level_slider, self.window_slider):
            s.blockSignals(False)
        self._update_wl_labels()

    def _apply_window(self):
        if not self._gray_images:
            return
        level = self.level_slider.value()
        window = max(1, self.window_slider.value())
        vmin, vmax = level - window / 2, level + window / 2
        for im in self._gray_images:
            im.set_clim(vmin, vmax)
        for c in self._canvases:
            c.draw_idle()
        self._update_wl_labels()

    def _reset_window(self):
        level, window = self._auto_wl
        self.level_slider.setValue(int(level))
        self.window_slider.setValue(int(window))  # triggers _apply_window

    def _update_wl_labels(self):
        self.level_val.setText(str(int(self.level_slider.value())))
        self.window_val.setText(str(int(self.window_slider.value())))

    # --- display ----------------------------------------------------------

    def _display(self, result):
        from matplotlib.backends.backend_qtagg import (
            FigureCanvasQTAgg,
            NavigationToolbar2QT,
        )

        prev = (self.fig_tabs.tabText(self.fig_tabs.currentIndex())
                if self.fig_tabs.count() else None)
        self.fig_tabs.clear()
        self._canvases = []
        panels = [("A", result.figA), ("D", result.figD)]
        if result.figB is not None:
            panels.insert(1, ("B", result.figB))
        if result.figE is not None:
            panels.append(("E", result.figE))
        for name, fig in panels:
            page = QWidget()
            lay = QVBoxLayout(page)
            canvas = FigureCanvasQTAgg(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            canvas.setMinimumSize(480, 360)
            lay.addWidget(NavigationToolbar2QT(canvas, page))
            lay.addWidget(canvas, stretch=1)
            self._canvases.append(canvas)
            self.fig_tabs.addTab(page, f"Panel {name}")
        # Panel C is the spectral array. It comes from the recon rather than
        # from here — it needs the FIDs, not the images — so it arrives as a
        # rendered PNG and slots in between B and D.
        panel_c = self._panel_c_page()
        if panel_c is not None:
            index = next((i for i in range(self.fig_tabs.count())
                          if self.fig_tabs.tabText(i) == "Panel D"),
                         self.fig_tabs.count())
            self.fig_tabs.insertTab(index, panel_c, "Panel C")
        if result.stats is not None:
            self.fig_tabs.addTab(self._stats_table(result.stats), "Phase stats")
        # Stay on the panel the user was viewing across a re-render.
        if prev:
            for i in range(self.fig_tabs.count()):
                if self.fig_tabs.tabText(i) == prev:
                    self.fig_tabs.setCurrentIndex(i)
                    break

    def _panel_c_page(self):
        """A scrollable view of the recon's panel C, or ``None`` if not drawn.

        Best-effort by design: the imaging panels must render whether or not a
        recon has been run for this study.
        """
        getter = getattr(self, "panel_c_getter", None)
        path = getter() if getter else None
        if not path or not Path(path).exists():
            return None

        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QScrollArea

        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            return None
        label = QLabel()
        label.setPixmap(pixmap)
        label.setScaledContents(False)
        area = QScrollArea()
        area.setWidget(label)
        area.setWidgetResizable(False)
        return area

    @staticmethod
    def _stats_table(df) -> QTableWidget:
        cols = list(df.columns)
        table = QTableWidget(len(df), len(cols))
        table.setHorizontalHeaderLabels(cols)
        for r, (_, row) in enumerate(df.iterrows()):
            for c, col in enumerate(cols):
                v = row[col]
                text = f"{v:.2f}" if isinstance(v, float) else str(v)
                table.setItem(r, c, QTableWidgetItem(text))
        table.resizeColumnsToContents()
        table.setSortingEnabled(True)
        table.sortByColumn(0, Qt.AscendingOrder)  # macro rows first
        return table

    def _export(self):
        if self._result is None:
            return
        start = default_gui_output_dir(self.dir_edit.text())
        Path(start).mkdir(parents=True, exist_ok=True)  # create the default GUI_out
        d = QFileDialog.getExistingDirectory(self, "Export figures to…", start)
        if not d:
            return
        from ..imaging.render import save_all

        exam = self._exam.exam if self._exam else self.exam_edit.text().strip()
        # Panel C comes from the Recon tab, so the export carries whatever that
        # tab last produced -- exactly the panel already shown as a sub-tab here.
        getter = getattr(self, "panel_c_getter", None)
        panel_c = getter() if getter else None
        if panel_c and not Path(panel_c).exists():
            panel_c = None
        written = save_all(self._result, d, self._geom, export_editable=True,
                           show_subvoxels=self._show_subvoxels, exam=exam,
                           panel_c=panel_c)
        # Remember the *base* folder chosen (the GUI_out), so the segmentation CSV
        # lands there as a sibling of <exam>_figures/, not inside it.
        self.last_export_dir = d
        target = written[0].parent if written else d
        self.status.setText(f"Exported {len(written)} items to {target}")
