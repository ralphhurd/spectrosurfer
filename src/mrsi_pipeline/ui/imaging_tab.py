"""GUI tab: AC/DC Figure-2 panels (A/B/D) from a T1, a phase map, and a P-file.

Inputs are discovered from a data directory + exam number (e.g. 32599). Heavy
imaging dependencies are imported lazily so the tab degrades gracefully when the
optional ``imaging`` extra is not installed.
"""

from __future__ import annotations

from pathlib import Path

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
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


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
        self._exam = None
        self._show_subvoxels = True
        if not _imaging_available():
            lay = QVBoxLayout(self)
            lay.addWidget(QLabel(
                "The imaging extra is not installed.\n\n"
                "Install it to render Figure-2 panels:\n"
                "    uv sync --extra imaging"
            ))
            return
        self._build_ui()

    # --- construction -----------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        # Inputs: data dir + exam number -> discovery
        in_box = QGroupBox("Inputs (data directory + exam number)")
        form = QFormLayout(in_box)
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
        root.addWidget(in_box)

        # Options
        opt_box = QGroupBox("Options")
        of = QFormLayout(opt_box)
        self.auto_wl = QCheckBox("Auto window/level")
        self.auto_wl.setChecked(True)
        self.auto_wl.toggled.connect(self._toggle_wl)
        self.level_spin = self._spin(300, 0, 65535, 10)
        self.window_spin = self._spin(600, 1, 65535, 10)
        self.level_spin.setEnabled(False)
        self.window_spin.setEnabled(False)
        self.mask_spin = self._spin(0.08, 0.0, 1.0, 0.01)
        self.phase_range_spin = self._spin(219, 1, 1000, 1)
        self.fov_obl_spin = self._spin(100, 20, 300, 5)
        self.fov_ort_spin = self._spin(200, 50, 400, 5)
        self.subvox_check = QCheckBox("Show 81 sub-voxel outlines in D")
        self.subvox_check.setChecked(True)
        of.addRow(self.auto_wl)
        of.addRow("T1 level", self.level_spin)
        of.addRow("T1 window", self.window_spin)
        of.addRow("Brain-mask fraction", self.mask_spin)
        of.addRow("Phase range ±Hz", self.phase_range_spin)
        of.addRow("Oblique FOV (mm)", self.fov_obl_spin)
        of.addRow("Orthogonal FOV (mm)", self.fov_ort_spin)
        of.addRow(self.subvox_check)
        root.addWidget(opt_box)

        # Actions
        actions = QHBoxLayout()
        self.render_btn = QPushButton("Render A/B/D")
        self.render_btn.clicked.connect(self.render)
        self.export_btn = QPushButton("Export…")
        self.export_btn.clicked.connect(self._export)
        self.export_btn.setEnabled(False)
        self.status = QLabel("")
        actions.addWidget(self.render_btn)
        actions.addWidget(self.export_btn)
        actions.addWidget(self.status, stretch=1)
        root.addLayout(actions)

        # Figure display (sub-tabs A/B/D)
        self.fig_tabs = QTabWidget()
        root.addWidget(self.fig_tabs, stretch=1)

    @staticmethod
    def _spin(value, lo, hi, step) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(2 if step < 1 else 0)
        s.setValue(value)
        return s

    def _toggle_wl(self, auto: bool) -> None:
        self.level_spin.setEnabled(not auto)
        self.window_spin.setEnabled(not auto)

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose exam data directory")
        if d:
            self.dir_edit.setText(d)

    # --- discovery / render ----------------------------------------------

    def discover(self):
        from ..imaging.discover import discover_exam_inputs

        data_dir = self.dir_edit.text().strip()
        exam = self.exam_edit.text().strip()
        if not data_dir or not exam:
            self.status.setText("Set a data directory and exam number.")
            return None
        ex = discover_exam_inputs(data_dir, exam)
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

        return RenderOptions(
            fov_oblique=self.fov_obl_spin.value(),
            fov_ortho=self.fov_ort_spin.value(),
            t1_level=None if self.auto_wl.isChecked() else self.level_spin.value(),
            t1_window=None if self.auto_wl.isChecked() else self.window_spin.value(),
            phase_range=self.phase_range_spin.value(),
            mask_frac=self.mask_spin.value(),
            show_subvoxels=self.subvox_check.isChecked(),
        )

    def render(self):
        ex = self._exam or self.discover()
        if ex is None or not (ex.pfile and ex.t1):
            self.status.setText("Discover valid inputs first.")
            return
        self.status.setText("Rendering… (loading DICOM/P-file)")
        self.render_btn.setEnabled(False)
        try:
            from ..imaging.dicom import load_b0map, load_dicom_series
            from ..imaging.pfile import read_mrsi_geometry
            from ..imaging.render import generate_figures

            self.repaint()
            geom = read_mrsi_geometry(ex.pfile)
            t1 = load_dicom_series(ex.t1)
            phase_path = self.phase_combo.currentData() or ex.phase
            opts = self.current_options()
            phase = magnitude = None
            if phase_path:
                phase, magnitude = load_b0map(phase_path)
                if opts.mask_frac <= 0:
                    magnitude = None
            result = generate_figures(geom, t1, phase, magnitude, opts)
        except Exception as exc:
            self.status.setText(f"Error: {exc}")
            if self.isVisible():
                QMessageBox.warning(self, "Render error", str(exc))
            return
        finally:
            self.render_btn.setEnabled(True)

        self._result, self._geom = result, geom
        self._show_subvoxels = opts.show_subvoxels
        self._display(result)
        self.export_btn.setEnabled(True)
        self.status.setText("Rendered A, D" + (", B + phase stats" if result.figB else " (no phase map)"))

    def _display(self, result):
        from matplotlib.backends.backend_qtagg import (
            FigureCanvasQTAgg,
            NavigationToolbar2QT,
        )
        from PySide6.QtWidgets import QSizePolicy

        self.fig_tabs.clear()
        panels = [("A", result.figA), ("D", result.figD)]
        if result.figB is not None:
            panels.insert(1, ("B", result.figB))
        for name, fig in panels:
            page = QWidget()
            lay = QVBoxLayout(page)
            canvas = FigureCanvasQTAgg(fig)
            canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            canvas.setMinimumSize(480, 360)
            lay.addWidget(NavigationToolbar2QT(canvas, page))
            lay.addWidget(canvas, stretch=1)
            self.fig_tabs.addTab(page, f"Panel {name}")
        if result.stats is not None:
            self.fig_tabs.addTab(self._stats_table(result.stats), "Phase stats")

    @staticmethod
    def _stats_table(df) -> QTableWidget:
        cols = list(df.columns)
        table = QTableWidget(len(df), len(cols))
        table.setHorizontalHeaderLabels(cols)
        for r, (_, row) in enumerate(df.iterrows()):
            for c, col in enumerate(cols):
                v = row[col]
                text = f"{v:.2f}" if isinstance(v, float) else str(v)
                item = QTableWidgetItem(text)
                table.setItem(r, c, item)
        table.resizeColumnsToContents()
        table.setSortingEnabled(True)
        from PySide6.QtCore import Qt

        table.sortByColumn(0, Qt.AscendingOrder)  # macro rows first
        return table

    def _export(self):
        if self._result is None:
            return
        d = QFileDialog.getExistingDirectory(self, "Export figures to…")
        if not d:
            return
        from ..imaging.render import save_all

        written = save_all(self._result, d, self._geom, export_editable=True,
                           show_subvoxels=self._show_subvoxels)
        self.status.setText(f"Exported {len(written)} items to {d}")
