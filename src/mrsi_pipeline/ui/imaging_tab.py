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
    """Default folder for GUI exports: ``~/Desktop/GUI_output``.

    One fixed location (matching ``recon.cli.default_output_root``), not derived
    from the input tree — so exports, the recon's CSVs and the figures all land in
    the same syncable place regardless of where the source study sits. ``data_dir``
    is accepted for the call-site signature but no longer used.
    """
    return str(Path.home() / "Desktop" / "GUI_output")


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
        #: Supplied by AppWindow: the output root, to list completed fits and to
        #: resolve the chosen acquisition's panel C by scan id.
        self.output_root_getter = None
        #: The completed fit (scan id) the user picked, when a study has several.
        #: None means "follow the recon's last panel C" (the single-fit default).
        self._selected_scan_id = None
        #: Supplied by AppWindow: the labelled volume this study has, from the
        #: Anatomy tab. Panel E is the check that the anatomy being counted is
        #: where the spectra are sampled, so it is drawn from the volume
        #: actually used — hence a getter, which follows a re-segmentation.
        self.labels_getter = None
        self._labels_key = None
        self._labels = None
        #: Live-rendered panel CE, cached by (P-file, labels) — it needs a plain
        #: reconstruction of the P-file, so it is not redone on display toggles.
        self._ce_key = None
        self._ce_fig = None
        self._auto_wl = (300.0, 600.0)
        self._vol_key = None
        self._vols = None  # cached (geom, reference image, phase, magnitude)
        #: Supplied by AppWindow: the study's reference-image choice (Anatomy tab),
        #: an ``imaging.reference.ReferenceChoice`` or None for the T1.
        self.reference_getter = None
        #: The study's tumor ROI file (Anatomy tab), or None.
        self.roi_path_getter = None
        self._ref_clip = None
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

        # Inputs and Render options side by side, window/level folded into the
        # options: stacked, the controls took ~600 px and the panel page's
        # minimum then forced the whole window taller after Render panels.
        top = QHBoxLayout()
        top.addWidget(self._inputs_box(), stretch=1)
        top.addWidget(self._options_box(), stretch=1)
        root.addLayout(top)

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
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.dir_edit = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_dir)
        row = QHBoxLayout()
        row.addWidget(self.dir_edit)
        row.addWidget(browse)
        row_w = QWidget()
        row_w.setLayout(row)
        form.addRow("Data directory", row_w)
        # Resolve the exam and drop stale state whenever the study directory
        # changes — from Browse here, or a sync from another tab.
        self.dir_edit.textChanged.connect(self._on_dir_changed)
        self.exam_edit = QLineEdit()
        self.exam_edit.setPlaceholderText("e.g. 32599")
        form.addRow("Exam number", self.exam_edit)
        # Which fitted MRSI's panel C (spectral map) to show, when a study holds
        # several. Populated from the completed CSVs; hidden for a single fit.
        self.fit_combo = QComboBox()
        self.fit_combo.setToolTip(
            "The fitted MRSI acquisitions. Choosing one shows its panel C.")
        self.fit_combo.activated.connect(self._on_fit_chosen)
        self._fit_row_label = QLabel("Completed fit")
        form.addRow(self._fit_row_label, self.fit_combo)
        self.fit_combo.setVisible(False)
        self._fit_row_label.setVisible(False)
        discover = QPushButton("Discover inputs")
        discover.clicked.connect(self.discover)
        form.addRow(discover)
        self.t1_label = QLabel("T1: —")
        self.pfile_label = QLabel("P-file: —")
        found = QHBoxLayout()
        found.setContentsMargins(0, 0, 0, 0)
        found.addWidget(self.t1_label)
        found.addSpacing(16)
        found.addWidget(self.pfile_label, stretch=1)
        found_w = QWidget()
        found_w.setLayout(found)
        form.addRow(found_w)
        self.phase_combo = QComboBox()
        form.addRow("Phase series", self.phase_combo)
        return box

    def _options_box(self) -> QGroupBox:
        box = QGroupBox("Render options")
        of = QFormLayout(box)
        of.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.mask_spin = self._spin(0.08, 0.0, 1.0, 0.01)
        self.phase_range_spin = self._spin(219, 1, 1000, 1)
        self.fov_obl_spin = self._spin(100, 20, 300, 5)
        self.fov_ort_spin = self._spin(200, 50, 400, 5)
        self.ab_plane_combo = QComboBox()
        self.ab_plane_combo.addItem("MRSI plane", "oblique")  # default
        self.ab_plane_combo.addItem("Axial (native)", "axial")
        self.subvox_check = QCheckBox("Grid outlines in D")
        self.subvox_check.setToolTip("Show the voxel grid outlines in panel D.")
        self.subvox_check.setChecked(True)
        self.macro_check = QCheckBox("3×3 boxes in D")
        self.macro_check.setToolTip("Show the colour-coded 3×3 macro boxes in panel D.")
        self.macro_check.setChecked(False)   # off by default (RH, 2026-10-05)
        of.addRow("Brain-mask fraction", self._pair(self.mask_spin, "Phase range ±Hz",
                                                    self.phase_range_spin))
        of.addRow("FOV oblique (mm)", self._pair(self.fov_obl_spin, "orthogonal (mm)",
                                                 self.fov_ort_spin))
        of.addRow("A/B second view", self.ab_plane_combo)
        checks = QHBoxLayout()
        checks.setContentsMargins(0, 0, 0, 0)
        checks.addWidget(self.subvox_check)
        checks.addWidget(self.macro_check)
        checks.addStretch(1)
        checks_w = QWidget()
        checks_w.setLayout(checks)
        of.addRow(checks_w)
        self._window_level_rows(of)
        # Display toggles re-render fast from cached volumes.
        self.subvox_check.toggled.connect(self._on_display_toggle)
        self.macro_check.toggled.connect(self._on_display_toggle)
        self.ab_plane_combo.currentIndexChanged.connect(self._on_display_toggle)
        return box

    @staticmethod
    def _pair(first, label, second) -> QWidget:
        """Two fields on one form row: ``first  label second``."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(first)
        row.addSpacing(12)
        row.addWidget(QLabel(label))
        row.addWidget(second)
        row.addStretch(1)
        w = QWidget()
        w.setLayout(row)
        return w

    def _window_level_rows(self, form: QFormLayout) -> None:
        """Live T1 window/level, as two rows of the Render options form."""
        self.level_slider = QSlider(Qt.Horizontal)
        self.window_slider = QSlider(Qt.Horizontal)
        for s in (self.level_slider, self.window_slider):
            s.setRange(0, 2000)
            s.valueChanged.connect(self._apply_window)
        self.level_val = QLabel("—")
        self.window_val = QLabel("—")
        for v in (self.level_val, self.window_val):
            v.setMinimumWidth(44)
        auto = QPushButton("Auto")
        auto.setToolTip("Restore the default T1 window (white at 1.55 × white matter).")
        auto.clicked.connect(self._reset_window)
        # The Window row carries Auto; the Level row an equal blank, so the two
        # sliders line up.
        pad = QWidget()
        pad.setFixedWidth(auto.sizeHint().width())
        for label, slider, val, extra in (("Level", self.level_slider, self.level_val, pad),
                                          ("Window", self.window_slider, self.window_val, auto)):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(slider, stretch=1)
            row.addWidget(val)
            row.addWidget(extra)
            w = QWidget()
            w.setLayout(row)
            w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            form.addRow(f"T1 {label.lower()} (live)", w)

    @staticmethod
    def _spin(value, lo, hi, step) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(2 if step < 1 else 0)
        s.setValue(value)
        return s

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose exam data directory",
                                             getattr(self, "browse_start", ""))
        if d:
            self.dir_edit.setText(d)

    def set_default_dir(self, path: str) -> None:
        """Prefill the data directory (e.g. from the Segmentation tab) if empty."""
        if getattr(self, "dir_edit", None) is not None and not self.dir_edit.text().strip():
            self.set_data_dir(path)

    def set_data_dir(self, path: str) -> None:
        """Set the data directory; the textChanged handler resolves the exam."""
        if getattr(self, "dir_edit", None) is None:
            return
        if self.dir_edit.text() != path:
            self.dir_edit.setText(path)          # -> _on_dir_changed
        else:
            self._on_dir_changed(path)

    @staticmethod
    def _resolve_exam(path: str) -> str | None:
        """The exam number for a study, staging-free, for any source layout.

        ``detect_exam`` needs the canonical layout, so a Flywheel / scanner-export
        source (not staged until a run) reads the exam from its header/zip names via
        ``detect_study`` instead.
        """
        from ..imaging.discover import detect_exam

        exam = detect_exam(path)
        if not exam:
            try:
                from ..io.sources import detect_study

                exam = detect_study(path).exam
            except Exception:
                exam = None
        return exam

    def _on_dir_changed(self, text: str) -> None:
        """A new study directory: drop the previous study's stale state and exam.

        The data dir is shared across tabs, so it changes when the user switches
        studies anywhere. Without resetting, page 4 kept the old exam (→ "T1 not
        found" against the new study) and the old figures / fit selection.
        """
        path = (text or "").strip()
        if getattr(self, "dir_edit", None) is None or path == getattr(self, "_loaded_dir", None):
            return
        from pathlib import Path

        if not (path and Path(path).expanduser().is_dir()):
            return
        self._loaded_dir = path
        # Stale from the previous study — clear so nothing carries over.
        self._selected_scan_id = None
        self._exam = None
        self._result = None
        if getattr(self, "fig_tabs", None) is not None:
            self.fig_tabs.clear()
        exam = self._resolve_exam(path)
        self.exam_edit.setText(exam or "")
        self.refresh_fits()          # repopulate the picker for the new study

    # --- discovery / render ----------------------------------------------

    def _selected_pfile(self, staged):
        """The staged P-file for the completed fit chosen in ``fit_combo``, if any.

        The fit's scan id is ``{base}_{ident}``, so it ends with the acquisition
        ident — match that against the staged acquisitions to pick the right grid.
        """
        if not self._selected_scan_id:
            return None
        from ..io.sources import staged_mrsi_pfiles

        staged_pfiles = staged_mrsi_pfiles(staged)
        for ident, pfile in staged_pfiles:
            if (self._selected_scan_id == ident
                    or self._selected_scan_id.endswith(f"_{ident}")):
                return pfile
        # ⚠️ A fit named by the bare base (``testcsi53``, from before scan ids
        # carried the series) has no ident to match. Falling through to the Recon
        # tab's first ticked series drew a single voxel's box in panel A, so ask
        # the fit itself: its recon manifest records the P-file it was made from.
        return self._manifest_pfile(self._selected_scan_id, staged_pfiles)

    def _fit_zerofill(self):
        """The selected fit's recon grid (its manifest), or ``None`` for the default.

        The panels draw that fit's sub-voxels, so they must use its grid: a
        testcsi23 fit made at 64 stays a 64 grid until it is refitted.
        """
        from ..io.sources import manifest_zerofill

        root = self.output_root_getter() if self.output_root_getter else None
        return manifest_zerofill(root, self._selected_scan_id)

    def _manifest_pfile(self, scan_id, staged_pfiles):
        """The staged MRSI P-file a fit's recon manifest names, matched by file name."""
        import json

        root = self.output_root_getter() if self.output_root_getter else None
        manifest = Path(root) / f"{scan_id}_recon_manifest.json" if root else None
        if manifest is None or not manifest.is_file():
            return None
        try:
            name = Path(json.loads(manifest.read_text()).get("pfile") or "").name
        except (OSError, ValueError):
            return None
        return next((p for _, p in staged_pfiles if name and p.name == name), None)

    def discover(self):
        from ..imaging.discover import detect_exam, discover_exam_inputs

        data_dir = self.dir_edit.text().strip()
        if not data_dir:
            self.status.setText("Set a data directory.")
            return None
        # 🔑 Stage a Flywheel/scanner-export source to the canonical layout first:
        # detect_exam/discover_exam_inputs need it, and the CLIs stage the same way
        # on run. Without this, Figure 2 found no T1/P-file for those sources.
        from ..io.sources import resolve_data_dir

        try:
            _study, staged, _ = resolve_data_dir(data_dir)
        except Exception as exc:
            self.status.setText(f"Could not read the study: {exc}")
            return None
        exam = self.exam_edit.text().strip() or (detect_exam(staged) or "")
        if not exam:
            self.status.setText("No exam number found in this study.")
            return None
        self.exam_edit.setText(exam)

        ex = discover_exam_inputs(staged, exam)
        # P-file: the selected completed fit's acquisition, else the recon's series.
        pfile = self._selected_pfile(staged)
        if pfile is None:
            series = self.series_getter() if self.series_getter else None
            if series is not None:
                from ..io.config import discover_pfile

                pfile = discover_pfile(staged, series=series)
        if pfile is not None:
            from ..imaging.discover import phase_for
            # The field map that goes with THIS acquisition: the last shim
            # iteration before it (imaging.discover.phase_before).
            ex = ex.__class__(**{**ex.__dict__, "pfile": pfile,
                                 "phase": phase_for(ex, pfile)})
        self._exam = ex
        self.t1_label.setText(f"T1: {ex.t1.name if ex.t1 else '— not found'}")
        self.pfile_label.setText(
            f"P-file: {ex.pfile.parent.name + '/' + ex.pfile.name if ex.pfile else '— not found'}"
        )
        self.phase_combo.clear()
        for c in ex.phase_candidates:
            self.phase_combo.addItem(c.label, c.path)
        for i, c in enumerate(ex.phase_candidates):
            if c.path == ex.phase:
                self.phase_combo.setCurrentIndex(i)
        # Populate the completed-fit picker from the output tree, so a study fitted
        # earlier shows its panel C here without a recon run this session. Default
        # to the first fit when nothing is selected yet, so panel C resolves.
        self.refresh_fits()
        if self._selected_scan_id is None and self.fit_combo.count():
            self._selected_scan_id = self.fit_combo.itemText(0) or None
        miss = ex.missing()
        self.status.setText("Inputs found." if not miss else f"Missing: {', '.join(miss)}")
        return ex

    def _reference_path(self, ex):
        """``(series to draw on, note)``: the study's reference image, else the T1.

        The choice is made on the Anatomy tab (``imaging.reference``); a choice that
        is not in this exam falls back to the T1 with a note, and a series in another
        frame of reference raises ``ReferenceMismatch``.
        """
        from ..imaging.reference import check_frame, resolve

        getter = getattr(self, "reference_getter", None)
        choice = getter() if getter else None
        if choice is None:
            self._set_reference_label(ex, None)
            return ex.t1, None
        path = resolve(ex, choice)
        if path is None:
            self._set_reference_label(ex, None)
            return ex.t1, f"reference {choice.label} is not in this exam; drawn on the T1"
        check_frame(ex.t1, path)
        self._set_reference_label(ex, path, choice)
        return path, None

    def _set_reference_label(self, ex, path, choice=None):
        t1 = f"T1: {ex.t1.name if ex.t1 else '— not found'}"
        if path is not None and path != ex.t1:
            t1 += f"   Reference: {choice.description or path.name} ({path.name})"
        self.t1_label.setText(t1)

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
        # The study's tumor ROI (Anatomy tab) overrides FastSurfer in its voxels;
        # the key follows its file so a save or an erase re-renders.
        roi_getter = getattr(self, "roi_path_getter", None)
        roi_path = roi_getter() if roi_getter else None
        stamp = roi_path.stat().st_mtime if roi_path is not None and roi_path.is_file() else None
        key = f"{path}|{roi_path}|{stamp}"
        if key == self._labels_key:
            return self._labels
        try:
            from ..segmentation.project import load_label_volume

            labels = load_label_volume(path)
            if roi_path is not None:
                from ..segmentation.tumor import apply_tumor_roi, read_roi_file

                labels, _ = apply_tumor_roi(labels, read_roi_file(roi_path).mask)
            self._labels = labels
            self._labels_key = key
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
        try:
            ref_path, ref_note = self._reference_path(ex)
        except Exception as exc:  # ReferenceMismatch: another frame of reference
            self.status.setText(f"Reference image refused: {exc}")
            if self.isVisible():
                QMessageBox.warning(self, "Reference image", str(exc))
            return
        from ..imaging.reference import display_clip

        self._ref_clip = display_clip(ex, ref_path)
        if opts.t1_clip is None:
            opts.t1_clip = self._ref_clip
        phase_path = self.phase_combo.currentData() or ex.phase
        key = (str(ex.pfile), str(ref_path), str(phase_path), opts.mask_frac > 0,
               self._fit_zerofill())
        new_load = key != self._vol_key

        self.render_btn.setEnabled(False)
        try:
            from ..imaging.render import generate_figures

            if new_load:
                self.status.setText("Rendering… (loading DICOM/P-file)")
                self.repaint()
                from ..imaging.dicom import load_b0map
                from ..imaging.pfile import read_mrsi_geometry

                geom = read_mrsi_geometry(ex.pfile, self._fit_zerofill())
                from ..imaging.reference import load_reference_volume

                t1 = load_reference_volume(ref_path)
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
        if self._ce_source is not None:
            drawn.append("CE")
        text = "Rendered " + ", ".join(sorted(drawn))
        if ref_note:
            text += f" — {ref_note}"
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
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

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
            canvas.setMinimumSize(360, 200)
            lay.setContentsMargins(0, 0, 0, 0)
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
        panel_ce = self._panel_ce_page()
        if panel_ce is not None:
            index = next((i for i in range(self.fig_tabs.count())
                          if self.fig_tabs.tabText(i) == "Panel E"), None)
            index = self.fig_tabs.count() if index is None else index + 1
            self.fig_tabs.insertTab(index, panel_ce, "Panel CE")
        if result.stats is not None:
            self.fig_tabs.addTab(self._stats_table(result.stats), "Phase stats")
        # Stay on the panel the user was viewing across a re-render.
        if prev:
            for i in range(self.fig_tabs.count()):
                if self.fig_tabs.tabText(i) == prev:
                    self.fig_tabs.setCurrentIndex(i)
                    break

    def _panel_c_path(self):
        """The panel C to show: the chosen completed fit's, else the recon's last.

        When a study holds several fitted MRSI the user picks one (``fit_combo``);
        its panel C is resolved by scan id under the output root. With no choice
        (the single-fit case) this falls back to whatever the recon last produced.
        """
        from ..imaging.render import find_panel_c

        root = self.output_root_getter() if self.output_root_getter else None
        if self._selected_scan_id and root:
            path = find_panel_c(root, scan_id=self._selected_scan_id)
            if path:
                return path
        getter = getattr(self, "panel_c_getter", None)
        path = getter() if getter else None
        if path:
            return path
        # Fallback: a study fitted in a PREVIOUS session (just browsed here, no
        # recon run this session) has its panel C on disk under the output root.
        # Resolve it by exam so page 4 shows it without re-running the recon.
        if root:
            exam = (self.exam_edit.text().strip()
                    or (self._exam.exam if self._exam else None))
            return find_panel_c(root, scan_id=self._selected_scan_id, exam=exam)
        return None

    def refresh_fits(self) -> None:
        """Repopulate the completed-fit picker from the output tree, for THIS study."""
        if getattr(self, "fit_combo", None) is None:
            return
        root = self.output_root_getter() if self.output_root_getter else None
        from ..io.config import completed_fits
        from ..io.sources import base_scan_id

        # The output root is shared across studies; restrict to this one's fits.
        data_dir = self.dir_edit.text().strip() if self.dir_edit else ""
        base = base_scan_id(data_dir) if data_dir else None
        fits = completed_fits(root, base=base) if root else []
        current = self._selected_scan_id or self.fit_combo.currentText()
        self.fit_combo.blockSignals(True)
        self.fit_combo.clear()
        self.fit_combo.addItems(fits)
        if current in fits:
            self.fit_combo.setCurrentText(current)
        elif fits:
            self.fit_combo.setCurrentIndex(0)
            self._selected_scan_id = fits[0]
        self.fit_combo.blockSignals(False)
        several = len(fits) > 1
        self.fit_combo.setVisible(several)
        self._fit_row_label.setVisible(several)

    def _on_fit_chosen(self, index: int) -> None:
        self._selected_scan_id = self.fit_combo.itemText(index) or None
        if self._result is None:
            return
        # ⚠️ Panels A/B/D/E are drawn from ONE acquisition's geometry. Choosing another
        # fit used to swap only panel C, so an export then filed the first series'
        # Rx/phase/grid/segmentation panels under the new scan id (testcsi56_16, a
        # bilateral 90 x 50 mm box, exported with series 10's single 45 x 50 mm box;
        # RH, 2026-12-02). Re-discover this fit's P-file and redraw when it differs.
        if self._needs_rerender():
            self.render()
        else:
            self._replace_panel_c()

    def _needs_rerender(self) -> bool:
        """Whether the drawn panels belong to another acquisition (or grid) than the
        selected fit's."""
        drawn = self._vol_key
        if drawn is None:
            return False
        data_dir = self.dir_edit.text().strip()
        try:
            from ..io.sources import resolve_data_dir
            _study, staged, _ = resolve_data_dir(data_dir)
        except Exception:                      # noqa: BLE001 - no study: nothing to compare
            return False
        pfile = self._selected_pfile(staged)
        if pfile is None:                      # no per-fit acquisition: keep what is drawn
            return False
        if (str(pfile), self._fit_zerofill()) == (drawn[0], drawn[-1]):
            return False
        self._exam = None                      # render() re-discovers this fit's inputs
        return True

    def _replace_panel_c(self) -> None:
        """Rebuild the Panel C and Panel CE sub-tabs for the current selection."""
        for name, builder in (("Panel C", self._panel_c_page),
                              ("Panel CE", self._panel_ce_page)):
            for i in range(self.fig_tabs.count()):
                if self.fig_tabs.tabText(i) == name:
                    self.fig_tabs.removeTab(i)
                    break
            page = builder()
            if page is not None:
                self.fig_tabs.addTab(page, name)

    def _panel_c_page(self):
        """A scrollable view of the recon's panel C, or ``None`` if not drawn.

        Best-effort by design: the imaging panels must render whether or not a
        recon has been run for this study.
        """
        path = self._panel_c_path()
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

    #: What the Panel CE tab is showing: a recon PNG path, a live figure, or None.
    _ce_source = None

    def _panel_ce_path(self):
        """The recon's panel CE for the chosen fit (or this study), if written."""
        from ..imaging.render import find_panel_ce

        root = self.output_root_getter() if self.output_root_getter else None
        if not root:
            return None
        exam = (self.exam_edit.text().strip()
                or (self._exam.exam if self._exam else None))
        if self._selected_scan_id:
            return find_panel_ce(root, scan_id=self._selected_scan_id, exam=exam)
        return find_panel_ce(root, exam=exam)

    def _panel_ce_live(self):
        """Render panel CE from the P-file when the recon has not written one.

        Needs the labels (as panel E does) and a plain reconstruction of the
        selected acquisition's P-file (a few seconds, no LCModel), cached by
        (P-file, labels). Best-effort: any failure just means no CE tab.
        """
        labels = self._load_labels()
        ex = self._exam
        if labels is None or ex is None or not ex.pfile or self._vols is None:
            return None
        key = (str(ex.pfile), self._labels_key)
        if key == self._ce_key:
            return self._ce_fig
        try:
            from ..imaging.render import render_panel_ce
            from ..recon.recon import reconstruct

            geom, t1, _, _ = self._vols
            res = reconstruct(ex.pfile, zerofill=geom.zerofill)
            fig = render_panel_ce(t1, labels, geom, res.fids(), res.label_grid(),
                                  sw=res.layout.spectral_width, hzppm=res.hzppm,
                                  clip=getattr(self, "_ref_clip", None))
        except Exception:
            fig = None
        self._ce_key, self._ce_fig = key, fig
        return fig

    def _panel_ce_page(self):
        """The Panel CE tab: the recon's PNG (the spectra actually fitted) when
        present, else a live render; ``None`` when the study is not segmented."""
        path = self._panel_ce_path()
        if path and Path(path).exists():
            self._ce_source = Path(path)
            return self._image_page(path)
        fig = self._panel_ce_live()
        self._ce_source = fig
        if fig is None:
            return None
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        page = QWidget()
        lay = QVBoxLayout(page)
        canvas = FigureCanvasQTAgg(fig)
        canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        canvas.setMinimumSize(360, 200)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(canvas, stretch=1)
        return page

    @staticmethod
    def _image_page(path):
        """A scrollable view of a rendered PNG, or ``None`` if it will not load."""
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
        # Never file one acquisition's panels under another's scan id (see _on_fit_chosen).
        if self._needs_rerender():
            self.render()
            if self._result is None or self._needs_rerender():
                self.status.setText("Export stopped: the panels could not be redrawn for "
                                    f"{self._selected_scan_id}.")
                return
        getter = getattr(self, "output_root_getter", None)
        root = getter() if callable(getter) else None
        start = str(root) if root else default_gui_output_dir(self.dir_edit.text())
        Path(start).mkdir(parents=True, exist_ok=True)  # create the default GUI_out
        d = QFileDialog.getExistingDirectory(self, "Export figures to…", start)
        if not d:
            return
        from ..imaging.render import save_all

        exam = self._exam.exam if self._exam else self.exam_edit.text().strip()
        # Panel C is whichever fit is selected here (or the recon's last), so the
        # export carries exactly the panel already shown as a sub-tab.
        panel_c = self._panel_c_path()
        if panel_c and not Path(panel_c).exists():
            panel_c = None
        written = save_all(self._result, d, self._geom, export_editable=True,
                           show_subvoxels=self._show_subvoxels, exam=exam,
                           panel_c=panel_c, panel_ce=self._ce_source,
                           scan_id=self._selected_scan_id)
        # Remember the *base* folder chosen (the GUI_out), so the segmentation CSV
        # lands there as a sibling of <exam>_figures/, not inside it.
        self.last_export_dir = d
        target = written[0].parent if written else d
        self.status.setText(f"Exported {len(written)} items to {target}")
