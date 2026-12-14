"""Anatomy tab: segment the T1 and project it onto the MRSI grid.

This is the page that makes a study self-contained. Presented with only a T1, a
phase map and a P-file, it produces the ``<scan>_percentages_<token>.txt`` files
the Results page consumes — no waiting on another site's projection.

Two stages, one button, because they have very different properties
(``docs/segmentation-local.md``):

* **segmentation** (T1 → labelled volume) is *not* reproducible across tools and
  versions, takes minutes, and is cached — so a re-run only re-projects;
* **projection** (labelled volume → per-sub-voxel fractions) is fixed arithmetic
  on known geometry, exact, and seconds.

⚠️ **Leave "Labelled volume" empty in the normal case.** It exists for the study
where a segmentation already exists — the other site's ``.mgz``, or one produced
by a different tool — and projecting a volume you were given is the *only* way
to compare like with like against their ``.txt`` files. Filling it in skips the
segmentation stage entirely.

⚠️ **The T1 fed to FastSurfer is the raw series, never a resliced one.**
FreeSurfer conforms internally, so a resliced input is interpolated twice, and
small structures pay for it. Obliquity is handled by the projection, which
samples in the MRSI frame — see the module docstring of
:mod:`~mrsi_pipeline.segmentation.fastsurfer`.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QSize, Qt, QThread, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..segmentation.fastsurfer import SEG_RELPATH


class SegmentTab(QWidget):
    """T1 -> FastSurfer labels -> per-sub-voxel tissue fractions."""

    #: Emitted with the exit code once a run finishes, success or failure.
    #: Segmentation runs on a worker thread, so this is the only completion point.
    run_finished = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        #: Supplied by AppWindow so all three stages write to one output root —
        #: the pipeline reads generated files from there, so a tab writing
        #: somewhere else would produce a study that cannot be analysed.
        self.output_root_getter = None
        #: The common output tree while the Scratch workspace is active (AppWindow).
        self.baseline_root_getter = None
        #: Where the folder dialogs start: the active workspace's raw-data root.
        self.browse_start = ""
        #: The scan id WE filled in, so a user's own is never overwritten.
        self._auto_scan_id = ""
        self._worker = None
        self._thread = None
        #: The reference image picked this session (``imaging.reference``); None
        #: means "read the study's reference.json" (or the T1 when there is none).
        self._reference = None
        self._reference_set = False
        #: Called after the reference image changes (AppWindow: re-render Figure 2).
        self.reference_changed = None
        #: Called after the manual ROI is saved or removed (AppWindow: re-render).
        self.roi_changed = None
        self._ref_exam = None
        self._roi_editor = None
        self._build_ui()

    # --- construction ----------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.addWidget(self._inputs_box())
        root.addWidget(self._reference_box())
        root.addWidget(self._segment_box())
        # 🔑 No projection here. Panel 1 produces ONE study-level labelled volume;
        # projecting it onto each MRSI acquisition's grid is Panel 2's per-series
        # job (a study may hold several MRSI with different grids). Keeping the
        # segmentation series-independent is also what stops a series switch from
        # re-running the ~2-minute FastSurfer under a series-suffixed cache key.

        actions = QHBoxLayout()
        self.run_btn = QPushButton("Segment (FastSurfer)")
        self.run_btn.clicked.connect(self.run)
        # Determinate, driven by FastSurfer's own per-plane and per-batch log:
        # this job runs for minutes, and an indeterminate bar on a job that long
        # tells the user nothing about whether it is stuck.
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFormat("%p%")
        self.progress.setMaximumWidth(220)
        self.status = QLabel("")
        actions.addWidget(self.run_btn)
        actions.addWidget(self.progress)
        actions.addWidget(self.status, stretch=1)
        root.addLayout(actions)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText(
            "Segmentation progress and the region files written appear here.\n\n"
            "First run on a study: a few minutes (FastSurfer, CPU). The labelled "
            "volume is cached, so re-running only re-projects."
        )
        root.addWidget(self.log, stretch=1)

    def _inputs_box(self) -> QGroupBox:
        box = QGroupBox("Inputs")
        form = QFormLayout(box)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self.data_dir_edit = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_data_dir)
        form.addRow("Data directory", _row(self.data_dir_edit, browse))

        self.scan_id_edit = QLineEdit()
        self.scan_id_edit.setPlaceholderText("auto-detected from the study files")
        form.addRow("Scan id", self.scan_id_edit)

        self.out_label = _PathLabel(
            "—",
            note="Set on the Recon tab. All three stages share one output root "
                 "so that the Results page finds what this page writes.",
        )
        form.addRow("Output root", self.out_label)

        self.labels_edit = QLineEdit()
        self.labels_edit.setPlaceholderText(
            "empty = segment the T1 here (the normal case)"
        )
        pick = QPushButton("Browse…")
        pick.clicked.connect(self._browse_labels)
        form.addRow("Labelled volume", _row(self.labels_edit, pick))

        self.t1_label = _PathLabel("—")
        form.addRow("T1 series", self.t1_label)
        self.data_dir_edit.textChanged.connect(self._discover)
        self.labels_edit.textChanged.connect(self._sync_enabled)
        return box

    def _reference_box(self) -> QGroupBox:
        """Which series the figures (and ROI drawing) are drawn on: T1 by default."""
        box = QGroupBox("Reference image (display and drawing)")
        form = QFormLayout(box)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.reference_combo = QComboBox()
        self.reference_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.reference_combo.addItem("T1 (default)", None)
        self.reference_combo.activated.connect(self._on_reference_picked)
        self.reference_list_btn = QPushButton("List series")
        self.reference_list_btn.setToolTip(
            "Read this study's image series (stages a Flywheel or scanner-export "
            "study first, as the Figures tab does).")
        self.reference_list_btn.clicked.connect(lambda: self._list_series(stage=True))
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.reference_combo, stretch=1)
        lay.addWidget(self.reference_list_btn)
        form.addRow("Series", row)
        roi_row = QWidget()
        rlay = QHBoxLayout(roi_row)
        rlay.setContentsMargins(0, 0, 0, 0)
        self.roi_btn = QPushButton("Draw ROI…")
        self.roi_btn.setToolTip(
            "Draw (or import) up to three named ROIs on the reference series. Each "
            "overrides FastSurfer in its voxels (tissue fractions still sum to 1) and "
            "becomes its own region, roi_<name>, with its own fit at the next fit.")
        self.roi_btn.clicked.connect(self.open_roi_editor)
        self.roi_label = QLabel("")
        self.roi_label.setStyleSheet("color: gray;")
        rlay.addWidget(self.roi_btn)
        rlay.addWidget(self.roi_label, stretch=1)
        form.addRow("Manual ROI", roi_row)
        note = QLabel(
            "Figures and drawing only: FastSurfer always segments the T1. Series of "
            "the same exam are aligned by scanner coordinates — no registration, so "
            "motion between scans is not corrected.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        form.addRow("", note)
        return box

    def _list_series(self, stage: bool = False) -> None:
        """Fill the reference combo from the study's image series."""
        from ..imaging.discover import detect_exam, discover_exam_inputs

        data_dir = self.data_dir_edit.text().strip()
        self.reference_combo.blockSignals(True)
        self.reference_combo.clear()
        self.reference_combo.addItem("T1 (default)", None)
        self._ref_exam = None
        try:
            if not data_dir or not Path(data_dir).expanduser().is_dir():
                return
            staged = Path(data_dir).expanduser()
            if stage:
                from ..io.sources import resolve_data_dir

                try:
                    _study, staged, _ = resolve_data_dir(data_dir)
                except Exception as exc:
                    self.status.setText(f"Could not read the study: {exc}")
                    return
            try:
                exam = detect_exam(staged)
                ex = discover_exam_inputs(staged, exam) if exam else None
            except Exception:
                ex = None
            if ex is None:
                return
            self._ref_exam = ex
            for sd in ex.series:
                tag = "  [T1]" if sd.path == ex.t1 else ""
                self.reference_combo.addItem(f"{sd.description or '(no description)'}"
                                             f"  —  {sd.path.name}{tag}", sd)
            current = self.reference_choice()
            if current is not None:
                for i in range(1, self.reference_combo.count()):
                    if self.reference_combo.itemData(i).path.name == current.folder:
                        self.reference_combo.setCurrentIndex(i)
                        break
        finally:
            self.reference_combo.blockSignals(False)

    def _on_reference_picked(self, index: int) -> None:
        """Validate and record the user's choice (``<out>/<scan>_seg/reference.json``)."""
        from ..imaging.reference import ReferenceMismatch, check_frame, choice_for, write_reference

        sd = self.reference_combo.itemData(index)
        ex = self._ref_exam
        choice = None
        if sd is not None and not (ex is not None and sd.path == ex.t1):
            try:
                check_frame(ex.t1 if ex is not None else None, sd.path)
            except ReferenceMismatch as exc:
                QMessageBox.warning(self, "Reference image", str(exc))
                self.reference_combo.setCurrentIndex(0)
                sd = None
            else:
                choice = choice_for(sd)
        self._reference, self._reference_set = choice, True
        root, scan_id = self.output_root(), self.scan_id_edit.text().strip()
        if root is not None and scan_id:
            write_reference(root, scan_id, choice)
            self.status.setText(
                f"Reference image: {choice.label}" if choice else "Reference image: the T1")
        else:
            self.status.setText("Reference noted for this session; set the output root "
                                "(Recon tab) to save it with the study.")
        if self.reference_changed is not None:
            self.reference_changed()

    # --- manual ROI --------------------------------------------------------

    def manual_roi_path(self) -> Path | None:
        """The study's saved manual ROI under the output root, or None.

        Output root only (not the common tree's): the fit's projection reads the
        ROI from the root it writes to, and the figures must show the same thing.
        """
        from ..segmentation.manual_roi import find_roi

        return find_roi(self.output_root(), self.scan_id_edit.text().strip())

    def _update_roi_label(self) -> None:
        path = self.manual_roi_path()
        if path is None:
            self.roi_label.setText("none")
            return
        try:
            from ..segmentation.manual_roi import read_roi_file

            self.roi_label.setText(read_roi_file(path).describe() or "empty")
        except Exception as exc:
            self.roi_label.setText(f"unreadable: {exc}")

    def _roi_saved(self) -> None:
        self._update_roi_label()
        if self.roi_changed is not None:
            self.roi_changed()

    def open_roi_editor(self) -> None:
        """Open the drawing window on the reference series (the T1 by default)."""
        root, scan_id = self.output_root(), self.scan_id_edit.text().strip()
        data_dir = self.data_dir_edit.text().strip()
        if root is None or not scan_id or not data_dir:
            QMessageBox.information(self, "Manual ROI", "Choose a study and set the output "
                                    "root (Recon tab) first: the ROI is saved with the study.")
            return
        from PySide6.QtWidgets import QApplication

        from ..imaging.discover import detect_exam, discover_exam_inputs
        from ..imaging.reference import display_clip, load_reference_volume, resolve
        from ..io.config import mrsi_pfiles
        from ..io.sources import resolve_data_dir
        from ..segmentation.project import load_label_volume
        from ..segmentation.manual_roi import read_roi
        from .roi_editor import RoiEditor

        # ⚠️ No QApplication.setOverrideCursor here: on this macOS it aborts the
        # process inside Qt's cocoa plugin (CGImageCreate on the cursor image,
        # three crash reports 2026-12-14). A status line instead.
        self.status.setText("Opening the drawing window (loading the reference series)…")
        QApplication.processEvents()
        try:
            try:
                _study, staged, _ = resolve_data_dir(data_dir)
                exam = detect_exam(staged)
                ex = discover_exam_inputs(staged, exam) if exam else None
            except Exception as exc:
                QMessageBox.warning(self, "Manual ROI", f"Could not read the study: {exc}")
                return
            if ex is None or ex.t1 is None:
                QMessageBox.warning(self, "Manual ROI", "No T1 series found in this study.")
                return
            choice = self.reference_choice()
            ref_dir = resolve(ex, choice) or ex.t1
            if ref_dir == ex.t1:
                choice = None
            try:
                ref = load_reference_volume(ref_dir)
            except Exception as exc:
                QMessageBox.warning(self, "Manual ROI", f"Could not load {ref_dir.name}: {exc}")
                return
            labels = None
            lp = self.labels_path()
            if lp is not None:
                try:
                    labels = load_label_volume(lp)
                except Exception:
                    labels = None
            geoms = []
            try:
                from ..imaging.pfile import read_mrsi_geometry

                from ..io.config import series_of

                for pf in mrsi_pfiles(staged):
                    try:
                        geoms.append((f"series {series_of(pf)}",
                                      read_mrsi_geometry(pf, None)))
                    except Exception:
                        pass
            except Exception:
                pass
            existing = None
            try:
                existing = read_roi(root, scan_id)
            except Exception as exc:
                QMessageBox.warning(self, "Manual ROI", f"The saved ROI is unreadable ({exc}); "
                                    "starting from an empty one.")
            label = choice.label if choice is not None else f"T1 ({ref_dir.name})"
            self._roi_editor = RoiEditor(
                ref, out_root=root, scan_id=scan_id, reference_choice=choice,
                reference_label=label, clip=display_clip(ex, ref_dir), labels=labels,
                geometries=geoms, existing=existing, on_saved=self._roi_saved, parent=self)
        finally:
            self.status.setText("")
        self._roi_editor.setAttribute(Qt.WA_DeleteOnClose)
        self._roi_editor.show()

    def reference_choice(self):
        """The study's reference image (``ReferenceChoice``), or None for the T1."""
        if self._reference_set:
            return self._reference
        from ..imaging.reference import read_reference

        scan_id = self.scan_id_edit.text().strip()
        found = read_reference(self.output_root(), scan_id)
        if found is None and self.baseline_root_getter is not None:
            found = read_reference(self.baseline_root_getter(), scan_id)
        return found

    def _segment_box(self) -> QGroupBox:
        box = QGroupBox("Segmentation (skipped when a labelled volume is given)")
        form = QFormLayout(box)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self.fastsurfer_edit = QLineEdit()
        self.fastsurfer_edit.setPlaceholderText(
            "$FASTSURFER_HOME, else ~/Desktop/FastSurfer"
        )
        pick = QPushButton("Browse…")
        pick.clicked.connect(self._browse_fastsurfer)
        form.addRow("FastSurfer", _row(self.fastsurfer_edit, pick))

        self.device_combo = QComboBox()
        self.device_combo.addItems(["cpu", "cuda"])
        # Preselect cuda where an NVIDIA GPU is visible (e.g. the CNI server's
        # RTX PRO 2000); everywhere else, and on any Mac, cpu as before.
        from ..segmentation.fastsurfer import cuda_available
        if cuda_available():
            self.device_combo.setCurrentText("cuda")
        self.device_combo.setToolTip(
            "cuda on a host with an NVIDIA GPU (preselected when nvidia-smi lists "
            "one): a segmentation drops from tens of minutes to about one. "
            "FastSurfer's PyTorch must support the GPU (Blackwell needs CUDA 12.8+).\n\n"
            "⚠️ Metal/mps is NOT a supported FastSurfer device — a Mac's GPU "
            "cores do not accelerate this."
        )
        form.addRow("Device", self.device_combo)

        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(0, 128)
        self.threads_spin.setValue(0)
        self.threads_spin.setSpecialValueText("FastSurfer default")
        form.addRow("Threads", self.threads_spin)

        self.resegment_check = QCheckBox("Re-run even if a labelled volume is cached")
        self.resegment_check.setToolTip(
            "Off by default: the segmentation is minutes long and does not change "
            "unless the T1 or FastSurfer does."
        )
        form.addRow("", self.resegment_check)
        return box

    # --- inputs ----------------------------------------------------------

    def _browse_data_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose the study directory",
                                             self.data_dir_edit.text().strip() or self.browse_start)
        if d:
            self.data_dir_edit.setText(d)

    def _browse_labels(self) -> None:
        f, _ = QFileDialog.getOpenFileName(
            self, "Choose a labelled volume", self.data_dir_edit.text().strip(),
            "Label volumes (*.mgz *.mgh *.nii *.nii.gz);;All files (*)")
        if f:
            self.labels_edit.setText(f)

    def _browse_fastsurfer(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose the FastSurfer checkout",
                                             self.fastsurfer_edit.text().strip())
        if d:
            self.fastsurfer_edit.setText(d)

    def _discover(self, text: str = "") -> None:
        """Fill in the scan id and report which T1 series would be segmented."""
        data_dir = self.data_dir_edit.text().strip()
        if not data_dir or not Path(data_dir).expanduser().is_dir():
            self.t1_label.setText("—")
            return
        from ..io.sources import base_scan_id

        if self._scan_id_is_auto():
            # The BASE (series-less) scan id: Panel 1's one labelled volume is
            # shared by every series, so it must not carry a series suffix.
            value = base_scan_id(data_dir) or ""
            self._auto_scan_id = value
            self.scan_id_edit.setText(value)
        # A new study: forget this session's pick, read the study's own.
        self._reference, self._reference_set = None, False
        self._list_series(stage=False)
        self._update_roi_label()
        t1 = self.t1_dir()
        if t1 is not None:
            self.t1_label.setText(str(t1))
        else:
            # A Flywheel / scanner-export source is not in the canonical layout
            # until the run stages it, so its T1 is invisible to a no-extract
            # preview. Say it will be found on the run rather than "not found".
            from ..io.sources import detect_study

            layout = detect_study(data_dir).layout
            self.t1_label.setText(
                "found after staging" if layout in ("flywheel", "scanner_export")
                else "not found")
        self._sync_enabled()

    def t1_dir(self) -> Path | None:
        """The T1 series that would be segmented, discovered from the study.

        Best-effort and no-extract: returns None for an unstaged Flywheel /
        scanner-export source (the run stages and finds it); the preview label
        says so rather than claiming the T1 is missing.
        """
        data_dir = self.data_dir_edit.text().strip()
        if not data_dir:
            return None
        from ..imaging.discover import detect_exam, discover_exam_inputs

        try:
            exam = detect_exam(data_dir)
            found = discover_exam_inputs(data_dir, exam) if exam else None
        except Exception:
            return None
        return found.t1 if found else None

    def output_root(self) -> Path | None:
        root = self.output_root_getter() if self.output_root_getter else None
        return Path(root).expanduser() if root else None

    def _sync_enabled(self) -> None:
        """Grey out the segmentation controls when a labelled volume is given."""
        segmenting = not self.labels_edit.text().strip()
        for w in (self.fastsurfer_edit, self.device_combo, self.threads_spin,
                  self.resegment_check):
            w.setEnabled(segmenting)
        root = self.output_root()
        self.out_label.setText(str(root) if root else "— (set on the Recon tab)")

    # --- what this stage hands to the next -------------------------------

    def labels_path(self) -> Path | None:
        """The labelled volume this study has, if any: given, else segmented.

        Figure 2's panel E is drawn from this, so it is exposed rather than kept
        internal — the check that the anatomy being counted is where the spectra
        are sampled is only meaningful against the volume actually used.
        """
        given = self.labels_edit.text().strip()
        if given:
            path = Path(given).expanduser()
            return path if path.is_file() else None
        root, scan_id = self.output_root(), self.scan_id_edit.text().strip()
        if not root or not scan_id:
            return None
        cached = root / f"{scan_id}_seg" / scan_id / SEG_RELPATH
        if cached.is_file():
            return cached
        # Scratch workspace: reuse the common tree's segmentation, read only.
        base = self.baseline_root_getter() if self.baseline_root_getter else None
        if base is not None:
            common = Path(base) / f"{scan_id}_seg" / scan_id / SEG_RELPATH
            if common.is_file():
                return common
        return None

    def _scan_id_is_auto(self) -> bool:
        """Is the scan id still ours to manage, or did the user type one?"""
        text = self.scan_id_edit.text().strip()
        return not text or text == self._auto_scan_id

    def build_argv(self) -> list[str]:
        """The ``mrsi-segment --segment-only`` command line these controls describe.

        The tab drives the same CLI the terminal does, so a run is reproducible
        from what is written down — there is no second code path. This is the
        overall segmentation only (FastSurfer on the T1); projection onto each MRSI
        grid is Panel 2's job. The scan id is the BASE (series-less) one so the one
        labelled volume is shared by every series — a suffixed id would give each
        series its own FastSurfer cache.
        """
        argv = ["--data-dir", self.data_dir_edit.text().strip(), "--segment-only"]
        root = self.output_root()
        if root:
            argv += ["--out-dir", str(root)]
        if self.scan_id_edit.text().strip():
            argv += ["--scan-id", self.scan_id_edit.text().strip()]
        if self.fastsurfer_edit.text().strip():
            argv += ["--fastsurfer", self.fastsurfer_edit.text().strip()]
        argv += ["--device", self.device_combo.currentText()]
        if self.threads_spin.value():
            argv += ["--threads", str(self.threads_spin.value())]
        if self.resegment_check.isChecked():
            argv.append("--resegment")
        return argv

    # --- run -------------------------------------------------------------

    def run(self) -> None:
        if not self.data_dir_edit.text().strip():
            self.status.setText("Choose a study directory first.")
            return
        if self.output_root() is None:
            self.status.setText(
                "No output root yet — choose a study on the Recon tab first."
            )
            return
        if self._thread is not None:
            return  # already running; the button is disabled, but be certain

        # A supplied labelled volume IS the study segmentation — there is nothing
        # for FastSurfer to do. Panel 2 projects it per series; just confirm it.
        if self.labels_edit.text().strip():
            ok = self.labels_path() is not None
            self.status.setText(
                "Using the supplied labelled volume — run Panel 2 to fit."
                if ok else "Labelled volume not found.")
            self.progress.setValue(100 if ok else 0)
            self.run_finished.emit(0 if ok else 1)
            return

        self.log.setPlainText("Running…")
        self.progress.setValue(0)
        self.status.setText("segmenting — a few minutes on CPU…")
        self.run_btn.setEnabled(False)

        # Minutes long on a first run, so it runs off the GUI thread: a frozen
        # window is indistinguishable from a hung one.
        self._thread = QThread(self)
        self._worker = _SegmentWorker(self.build_argv())
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._thread.start()

    def _on_progress(self, percent: int, stage: str) -> None:
        self.progress.setValue(percent)
        self.status.setText(stage)

    def _on_finished(self, code: int, log: str, error: str) -> None:
        self._thread.quit()
        self._thread.wait()
        self._thread.deleteLater()
        self._thread = None
        self._worker = None

        self.run_btn.setEnabled(True)
        if log:
            self.log.setPlainText(log)
            self.log.verticalScrollBar().setValue(0)
        if error:
            self.status.setText(f"Error: {error}")
            self.run_finished.emit(code)
            QMessageBox.warning(self, "Segmentation error", error)
            return
        self.progress.setValue(100 if code == 0 else self.progress.value())
        self.status.setText("Done." if code == 0 else f"Failed (exit {code}).")
        self.run_finished.emit(code)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Refresh the output root: it is owned by the Recon tab and may have moved."""
        super().showEvent(event)
        self._sync_enabled()


def _row(edit: QLineEdit, button: QPushButton) -> QWidget:
    """A line edit with a Browse button beside it."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(edit, stretch=1)
    layout.addWidget(button)
    return row


class _PathLabel(QLabel):
    """A label for a path: elided in the middle, the full text in the tooltip.

    A plain QLabel's minimum width is its whole text, so one deep path would
    set the width of the entire window. This one asks for a fixed modest width
    and draws as much of the path as fits, keeping both ends readable.
    """

    _HINT_CHARS = 40

    def __init__(self, text: str = "", note: str = "") -> None:
        super().__init__()
        self._note = note
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt naming
        super().setText(text)
        self.setToolTip("\n\n".join(t for t in (text, self._note) if t))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(self.fontMetrics().horizontalAdvance("…") * 4,
                     super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        fm = self.fontMetrics()
        width = min(fm.horizontalAdvance(self.text()),
                    fm.averageCharWidth() * self._HINT_CHARS)
        return QSize(width, super().sizeHint().height())

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        rect = self.contentsRect()
        elided = self.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideMiddle, rect.width())
        painter = QPainter(self)
        painter.drawText(rect, int(self.alignment()), elided)


class _SegmentWorker(QObject):
    """Runs :func:`mrsi_pipeline.cli.segment.main` on a worker thread."""

    progress = Signal(int, str)  # percent, stage
    finished = Signal(int, str, str)  # exit code, log text, error text

    def __init__(self, argv: list[str]) -> None:
        super().__init__()
        self._argv = argv

    def run(self) -> None:
        import contextlib
        import io

        from ..cli import segment

        out, err = io.StringIO(), io.StringIO()
        code, error = 0, ""
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = segment.main(self._argv, progress=self._report)
        except SystemExit as exc:  # argparse and the CLI's own error paths
            code, error = 2, str(exc) or "segmentation exited early"
        except Exception as exc:  # surface it rather than killing the window
            code, error = 1, f"{type(exc).__name__}: {exc}"
        text = (err.getvalue() + "\n" + out.getvalue()).strip()
        self.finished.emit(int(code or 0), text, error)

    def _report(self, fraction: float, stage: str) -> None:
        self.progress.emit(int(round(100 * fraction)), stage)
