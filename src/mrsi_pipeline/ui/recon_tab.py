"""Recon tab: reconstruct and fit a study from its P-file, without an LCModel CSV.

The controls here change the numbers, so every one of them round-trips through
the config and is recorded in the run's manifest — two studies processed months
apart are only comparable if their recon settings are known
(``docs/recon-plan.md`` §3.8).

Defaults follow what was measured on `testcsi53`, not convention:

* **Fermi on, 90/10.** Improves per-voxel fits (NAA 7 -> 6 %SD). §3.4 set it off
  because of a 3.7x cost in independent samples, but that was the MATLAB's
  25%-diameter filter; a mild one costs 1.24x alone and ~1.05x with ECC on.
* **Post-zerofill ECC on, linear.** Roughly doubles the independent-sample count
  (N_eff 9x9: 21.3 -> 49.8) at no lineshape cost — it is phase-only. Switch it
  **off** to run the §3.11 bias study, which has not been done.
* **Acquired-grid ECC off** — measured inert on both available studies.
* **Prewhitening off** — loses SNR with Fermi on; see :mod:`~mrsi_pipeline.recon.prewhiten`.

Off-by-default options are shown disabled-looking rather than hidden, so the
choice is visible rather than implicit.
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
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

#: SAGE's convention: diameter at the 50% point, transition the 90%->10% width.
DEFAULT_FERMI_DIAMETER = 90.0
DEFAULT_FERMI_TRANSITION = 10.0


class ReconTab(QWidget):
    """P-file -> recon -> LCModel fits -> study CSV -> ROI results."""

    def __init__(self) -> None:
        super().__init__()
        self.result = None
        self._build_ui()

    # --- construction ----------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.addWidget(self._inputs_box())
        root.addWidget(self._recon_box())
        root.addWidget(self._fit_box())

        actions = QHBoxLayout()
        self.run_btn = QPushButton("Reconstruct && fit")
        self.run_btn.clicked.connect(self.run)
        self.status = QLabel("")
        actions.addWidget(self.run_btn)
        actions.addWidget(self.status, stretch=1)
        root.addLayout(actions)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText(
            "Recon progress, QC and the per-ROI summary appear here."
        )
        root.addWidget(self.log, stretch=1)

    def _inputs_box(self) -> QGroupBox:
        box = QGroupBox("Inputs")
        form = QFormLayout(box)

        self.data_dir_edit = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(self.data_dir_edit, stretch=1)
        row_layout.addWidget(browse)
        form.addRow("Data directory", row)

        self.scan_id_edit = QLineEdit()
        self.scan_id_edit.setPlaceholderText("auto-detected from the study files")
        form.addRow("Scan id", self.scan_id_edit)

        self.out_dir_edit = QLineEdit()
        self.out_dir_edit.setPlaceholderText("defaults to a GUI_out sibling")
        form.addRow("Output root", self.out_dir_edit)

        self.pfile_label = QLabel("—")
        form.addRow("P-file", self.pfile_label)
        self.data_dir_edit.textChanged.connect(self._discover)
        return box

    def _recon_box(self) -> QGroupBox:
        box = QGroupBox("Recon")
        form = QFormLayout(box)

        self.fermi_check = QCheckBox("Fermi k-space filter")
        self.fermi_check.setChecked(True)
        self.fermi_check.setToolTip(
            "On by default. Improves per-voxel fits (NAA 7 -> 6 %SD). At 90/10 it "
            "costs 1.24x in independent samples alone, ~1.05x with post-ZF ECC on."
        )
        form.addRow(self.fermi_check)

        self.fermi_diameter = self._spin(DEFAULT_FERMI_DIAMETER, 10.0, 100.0, 5.0)
        self.fermi_diameter.setToolTip(
            "SAGE convention: diameter as % of the acquired matrix, at the 50% "
            "point. Lower is more aggressive."
        )
        form.addRow("  diameter (%)", self.fermi_diameter)

        self.fermi_transition = self._spin(DEFAULT_FERMI_TRANSITION, 1.0, 50.0, 1.0)
        self.fermi_transition.setToolTip(
            "SAGE convention: transition width as % of the matrix, measured "
            "between the 90% and 10% points."
        )
        form.addRow("  transition (%)", self.fermi_transition)

        self.fermi_legacy = QCheckBox("legacy (as-written MATLAB) form")
        self.fermi_legacy.setToolTip(
            "The MATLAB divides by kt outside the exponential — a bug, but the "
            "one every prior study was reconned with. For reproduction only."
        )
        form.addRow("", self.fermi_legacy)

        self.ecc_zf_check = QCheckBox("Eddy-current correction after zero-filling")
        self.ecc_zf_check.setChecked(True)
        self.ecc_zf_check.setToolTip(
            "On by default: roughly doubles the independent-sample count "
            "(N_eff 9x9 21.3 -> 49.8) at no lineshape cost. Uncheck to run the "
            "bias study — it changes ROI averages, not per-voxel fits."
        )
        form.addRow(self.ecc_zf_check)

        self.ecc_extrapolation = QComboBox()
        self.ecc_extrapolation.addItems(["linear", "hold", "none"])
        self.ecc_extrapolation.setToolTip(
            "Phase treatment once residual water has decayed. 'linear' continues "
            "at the measured frequency offset and is decisively best against the "
            "SAGE reference; 'hold' freezes it and suppresses the effect."
        )
        form.addRow("  extrapolation", self.ecc_extrapolation)

        self.ecc_check = QCheckBox("ECC on the acquired grid (before zero-fill)")
        self.ecc_check.setToolTip(
            "The physical correction. Measured inert on both available studies, "
            "so off by default — worth enabling where eddy currents are worse."
        )
        form.addRow(self.ecc_check)

        self.prewhiten_check = QCheckBox("Prewhitened coil combination")
        self.prewhiten_check.setToolTip(
            "Roemer combination using the measured noise covariance. Loses SNR "
            "with Fermi on (23.5 vs 31.3); helps only on the unapodised path."
        )
        form.addRow(self.prewhiten_check)

        self.fermi_check.toggled.connect(self._sync_enabled)
        self.ecc_zf_check.toggled.connect(self._sync_enabled)
        self._sync_enabled()
        return box

    def _fit_box(self) -> QGroupBox:
        box = QGroupBox("Fitting")
        form = QFormLayout(box)

        self.basis_edit = QLineEdit()
        self.basis_edit.setPlaceholderText("default TE30 sLASER basis")
        form.addRow("Basis", self.basis_edit)

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 16)
        self.workers_spin.setValue(6)
        self.workers_spin.setToolTip(
            "Concurrent LCModel fits. Each runs in its own scratch directory, so "
            "results do not depend on this."
        )
        form.addRow("Workers", self.workers_spin)

        self.reuse_check = QCheckBox("Reuse fits already on disk")
        self.reuse_check.setChecked(True)
        self.reuse_check.setToolTip(
            "Skip sub-voxels already fitted — makes a re-run after a gate change "
            "or an interruption take seconds instead of minutes."
        )
        form.addRow(self.reuse_check)
        return box

    @staticmethod
    def _spin(value, lo, hi, step) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(1)
        s.setValue(value)
        return s

    def _sync_enabled(self) -> None:
        """Grey out settings that belong to an unchecked option."""
        for w in (self.fermi_diameter, self.fermi_transition, self.fermi_legacy):
            w.setEnabled(self.fermi_check.isChecked())
        self.ecc_extrapolation.setEnabled(self.ecc_zf_check.isChecked())

    # --- inputs ----------------------------------------------------------

    def _browse(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Study directory")
        if path:
            self.data_dir_edit.setText(path)

    def _discover(self) -> None:
        from ..io.config import detect_scan_id, discover_pfile

        data_dir = Path(self.data_dir_edit.text().strip() or ".")
        pfile = discover_pfile(data_dir) if data_dir.is_dir() else None
        self.pfile_label.setText(pfile.name if pfile else "— none found —")
        if pfile and not self.scan_id_edit.text().strip():
            self.scan_id_edit.setText(detect_scan_id(data_dir) or "")

    def settings(self) -> dict:
        """Current recon settings, flat — the form the manifest records."""
        return {
            "fermi": self.fermi_check.isChecked(),
            "fermi_diameter": self.fermi_diameter.value(),
            "fermi_transition": self.fermi_transition.value(),
            "fermi_legacy": self.fermi_legacy.isChecked(),
            "ecc_zf": self.ecc_zf_check.isChecked(),
            "ecc": self.ecc_check.isChecked(),
            "ecc_extrapolation": self.ecc_extrapolation.currentText(),
            "prewhiten": self.prewhiten_check.isChecked(),
            "workers": self.workers_spin.value(),
            "reuse": self.reuse_check.isChecked(),
        }

    def apply_settings(self, values: dict) -> None:
        """Populate the controls from a flat settings dict."""
        mapping = {
            "fermi": self.fermi_check, "fermi_legacy": self.fermi_legacy,
            "ecc_zf": self.ecc_zf_check, "ecc": self.ecc_check,
            "prewhiten": self.prewhiten_check, "reuse": self.reuse_check,
        }
        for key, widget in mapping.items():
            if key in values:
                widget.setChecked(bool(values[key]))
        for key, widget in (("fermi_diameter", self.fermi_diameter),
                            ("fermi_transition", self.fermi_transition)):
            if key in values:
                widget.setValue(float(values[key]))
        if "workers" in values:
            self.workers_spin.setValue(int(values["workers"]))
        if values.get("ecc_extrapolation"):
            self.ecc_extrapolation.setCurrentText(values["ecc_extrapolation"])
        self._sync_enabled()

    # --- run -------------------------------------------------------------

    def run(self) -> None:
        from ..recon.cli import main as recon_main

        data_dir = self.data_dir_edit.text().strip()
        if not data_dir:
            self.status.setText("Choose a study directory first.")
            return

        argv = ["--data-dir", data_dir]
        if self.out_dir_edit.text().strip():
            argv += ["--out-dir", self.out_dir_edit.text().strip()]
        if self.scan_id_edit.text().strip():
            argv += ["--scan-id", self.scan_id_edit.text().strip()]
        if self.basis_edit.text().strip():
            argv += ["--basis", self.basis_edit.text().strip()]

        settings = self.settings()
        if not settings["fermi"]:
            argv.append("--no-fermi")
        else:
            argv += ["--fermi-diameter", str(settings["fermi_diameter"]),
                     "--fermi-transition", str(settings["fermi_transition"])]
            if settings["fermi_legacy"]:
                argv.append("--fermi-legacy")
        if not settings["ecc_zf"]:
            argv.append("--no-ecc-zf")
        if settings["ecc"]:
            argv.append("--ecc")
        if settings["prewhiten"]:
            argv.append("--prewhiten")
        argv += ["--ecc-extrapolation", settings["ecc_extrapolation"],
                 "--workers", str(settings["workers"])]
        if settings["reuse"]:
            argv.append("--reuse")

        self.log.setPlainText("Running… fitting 81 sub-voxels takes about a minute.")
        self.status.setText("Running…")
        self.run_btn.setEnabled(False)
        try:
            code = self._run_capturing(recon_main, argv)
        except Exception as exc:  # surface without killing the UI
            self.status.setText(f"Error: {exc}")
            QMessageBox.warning(self, "Recon error", str(exc))
            return
        finally:
            self.run_btn.setEnabled(True)
        self.status.setText("Done." if code == 0 else f"Failed (exit {code}).")

    def _run_capturing(self, entry, argv: list[str]) -> int:
        """Run the CLI, mirroring its output into the log pane."""
        import contextlib
        import io

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = entry(argv)
        self.log.setPlainText((err.getvalue() + "\n" + out.getvalue()).strip())
        self.log.verticalScrollBar().setValue(0)
        return int(code or 0)
