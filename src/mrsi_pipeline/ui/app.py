"""PySide6 GUI over the shared pipeline core.

The UI holds no analysis logic: it collects inputs (data dir, scan id, metabolite
set, gate thresholds), calls :func:`mrsi_pipeline.pipeline.run_pipeline`, and
renders the resulting per-ROI table.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

try:
    import PySide6  # noqa: F401
except ImportError as exc:  # pragma: no cover - depends on install extras
    raise ImportError(
        "The GUI needs the 'gui' extra (PySide6), which is not installed.\n"
        "Install it with:  uv sync --extra gui --extra imaging\n"
        "The command-line tools (mrsi-pipeline, mrsi-figures) work without it."
    ) from exc

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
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
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..io.config import DENOMINATOR, Gates, PipelineConfig
from ..io.config_file import dump_config_toml, load_config_file
from ..pipeline import PipelineResult, run_pipeline
from ..reporting.writer import decimals_for, write_results


#: What the recon names the study CSV it writes. The Results page consumes that
#: file by name rather than searching for "any CSV with a Col , Row header" the
#: way ``from_scan_dir`` does: a P-file is required in any case, so the fits come
#: from the Recon tab, and a stray CSV in the study folder must not silently
#: become the input. ``mrsi-pipeline`` keeps the general search for legacy work.
STUDY_CSV_SUFFIX = "_r_subcort.csv"


class MainWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        from .. import APP_NAME
        self.setWindowTitle(f"{APP_NAME} — Results")
        self.result: PipelineResult | None = None
        self._suspend_rerun = False
        #: Set by the Recon tab when a run finishes; until then the page looks
        #: for a CSV a previous run left on disk.
        self.csv_path: Path | None = None
        #: The P-file for the series being analysed, from the Recon tab.
        self.pfile_getter = None
        #: Supplied by AppWindow — where the Recon tab writes its output.
        self.output_root_getter = None
        self._build_ui()

    # --- construction -----------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        # Inputs
        in_box = QGroupBox("Inputs")
        in_form = QFormLayout(in_box)
        in_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.data_dir_edit = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_data_dir)
        dir_row = QHBoxLayout()
        dir_row.addWidget(self.data_dir_edit)
        dir_row.addWidget(browse)
        dir_row_w = QWidget()
        dir_row_w.setLayout(dir_row)
        in_form.addRow("Data directory", dir_row_w)
        self.scan_id_edit = QLineEdit()
        in_form.addRow("Scan id", self.scan_id_edit)
        # Which fitted MRSI to show, when a study holds several. Populated from
        # the completed CSVs under the output root; hidden for a single fit.
        self.fit_combo = QComboBox()
        self.fit_combo.setToolTip(
            "The MRSI acquisitions that have been fitted. Choosing one shows its "
            "results; the list fills as Panel 2 finishes each.")
        self.fit_combo.activated.connect(self._on_fit_chosen)
        self._fit_row_label = QLabel("Completed fit")
        in_form.addRow(self._fit_row_label, self.fit_combo)
        self.fit_combo.setVisible(False)
        self._fit_row_label.setVisible(False)
        root.addWidget(in_box)

        # Metabolite set (radio buttons)
        set_box = QGroupBox("Metabolite set")
        set_layout = QHBoxLayout(set_box)
        self.metab_group = QButtonGroup(self)
        self.radio_core = QRadioButton("Core")
        self.radio_alt = QRadioButton("Alt")
        self.radio_all = QRadioButton("All")
        self.radio_core.setChecked(True)
        for rb in (self.radio_core, self.radio_alt, self.radio_all):
            self.metab_group.addButton(rb)
            set_layout.addWidget(rb)
        self.alt_edit = QLineEdit()
        self.alt_edit.setPlaceholderText(
            "comma-separated, case-insensitive (Alt only), e.g. Lac, NAA+NAAG"
        )
        set_layout.addWidget(self.alt_edit)
        root.addWidget(set_box)

        # Gates
        gate_box = QGroupBox("Gates")
        gate_form = QFormLayout(gate_box)
        self.tissue_spin = self._spin(0.1, 0.0, 1.0, 0.05)
        # 0 == off, and off is the default: this gate selects on the value
        # rather than the quality (see io.config.Gates).
        self.metab_crlb_spin = self._spin(0.0, 0.0, 999.0, 1.0)
        self.metab_crlb_spin.setSpecialValueText("off")
        self.metab_crlb_spin.setToolTip(
            "CRLB limit on the metabolite under study. Off by default — it "
            "keeps sub-voxels whose value happened to fit large, since "
            "%SD = SD/value. Measured selection: kept sub-voxels average "
            "94-205% higher than rejected ones. Set a number to reproduce "
            "prior work."
        )
        self.denom_crlb_spin = self._spin(10.0, 0.0, 999.0, 1.0)
        self.gm_gate_check = QCheckBox("Enable gm/(gm+wm) gate")
        self.gm_min_spin = self._spin(0.5, 0.0, 1.0, 0.05)
        gate_form.addRow("tissue% >", self.tissue_spin)
        gate_form.addRow("metab %SD <", self.metab_crlb_spin)
        gate_form.addRow("Cre+PCr %SD <", self.denom_crlb_spin)
        gate_form.addRow(self.gm_gate_check)
        gate_form.addRow("gm/(gm+wm) >", self.gm_min_spin)
        # Judges FITTED spectra (regional sums, single voxels) by FWHM and S/N;
        # applied by mrsi-recon / mrsi-svs, so it reaches the Recon tab's argv.
        from ..io.config import QUALITY_PRESETS
        c, sc = QUALITY_PRESETS["cortical"], QUALITY_PRESETS["subcortical"]
        self.quality_gate_combo = QComboBox()
        for text, mode in (("Auto (from acquisition)", "auto"), ("Cortical", "cortical"),
                           ("Subcortical", "subcortical"), ("Off", "off")):
            self.quality_gate_combo.addItem(text, mode)
        self.quality_gate_combo.setToolTip(
            f"Flag (never blank) a fitted spectrum (regional sum or single voxel) "
            f"that is too broad or too noisy: its values are kept and marked in the "
            f"quality_pass / quality_note columns. Cortical: FWHM >= {c[0]:g} ppm or "
            f"S/N < {c[1]:g}. Subcortical: FWHM >= {sc[0]:g} ppm or S/N < {sc[1]:g}. "
            f"Auto reads the class from each acquisition's series description "
            f"(unrecognised -> subcortical).")
        self._quality_overrides: dict = {}   # max_fwhm / min_snr from a config file
        gate_form.addRow("fitted-spectrum gate", self.quality_gate_combo)
        # Not a gate: a recon property, but it belongs beside the numbers it scales.
        self.interp_spin = self._spin(0.0, 0.0, 16.0, 0.1)
        self.interp_spin.setSpecialValueText("unknown")
        self.interp_spin.setToolTip(
            "Recon sub-voxels per acquired voxel, per axis (zerofill ÷ matrix — "
            "32/16 = 2.0, 32/14 ≈ 2.286). Needed for snr_roi_effective. Left "
            "'unknown', it is auto-derived from the study's pfile when one is "
            "present; with no pfile that column stays blank rather than assuming √N."
        )
        gate_form.addRow("interp factor", self.interp_spin)
        root.addWidget(gate_box)

        # Actions
        actions = QHBoxLayout()
        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self.run)
        self.export_btn = QPushButton("Export…")
        self.export_btn.clicked.connect(self._export)
        self.export_btn.setEnabled(False)
        self.load_cfg_btn = QPushButton("Load config…")
        self.load_cfg_btn.clicked.connect(self._load_config)
        self.save_cfg_btn = QPushButton("Save config…")
        self.save_cfg_btn.clicked.connect(self._save_config)
        self.status = QLabel("")
        actions.addWidget(self.run_btn)
        actions.addWidget(self.export_btn)
        actions.addWidget(self.load_cfg_btn)
        actions.addWidget(self.save_cfg_btn)
        actions.addWidget(self.status, stretch=1)
        root.addLayout(actions)

        # Results, and the per-sub-voxel gate report that explains them. The
        # ROI table says a structure lost 18 of 22 sub-voxels; the second tab
        # says which 18, and to which gate.
        from PySide6.QtWidgets import QTabWidget

        self.table = QTableWidget(0, 0)
        self.gate_table = QTableWidget(0, 0)
        self.gate_table.setSortingEnabled(True)
        self.result_tabs = QTabWidget()
        self.result_tabs.addTab(self.table, "ROI results")
        self.result_tabs.addTab(self.gate_table, "Sub-voxel gates")
        root.addWidget(self.result_tabs, stretch=1)

        # Re-run automatically when selection/gates change after a first run.
        for rb in (self.radio_core, self.radio_alt, self.radio_all):
            rb.toggled.connect(self._maybe_rerun)
        for spin in (self.tissue_spin, self.metab_crlb_spin, self.denom_crlb_spin,
                     self.gm_min_spin, self.interp_spin):
            spin.valueChanged.connect(self._maybe_rerun)
        self.gm_gate_check.toggled.connect(self._maybe_rerun)

    @staticmethod
    def _spin(value, lo, hi, step) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(3)
        s.setValue(value)
        return s

    # --- input helpers ----------------------------------------------------

    def selected_metabolite_set(self) -> str:
        if self.radio_all.isChecked():
            return "all"
        if self.radio_alt.isChecked():
            return "alt"
        return "core"

    def current_gates(self) -> Gates:
        return Gates(
            tissue_threshold=self.tissue_spin.value(),
            metab_crlb_limit=self.metab_crlb_spin.value() or None,
            denom_crlb_limit=self.denom_crlb_spin.value(),
            gm_gate_enabled=self.gm_gate_check.isChecked(),
            gm_min=self.gm_min_spin.value(),
            quality_gate=self.quality_gate_combo.currentData(),
            max_fwhm_ppm=self._quality_overrides.get("max_fwhm"),
            min_snr=self._quality_overrides.get("min_snr"),
        )

    def current_interp_factor(self) -> float | None:
        """The interpolation factor, or ``None`` when left at 'unknown' (0)."""
        value = self.interp_spin.value()
        return value if value > 0 else None

    def current_config_dict(self) -> dict:
        """Gather the current UI settings into config-file (flat) form."""
        d: dict = {
            "data_dir": self.data_dir_edit.text().strip(),
            "scan_id": self.scan_id_edit.text().strip(),
            "metabolite_set": self.selected_metabolite_set(),
            "tissue_threshold": self.tissue_spin.value(),
            "metab_crlb": self.metab_crlb_spin.value(),
            "denom_crlb": self.denom_crlb_spin.value(),
            "gm_gate": self.gm_gate_check.isChecked(),
            "gm_min": self.gm_min_spin.value(),
            "quality_gate": self.quality_gate_combo.currentData(),
            **self._quality_overrides,
        }
        alt = [m.strip() for m in self.alt_edit.text().split(",") if m.strip()]
        if alt:
            d["alt_metabolites"] = alt
        interp = self.current_interp_factor()
        if interp is not None:
            d["interp_factor"] = interp
        return d

    def apply_config_dict(self, d: dict) -> None:
        """Populate the UI controls from a config-file (flat) dict.

        Keys the GUI has no control for (e.g. structures, out) are ignored.
        """
        self._suspend_rerun = True
        try:
            if "data_dir" in d:
                self.data_dir_edit.setText(str(d["data_dir"]))
            if "scan_id" in d:
                self.scan_id_edit.setText(str(d["scan_id"]))
            radios = {
                "core": self.radio_core,
                "alt": self.radio_alt,
                "all": self.radio_all,
            }
            if d.get("metabolite_set") in radios:
                radios[d["metabolite_set"]].setChecked(True)
            if "alt_metabolites" in d:
                self.alt_edit.setText(", ".join(d["alt_metabolites"]))
            for key, spin in (
                ("tissue_threshold", self.tissue_spin),
                ("metab_crlb", self.metab_crlb_spin),
                ("denom_crlb", self.denom_crlb_spin),
                ("gm_min", self.gm_min_spin),
                ("interp_factor", self.interp_spin),
            ):
                if key in d:
                    spin.setValue(float(d[key]))
            if "gm_gate" in d:
                self.gm_gate_check.setChecked(bool(d["gm_gate"]))
            if "quality_gate" in d:
                i = self.quality_gate_combo.findData(str(d["quality_gate"]))
                if i < 0:
                    raise ValueError(f"unknown quality_gate {d['quality_gate']!r}")
                self.quality_gate_combo.setCurrentIndex(i)
            self._quality_overrides = {k: float(d[k]) for k in ("max_fwhm", "min_snr")
                                       if k in d}
        finally:
            self._suspend_rerun = False

    def recon_csv(self) -> Path | None:
        """The study CSV the recon produced, or ``None`` if it has not run.

        Checked in order: the path the Recon tab handed over this session, then
        the conventional name in its output root, then beside the study. Only
        that one name — see :data:`STUDY_CSV_SUFFIX`.
        """
        if self.csv_path and Path(self.csv_path).exists():
            return Path(self.csv_path)

        scan_id = self.scan_id_edit.text().strip()
        data_dir = self.data_dir_edit.text().strip()
        if not scan_id:
            return None

        roots = []
        if self.output_root_getter:
            root = self.output_root_getter()
            if root:
                roots.append(Path(root).expanduser())
        if data_dir:
            roots.append(Path(data_dir).expanduser())
        for root in roots:
            candidate = root / f"{scan_id}{STUDY_CSV_SUFFIX}"
            if candidate.exists():
                return candidate
        return None

    def build_config(self) -> PipelineConfig:
        csv_path = self.recon_csv()
        if csv_path is None:
            raise FileNotFoundError(
                "no fits for this study yet — run the Recon tab first"
            )
        alt = [m.strip() for m in self.alt_edit.text().split(",") if m.strip()]
        from ..io.sources import manifest_zerofill

        return PipelineConfig.from_recon(
            self.data_dir_edit.text().strip(),
            self.scan_id_edit.text().strip(),
            csv_path,
            # ⚠️ The P-file of the SELECTED fit. Discovery would return the
            # lowest-numbered one, and the grid cross-check would then compare
            # this CSV against another series' geometry.
            pfile_path=self.fit_pfile(),
            # ...on the grid that fit was made on (its manifest), not today's default.
            zerofill=manifest_zerofill(Path(csv_path).parent,
                                       self.scan_id_edit.text().strip()),
            # Locally generated regions sit beside the CSV the recon wrote.
            generated_dir=Path(csv_path).parent,
            metabolite_set=self.selected_metabolite_set(),
            alt_metabolites=alt,
            gates=self.current_gates(),
            interp_factor=self.current_interp_factor(),
        )

    def fit_pfile(self) -> Path | None:
        """The P-file the shown fit was made from: its interpolation factor and
        grid shape come from it.

        ⚠️ This used to be the Recon tab's ``current_pfile()``, which (a) searched
        the RAW study folder for an unzipped ``*pfile.7`` -- a Flywheel download
        holds only zips, so every Flywheel study got none and showed no
        weighted_se, n_independent or snr_roi_effective -- and (b) returned the
        Recon tab's first ticked series, not the fit on this page. Now the study
        is staged as the recon stages it, and the fit's own P-file is picked: the
        one its recon manifest records, else the acquisition its scan id names,
        else the study's only MRSI. The Recon tab's choice is the last resort.
        """
        fallback = self.pfile_getter() if self.pfile_getter else None
        data_dir = self.data_dir_edit.text().strip()
        scan_id = self.scan_id_edit.text().strip()
        if not data_dir or not Path(data_dir).expanduser().is_dir():
            return fallback
        try:
            from ..io.sources import (_manifest_acquisition, resolve_data_dir,
                                      staged_mrsi_pfiles)

            _study, staged, _ = resolve_data_dir(data_dir)
            pairs = staged_mrsi_pfiles(staged)
        except Exception:
            return fallback
        root = self.output_root_getter() if self.output_root_getter else None
        recorded = _manifest_acquisition(Path(root), scan_id) if root and scan_id else None
        if recorded:
            for _ident, p in pairs:
                if (p.parent.name, p.name) == recorded:
                    return p
        for ident, p in pairs:
            if scan_id.endswith(f"_{ident}"):
                return p
        if len(pairs) == 1:
            return pairs[0][1]
        return fallback

    # --- actions ----------------------------------------------------------

    def set_inputs(self, data_dir: str | Path, scan_id: str) -> None:
        """Programmatic input setter (used by tests)."""
        self.data_dir_edit.setText(str(data_dir))
        self.scan_id_edit.setText(scan_id)

    def refresh_fits(self) -> None:
        """Repopulate the completed-fit picker from the output tree, for THIS study.

        The output root is shared across studies, so the list is restricted to the
        current study's fits (``base`` / ``base_<ident>``). Shown only when the
        study has more than one fit. If the current scan id names no CSV (e.g. the
        base after a multi-run), the first fit is selected so Results can open one.
        """
        from pathlib import Path

        root = self.output_root_getter() if self.output_root_getter else None
        from ..io.config import completed_fits
        from ..io.sources import base_scan_id

        data_dir = self.data_dir_edit.text().strip()
        base = base_scan_id(data_dir) if data_dir else None
        fits = completed_fits(root, base=base) if root else []
        current = self.scan_id_edit.text().strip()
        self.fit_combo.blockSignals(True)
        self.fit_combo.clear()
        self.fit_combo.addItems(fits)
        if current in fits:
            self.fit_combo.setCurrentText(current)
        else:
            # A handed-over CSV from THIS study's run is kept (recon_csv prefers
            # csv_path); one left over from ANOTHER study — its scan id not among
            # this study's fits — is stale and dropped, and the first real fit is
            # opened so the page is not stuck beside a full picker.
            csv_id = None
            if self.csv_path and str(self.csv_path).endswith(STUDY_CSV_SUFFIX):
                csv_id = Path(self.csv_path).name[: -len(STUDY_CSV_SUFFIX)]
            if csv_id and csv_id in fits:
                self.fit_combo.setCurrentText(csv_id)
            else:
                self.csv_path = None
                if fits:
                    self.fit_combo.setCurrentIndex(0)
                    self.scan_id_edit.setText(fits[0])
        self.fit_combo.blockSignals(False)
        several = len(fits) > 1
        self.fit_combo.setVisible(several)
        self._fit_row_label.setVisible(several)

    def _on_fit_chosen(self, index: int) -> None:
        scan_id = self.fit_combo.itemText(index)
        if not scan_id:
            return
        # The scan id drives the CSV lookup, so hand control back to it (a stale
        # csv_path override from the recon would otherwise win).
        self.csv_path = None
        self.scan_id_edit.setText(scan_id)
        if self.result is not None:
            self.run()

    def run(self) -> None:
        if not self.data_dir_edit.text().strip() or not self.scan_id_edit.text().strip():
            self.status.setText("Set a data directory and scan id first.")
            return
        if self.recon_csv() is None:
            # Not an error: it is simply the previous step in the flow. A study
            # holding only a P-file, a T1 and a phase map is the normal starting
            # point, and used to open on "no LCModel CSV found in …".
            self.result = None
            self.export_btn.setEnabled(False)
            self.status.setText("No fits yet — run the Recon tab first.")
            return
        try:
            self.result = run_pipeline(self.build_config())
        except Exception as exc:  # surface errors without crashing the UI
            self.result = None
            self.export_btn.setEnabled(False)
            self.status.setText(f"Error: {exc}")
            if self.isVisible():
                QMessageBox.warning(self, "Pipeline error", str(exc))
            return
        self._populate_table(self.result)
        self._populate_gate_table(self.result)
        self.export_btn.setEnabled(True)
        note = (
            f"{len(self.result.metabolites)} metabolites × "
            f"{len(self.result.segmentation.structures)} structures"
        )
        if self.result.interp_factor_source == "pfile":
            # Reflect the auto-derived value in the still-'unknown' control, so the
            # user sees what fed snr_roi_effective without it looking hand-entered.
            note += f"  ·  interp {self.result.interp_factor:.4g} (auto from pfile)"
        self.status.setText(note)

    def _maybe_rerun(self) -> None:
        if self._suspend_rerun:
            return
        if self.result is not None:
            self.run()

    def _populate_table(self, result: PipelineResult) -> None:
        df = result.results
        self.table.setColumnCount(len(df.columns))
        self.table.setHorizontalHeaderLabels(list(df.columns))
        self.table.setRowCount(len(df))
        for r, (_, row) in enumerate(df.iterrows()):
            for c, col in enumerate(df.columns):
                val = row[col]
                # Same precision the export uses, so screen and file agree —
                # including a blank (not 'nan') where a value is not measurable.
                if isinstance(val, float):
                    text = "" if math.isnan(val) else f"{val:.{decimals_for(col)}f}"
                else:
                    text = str(val)
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()

    def _populate_gate_table(self, result: PipelineResult) -> None:
        """The per-sub-voxel verdicts behind the ROI table."""
        from ..analysis.gate_report import voxel_gate_report
        from ..metabolites.table import metabolite_frame
        from ..reporting.writer import format_frame

        try:
            denom_sd = metabolite_frame(result.long, DENOMINATOR)["sd"]
            frame = format_frame(voxel_gate_report(
                result.long, result.segmentation, denom_sd, result.metabolites,
                self.current_gates(), result.grid, denominator=DENOMINATOR,
            ))
        except Exception:
            # A diagnostic view must never be the thing that fails a run.
            self.gate_table.setRowCount(0)
            return

        self.gate_table.setSortingEnabled(False)
        self.gate_table.setColumnCount(len(frame.columns))
        self.gate_table.setHorizontalHeaderLabels(list(frame.columns))
        self.gate_table.setRowCount(len(frame))
        for r, (_, row) in enumerate(frame.iterrows()):
            for c, col in enumerate(frame.columns):
                self.gate_table.setItem(r, c, QTableWidgetItem(str(row[col])))
        self.gate_table.resizeColumnsToContents()
        self.gate_table.setSortingEnabled(True)

    def _browse_data_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose data directory")
        if path:
            self.data_dir_edit.setText(path)

    def metabolite_label(self) -> str:
        """Short filename tag for the exported metabolites (e.g. 'core', 'NAA-Glu+Gln')."""
        chosen = self.selected_metabolite_set()
        if chosen == "alt":
            names = list(self.result.metabolites) if self.result is not None else [
                m.strip() for m in self.alt_edit.text().split(",") if m.strip()
            ]
            if names:
                return "-".join(n.replace("/", "_") for n in names)[:60]
        return chosen

    def _export(self) -> None:
        if self.result is None:
            return
        scan_id = self.scan_id_edit.text().strip()
        parts = [p for p in (scan_id, self.metabolite_label(), "results") if p]
        default_name = "_".join(parts) + ".csv"
        # Default into the folder the Figure-2 tab last exported into (so a study's
        # results and figures land together); otherwise the GUI_out default.
        getter = getattr(self, "default_export_dir_getter", None)
        base = getter() if callable(getter) else None
        if not base:
            root = self.output_root_getter() if getattr(self, "output_root_getter", None) else None
            if root:
                base = str(root)
            else:
                from .imaging_tab import default_gui_output_dir
                base = default_gui_output_dir(self.data_dir_edit.text().strip())
        Path(base).mkdir(parents=True, exist_ok=True)
        start = str(Path(base) / default_name)
        path, _ = QFileDialog.getSaveFileName(
            self, "Export results", start, "CSV (*.csv);;JSON (*.json)"
        )
        if path:
            write_results(self.result.results, path)
            self.status.setText(f"Wrote {path}")

    def load_config(self, path: str | Path) -> None:
        """Load a config file into the UI (used by the button and by tests)."""
        self.apply_config_dict(load_config_file(path))
        self.status.setText(f"Loaded {path}")

    def save_config(self, path: str | Path) -> None:
        """Write the current UI settings to a config file."""
        Path(path).write_text(dump_config_toml(self.current_config_dict()))
        self.status.setText(f"Saved {path}")

    def _load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load config", "", "TOML (*.toml);;All files (*)"
        )
        if not path:
            return
        try:
            self.load_config(path)
        except (ValueError, OSError) as exc:
            self.status.setText(f"Error: {exc}")
            if self.isVisible():
                QMessageBox.warning(self, "Invalid config", str(exc))

    def _save_config(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save config", "config.toml", "TOML (*.toml)"
        )
        if path:
            self.save_config(path)


class AppWindow(QWidget):
    """Top-level window: recon, anatomy, results and the Figure-2 panels."""

    def _browse_results(self) -> None:
        """Open the local web view of the output root (starting it if needed)."""
        try:
            import fastapi  # noqa: F401
            import uvicorn  # noqa: F401
        except ModuleNotFoundError:
            QMessageBox.information(
                self, "Browse results",
                "The browser view needs the 'web' extra. Start the app with\n"
                "  uv run --extra gui --extra imaging --extra web python -m mrsi_pipeline.ui.app\n"
                "or run in a terminal:\n  uv run --extra web mrsi-web --open")
            return
        from .. import workspaces as _ws
        w = self.workspace()
        text = self.recon.out_dir_edit.text().strip()
        # In Common a typed output folder is the tree to browse (as before workspaces);
        # in Scratch/Private the field holds the private tree, and Common is the default.
        common = (Path(text).expanduser() if (text and w.name == _ws.COMMON)
                  else Path.home() / "Desktop" / "GUI_output")
        try:
            # all three workspaces, opened on the active one
            url = self.web.open(common, private_root=_ws.LOCAL_PRIVATE_ROOT, workspace=w.name)
        except (FileNotFoundError, OSError) as exc:
            QMessageBox.warning(self, "Browse results", f"Could not start the web view:\n{exc}")
            return
        # the address stays in the header, a click away, if the browser did not come forward
        self.web_link.setText(f'<a href="{url}">{url}</a>')
        self.web_link.show()

    def workspace(self):
        """The active :class:`~mrsi_pipeline.workspaces.Workspace`."""
        return self._workspaces[max(0, self.workspace_combo.currentIndex())]

    def _on_workspace(self, _idx: int = 0) -> None:
        """Point every tab at the active workspace's output root and raw-data root."""
        from .. import workspaces as _ws
        w = self.workspace()
        if w.name != _ws.COMMON:
            _ws.ensure_private(_ws.LOCAL_PRIVATE_ROOT)
        # Common keeps the field empty: the built-in default (~/Desktop/GUI_output).
        self.recon.out_dir_edit.setText("" if w.name == _ws.COMMON else str(w.output_root))
        start = str(w.data_root) if w.data_root else ""
        for tab in (self.recon, self.anatomy, self.imaging):
            tab.browse_start = start
        colour = {"scratch": "#ffe3a3", "private": "#d9f0dd"}.get(w.name)
        self.workspace_combo.setStyleSheet(f"QComboBox {{ background: {colour}; }}" if colour else "")
        self._settings.setValue("workspace", w.name)

    def closeEvent(self, event) -> None:          # stop the local web server with the app
        self.web.stop()
        super().closeEvent(event)

    def __init__(self) -> None:
        super().__init__()
        from .. import APP_NAME, __version__

        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.setWindowIcon(app_icon())
        from PySide6.QtWidgets import QTabWidget

        from .imaging_tab import ImagingTab

        layout = QVBoxLayout(self)
        from .recon_tab import ReconTab
        from .segment_tab import SegmentTab

        self.recon = ReconTab()
        self.tabs = QTabWidget()
        self.anatomy = SegmentTab()
        #: ⚠️ ``self.segmentation`` is the **Results** page, and has been since
        #: before there was any segmenting here. Renaming it would touch every
        #: test; the tab that actually segments is ``self.anatomy``. Do not
        #: confuse the two — they are adjacent tabs with near-identical names.
        self.segmentation = MainWindow()
        self.imaging = ImagingTab()
        # 🔑 ANATOMY FIRST. This used to read Recon → Anatomy on the grounds
        # that the fits are the expensive part, but that is not the order the
        # work happens: the gates are tissue-based and the ROI join needs the
        # region files, so a recon run before segmenting fits everything, skips
        # the join, and has to be run AGAIN afterwards. The tab order was
        # teaching the round trip.
        self.tabs.addTab(self.anatomy, "1 · Anatomy")
        self.tabs.addTab(self.recon, "2 · Recon + fit")
        self.tabs.addTab(self.segmentation, "3 · Results")
        self.tabs.addTab(self.imaging, "4 · Figures")
        # 🔑 In the tab bar's corner, not only in the window title: a title bar
        # is not part of the widget, so it appears in neither a screenshot nor a
        # screen-shared window. The manual's figures are QWidget.grab()s, and
        # "which version is this picture of?" is exactly the question a stale
        # screenshot leaves unanswerable. Release 0.9.0 re-baselined every
        # fitted number, so it is also the question to ask of a result someone
        # is holding up.
        self.version_label = QLabel(__version__)
        self.version_label.setStyleSheet("color: #777; padding: 0 8px;")
        self.version_label.setToolTip(
            f"mrsi-lcmodel-pipeline {__version__}. Output trees record this in "
            f"the recon manifest as pipeline_version — check it before pooling "
            f"studies, because 0.9.0 re-baselined every fitted number.")
        # Workspace (workspaces.py): Common / Scratch / Private, beside the version
        # so a screenshot says which tree a picture came from.
        from PySide6.QtWidgets import QComboBox, QHBoxLayout
        from .. import workspaces as _ws
        self._workspaces = _ws.workspaces(Path.home() / "Desktop" / "MRS_data",
                                          Path.home() / "Desktop" / "GUI_output",
                                          _ws.LOCAL_PRIVATE_ROOT)
        self.workspace_combo = QComboBox()
        for w in self._workspaces:
            self.workspace_combo.addItem(w.label, w.name)
        self.workspace_combo.setToolTip(
            "Common: the shared raw data and agreed outputs (synced).\n"
            "Scratch: the shared raw data, written to your scratch outputs "
            f"({_ws.LOCAL_PRIVATE_ROOT}/scratch/GUI_output; never synced).\n"
            "Private: your own raw data and outputs "
            f"({_ws.LOCAL_PRIVATE_ROOT}/MRS_data, private/GUI_output).")
        corner = QWidget()
        row = QHBoxLayout(corner)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Workspace"))
        row.addWidget(self.workspace_combo)
        row.addWidget(self.version_label)
        self.tabs.setCornerWidget(corner)
        # The brand heads the window, for the same reason: a grab() should say
        # which software it is, not only which version.
        self.brand = BrandHeader()
        # Browse results: the same organised view as the server's web GUI, on
        # this machine's output root (collaborator feedback, 2026-09-29).
        self.web = WebLauncher(self)
        self.browse_button = QPushButton("Browse results")
        self.browse_button.setToolTip(
            "Open the output folder in your web browser: every study, its results "
            "tables (Core / Alternate / All metabolites), fit PDFs and figures. "
            "Starts a local SpectroSurfer web server; nothing leaves this machine.")
        self.browse_button.clicked.connect(self._browse_results)
        self.brand.layout().addWidget(self.browse_button)
        self.web_link = QLabel()
        self.web_link.setOpenExternalLinks(True)
        self.web_link.setToolTip("the local web view; click to open it again")
        self.web_link.hide()
        self.brand.layout().addWidget(self.web_link)
        layout.addWidget(self.brand)
        layout.addWidget(self.tabs)

        # Segmentation exports default into the folder the imaging tab last wrote
        # to, so a study's results and figures end up together.
        self.segmentation.default_export_dir_getter = lambda: self.imaging.last_export_dir

        # Both tabs share one study directory; keep them in sync and auto-fill the
        # scan id (segmentation) and exam number (imaging) from the chosen folder.
        self._syncing = False
        self.segmentation.data_dir_edit.textChanged.connect(
            lambda t: self._sync_dir(t, source="seg")
        )
        if getattr(self.imaging, "dir_edit", None) is not None:
            self.imaging.dir_edit.textChanged.connect(
                lambda t: self._sync_dir(t, source="img")
            )
        self.recon.data_dir_edit.textChanged.connect(
            lambda t: self._sync_dir(t, source="recon")
        )
        self.anatomy.data_dir_edit.textChanged.connect(
            lambda t: self._sync_dir(t, source="anat")
        )
        # The Recon tab fits with the Segmentation tab's gates, so the two pages
        # cannot silently disagree about which sub-voxels count.
        self.recon.gates_getter = self.segmentation.current_gates

        # One output root for the whole study, owned by the Recon tab. The
        # pipeline reads generated files from there, so a stage writing anywhere
        # else would produce a study that cannot be analysed.
        self.segmentation.output_root_getter = self.recon.output_root
        self.anatomy.output_root_getter = self.recon.output_root
        self.imaging.output_root_getter = self.recon.output_root
        # 🔑 Anatomy no longer takes a series: it produces ONE study-level labelled
        # volume (FastSurfer), which Panel 2 projects onto each acquisition's grid.
        # Panel 2 needs that volume, so the getter reaches the other way now.
        self.recon.labels_getter = self.anatomy.labels_path
        # Results/imaging read the first ticked acquisition for the grid/box; the
        # per-tab "completed fit" pull-down overrides which one is shown.
        self.segmentation.pfile_getter = self.recon.current_pfile
        self.imaging.series_getter = self.recon.current_series

        # The common tree, while Scratch is active: its segmentation and SVS anchor
        # are reused, read only.
        baseline = lambda: self.workspace().baseline_root  # noqa: E731
        self.anatomy.baseline_root_getter = baseline
        self.recon.baseline_root_getter = baseline
        from PySide6.QtCore import QSettings
        # An ini file (not the macOS plist), so tests can point it at a temp folder.
        self._settings = QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope,
                                   "SpectroSurfer", "SpectroSurfer")
        saved = self._settings.value("workspace", "common")
        idx = max(0, self.workspace_combo.findData(saved))
        self.workspace_combo.setCurrentIndex(idx)
        self.workspace_combo.currentIndexChanged.connect(self._on_workspace)
        self._on_workspace(idx)
        # ⚠️ EVERY tab that names the study needs the scan id: Results looks the
        # study CSV up by it, so a stale one opens the wrong study -- or none.
        self.recon.series_changed_hook = self._refresh_scan_ids
        self.recon.run_finished.connect(self._on_recon_finished)
        # As each acquisition's fit lands in a multi-run, add it to the pickers.
        self.recon.acquisition_finished.connect(self._on_acquisition_finished)

        # Panel E is drawn from whatever labelled volume this study actually
        # has — segmented here, or one that was supplied. Passing the getter
        # rather than a path means the figure follows a re-segmentation.
        self.imaging.labels_getter = self.anatomy.labels_path
        # Figure 2 is drawn on the study's reference image (Anatomy tab; the T1
        # unless another series was chosen). A change re-renders what is shown, so
        # the panels never show the old series under the new choice.
        self.imaging.reference_getter = self.anatomy.reference_choice
        self.anatomy.reference_changed = (
            lambda: self.imaging.render() if getattr(self.imaging, "_result", None) else None)
        # The manual ROI (Anatomy tab) overrides the labels in panel E; a save or
        # an erase re-renders what is shown.
        self.imaging.roi_path_getter = self.anatomy.manual_roi_path
        self.anatomy.roi_changed = (
            lambda: self.imaging.render() if getattr(self.imaging, "_result", None) else None)
        self.anatomy.run_finished.connect(self._on_segment_finished)

    def _on_recon_finished(self, code: int) -> None:
        """Carry the new fits through to Results, and to Figure 2's panel C."""
        if code != 0:
            return
        self.segmentation.csv_path = self.recon.csv_path()
        self.imaging.panel_c_getter = self.recon.panel_c_path
        # A study may now hold several fitted MRSI: refresh the pickers so each
        # tab can choose which one to show.
        self.segmentation.refresh_fits()
        self.imaging.refresh_fits()
        # Refresh only a page that has already been run, so a first-time user
        # still chooses when to move on rather than finding a table appear.
        if self.segmentation.result is not None:
            self.segmentation.run()

    def _on_acquisition_finished(self, scan_id: str, code: int) -> None:
        """One acquisition of a multi-run finished: add it to the pickers."""
        if code != 0:
            return
        self.segmentation.refresh_fits()
        self.imaging.refresh_fits()

    def _on_segment_finished(self, code: int) -> None:
        """New tissue fractions: re-run Results if it has already been run.

        Refresh only a page the user has already run, so a first-time user still
        chooses when to move on rather than finding a table appear.
        """
        if code != 0:
            return
        if self.segmentation.result is not None:
            self.segmentation.run()

    def _sync_dir(self, text: str, source: str) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            img_edit = getattr(self.imaging, "dir_edit", None)
            for name, edit in (("seg", self.segmentation.data_dir_edit),
                               ("img", img_edit),
                               ("recon", self.recon.data_dir_edit),
                               ("anat", self.anatomy.data_dir_edit)):
                if name != source and edit is not None and edit.text() != text:
                    edit.setText(text)
            self._autofill_ids(text)
            # Switching studies: repopulate the Results picker for the new study so
            # it does not keep the previous one's fits. (Figure 2 refreshes from its
            # own dir handler.)
            self.segmentation.refresh_fits()
        finally:
            self._syncing = False

    def _refresh_scan_ids(self) -> None:
        """Put the effective scan id on every tab that names the study.

        Called when the SERIES changes as well as when the folder does. The
        series is part of the name, so a tab left holding the old one looks in
        the wrong place with a plausible-sounding path.
        """
        path = self.recon.data_dir_edit.text().strip()
        if path:
            self._autofill_ids(path)
        # ⚠️ Drop the handed-over CSV. recon_csv() prefers it over the name, so
        # a path left from the PREVIOUS series would still exist and still open
        # -- Results would quietly show the wrong study rather than fail. The
        # scan id is the safe source once the series has moved.
        self.segmentation.csv_path = None

    def _autofill_ids(self, path: str) -> None:
        from pathlib import Path

        if not Path(path).expanduser().is_dir():
            return
        from ..io.sources import base_scan_id

        # The BASE (series-less) scan id, shared by every tab. Per-acquisition ids
        # ({base}_{ident}) are formed at run time, so this stays unsuffixed — a
        # suffix here would split Panel 1's segmentation cache per series.
        scan_id = base_scan_id(path)
        if scan_id:
            for tab in (self.segmentation, self.recon, self.anatomy):
                edit = getattr(tab, "scan_id_edit", None)
                if edit is None:
                    continue
                # Only replace what WE put there; a scan id the user typed is
                # theirs. Tabs without the tracking are always ours to fill.
                auto = getattr(tab, "_auto_scan_id", None)
                typed = edit.text().strip()
                if auto is not None and typed and typed != auto:
                    continue
                edit.setText(scan_id)
                if hasattr(tab, "_auto_scan_id"):
                    tab._auto_scan_id = scan_id
        # The imaging tab resolves its own exam (and clears stale state) from its
        # dir_edit.textChanged handler, for any source layout — nothing to do here.


class WebLauncher:
    """Starts (once) and opens a local ``mrsi-web`` for this machine's outputs.

    A child process rather than a thread: uvicorn blocks and installs its own
    signal handlers. Loopback only, a free port, stopped with the app.
    """

    def __init__(self, parent=None) -> None:
        self.proc = None
        self.url: str | None = None
        self._parent = parent

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def open(self, output_root: Path, private_root: Path | None = None,
             workspace: str | None = None) -> str:
        import subprocess
        import tempfile

        from ..web.cli import free_port
        from ..web.jobs import _resolve

        args = [str(output_root)] + ([str(private_root)] if private_root else [])
        if self.running() and getattr(self, "_args", None) != args:
            self.stop()                          # another tree: restart on it
        if not self.running():
            self._args = args
            port = free_port()
            # the server's output goes to a log, so a failed start can say why
            self.log = Path(tempfile.gettempdir()) / f"spectrosurfer_web_{port}.log"
            with open(self.log, "w") as log:
                self.proc = subprocess.Popen(
                    [_resolve("mrsi-web"), "--output-root", str(output_root),
                     "--port", str(port)]
                    + (["--private-root", str(private_root)] if private_root else []),
                    stdout=log, stderr=subprocess.STDOUT)
            self.url = f"http://127.0.0.1:{port}/"
            if not self._wait_until_up(port):
                tail = self.log.read_text(errors="replace").strip().splitlines()[-8:]
                self.stop()
                raise OSError("the web server did not start"
                              + (":\n" + "\n".join(tail) if tail else f" (log: {self.log})"))
        url = self.url + (f"w/{workspace}/" if private_root and workspace else "")
        self._show(url)
        return url

    @staticmethod
    def _show(url: str) -> None:
        """Open ``url`` in the default browser, brought to the front. On macOS
        ``webbrowser`` goes through AppleScript, which can leave the tab in a
        background window or another desktop; ``open`` activates the browser."""
        import subprocess
        import sys
        import webbrowser
        if sys.platform == "darwin":
            try:
                if subprocess.run(["open", url], timeout=10).returncode == 0:
                    return
            except (OSError, subprocess.TimeoutExpired):
                pass
        webbrowser.open(url)

    def _wait_until_up(self, port: int, timeout_s: float = 20.0) -> bool:
        import socket
        import time
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if self.proc is not None and self.proc.poll() is not None:
                return False                     # exited (bad extra, port clash, ...)
            with socket.socket() as s:
                s.settimeout(0.3)
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    return True
            time.sleep(0.2)
        return False

    def stop(self) -> None:
        if self.running():
            self.proc.terminate()
        self.proc = None


class BrandHeader(QWidget):
    """Icon + 'SpectroSurfer' in a header row above the tabs."""

    #: icon height (px)
    SIZE = 64

    def __init__(self) -> None:
        super().__init__()
        from PySide6.QtGui import QPixmap

        from .. import APP_NAME, asset_path

        row = QHBoxLayout(self)
        row.setContentsMargins(6, 2, 6, 2)
        row.setSpacing(10)
        self.icon = QLabel()
        pix = QPixmap(str(asset_path("spectrosurfer_icon.png")))   # 256 px source
        if not pix.isNull():
            dpr = self.devicePixelRatioF()          # sharp on Retina screens
            pm = pix.scaledToHeight(round(self.SIZE * dpr), Qt.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
            self.icon.setPixmap(pm)
        self.icon.setFixedSize(self.SIZE, self.SIZE)
        self.name = QLabel(APP_NAME)
        self.name.setStyleSheet("font-weight: 700; color: #1d2330; font-size: 24pt;")
        row.addWidget(self.icon)
        row.addWidget(self.name)
        row.addStretch(1)


def app_icon():
    """The window/dock icon, or an empty QIcon if the asset is missing."""
    from PySide6.QtGui import QIcon

    from .. import asset_path
    return QIcon(str(asset_path("spectrosurfer_icon.png")))


def main(argv: list[str] | None = None) -> int:  # pragma: no cover
    from .. import APP_NAME
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(app_icon())             # also the macOS dock icon at runtime
    win = AppWindow()
    win.resize(900, 760)
    win.show()
    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
