"""The Recon + fit tab's reference comparison (RH, 2026-10-19).

A "Reference…" dialog picks what a study's regional mM is compared with -- the
ideal sim truth, another scan in the output folder, or a CSV of
``structure, metabolite, mM`` -- and :func:`mrsi_pipeline.quant.reference.apply_reference`
adds ``ref_mM`` / ``delta_mM`` / ``sd_mM`` / ``exceeds_sd`` to the
scan's regional tables and writes the highlighted ``.xlsx``. The panel shows the
comparison with the cells beyond the estimate's own SD coloured, as in the
spreadsheet.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..quant import reference as R

#: Columns shown, in order (the full set is in the spreadsheet).
SHOWN = ("structure", "metabolite", "conc_mM_est", "ref_mM", "delta_mM", "sd_mM")
HIGHLIGHT = QColor("#" + R.FILL)
KINDS = (("Ideal sim truth (averaged-spectrum truth)", "truth"),
         ("Another scan in the output folder", "scan"),
         ("A reference table (CSV: structure, metabolite, mM)", "table"),
         ("Clear the reference", "clear"))


def scans_with_results(out_root: Path | None) -> list[str]:
    if not out_root or not Path(out_root).is_dir():
        return []
    return sorted(p.name[: -len("_regional_results_all.csv")]
                  for p in Path(out_root).glob("*_regional_results_all.csv"))


class ReferenceDialog(QDialog):
    """Choose a reference; :meth:`choice` returns the ``ref`` dict, or "clear"."""

    def __init__(self, out_root: Path | None, parent=None, current: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("Reference for delta mM")
        form = QFormLayout(self)
        self.kind = QComboBox()
        for text, key in KINDS:
            self.kind.addItem(text, key)
        self.scan = QComboBox()
        self.scan.addItems(scans_with_results(out_root))
        self.path = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path, stretch=1)
        row.addWidget(browse)
        self.label = QLineEdit()
        self.label.setPlaceholderText("optional label, e.g. 'healthy control'")
        form.addRow("Compare with", self.kind)
        form.addRow("Reference scan", self.scan)
        form.addRow("Reference table", row)
        form.addRow("Label", self.label)
        form.addRow(QLabel("Cells are highlighted where |estimate − reference| exceeds the "
                           "estimate's own SD (conc_mM_est × %SD / 100)."))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.kind.currentIndexChanged.connect(self._sync)
        if current:
            idx = [k for _, k in KINDS].index(current["kind"])
            self.kind.setCurrentIndex(idx)
            if current["kind"] == "scan":
                self.scan.setCurrentText(current["scan"])
            elif current["kind"] == "table":
                self.path.setText(current["path"])
                self.label.setText(current.get("label", ""))
        self._sync()

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Reference table", "", "CSV (*.csv)")
        if path:
            self.path.setText(path)

    def _sync(self) -> None:
        k = self.kind.currentData()
        self.scan.setEnabled(k == "scan")
        self.path.setEnabled(k == "table")
        self.label.setEnabled(k == "table")

    def choice(self) -> dict | str | None:
        k = self.kind.currentData()
        if k == "clear":
            return "clear"
        if k == "truth":
            return {"kind": "truth"}
        if k == "scan":
            return {"kind": "scan", "scan": self.scan.currentText()} if self.scan.currentText() else None
        path = self.path.text().strip()
        if not path:
            return None
        ref = {"kind": "table", "path": str(Path(path).expanduser().resolve())}
        if self.label.text().strip():
            ref["label"] = self.label.text().strip()
        return ref


class ReferencePanel(QWidget):
    """A scan picker, a status line and the highlighted comparison table."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.scan = QComboBox()
        self.scan.currentIndexChanged.connect(self._show)
        self.status = QLabel("No reference set. Use Reference… to compare with one.")
        top.addWidget(QLabel("vs reference:"))
        top.addWidget(self.scan)
        top.addWidget(self.status, stretch=1)
        lay.addLayout(top)
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(self.table, stretch=1)
        self.out_root: Path | None = None

    def load(self, out_root: Path | None, scans: list[str]) -> None:
        self.out_root = out_root
        with_ref = [s for s in scans if out_root and R.current(out_root, s) is not None]
        self.scan.blockSignals(True)
        self.scan.clear()
        self.scan.addItems(with_ref)
        self.scan.blockSignals(False)
        self.setVisible(bool(with_ref))
        self._show()

    def _show(self) -> None:
        scan = self.scan.currentText()
        self.table.setRowCount(0)
        if not scan or not self.out_root:
            return
        path = self.out_root / f"{scan}_regional_results_all.csv"
        if not path.is_file():
            return
        frame = pd.read_csv(path)
        if "ref_mM" not in frame:
            return
        rows = frame[frame["ref_mM"].notna()]
        cols = [c for c in SHOWN if c in rows]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(rows))
        exceed = rows["exceeds_sd"].astype(str).eq("True").tolist()
        for i, (_, r) in enumerate(rows.iterrows()):
            for j, c in enumerate(cols):
                v = r[c]
                text = "" if (isinstance(v, float) and pd.isna(v)) else (
                    f"{v:.2f}" if isinstance(v, float) else str(v))
                item = QTableWidgetItem(text)
                if exceed[i] and c == "delta_mM":
                    item.setBackground(HIGHLIGHT)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        n = int(sum(exceed))
        ref = R.current(self.out_root, scan)
        xlsx = path.with_suffix(".xlsx")
        has_mm = rows["delta_mM"].notna().any()
        self.status.setText(
            f"{R.label(ref)}: {n} of {int(rows['delta_mM'].notna().sum())} values beyond their SD"
            f" — {xlsx.name}" if has_mm else
            f"{R.label(ref)}: no conc_mM_est yet — fit the study's single voxels to anchor mM")
