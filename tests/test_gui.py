"""Headless GUI tests (pytest-qt / offscreen)."""

from __future__ import annotations

import pytest

pytest.importorskip("pytestqt")

from mrsi_pipeline.ui.app import MainWindow


def test_gui_run_and_radio_rerun(qtbot, synthetic_scan):
    data_dir, scan = synthetic_scan
    win = MainWindow()
    qtbot.addWidget(win)
    win.set_inputs(data_dir, scan)

    # Core set: 4 metabolites x 6 structures = 24 rows.
    win.run()
    assert win.result is not None
    assert win.table.rowCount() == 24
    assert win.export_btn.isEnabled()

    # Switching to "All" re-resolves the metabolite set and refreshes the table
    # automatically (5 non-denominator metabolites x 6 structures = 30 rows).
    win.radio_all.setChecked(True)
    assert win.selected_metabolite_set() == "all"
    assert win.table.rowCount() == 30


def test_gui_reports_error_without_crashing(qtbot, tmp_path):
    win = MainWindow()
    qtbot.addWidget(win)
    win.set_inputs(tmp_path, "does_not_exist")
    win.run()  # missing files -> handled, not raised
    assert win.result is None
    assert win.status.text().startswith("Error")
