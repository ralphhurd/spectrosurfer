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


def test_gui_interp_factor_defaults_to_unknown(qtbot, tmp_path):
    """Left alone it must mean 'unknown' — never a factor of 0 or an assumed 1."""
    win = MainWindow()
    qtbot.addWidget(win)
    assert win.current_interp_factor() is None
    assert "interp_factor" not in win.current_config_dict()

    win.interp_spin.setValue(2.286)
    assert win.current_interp_factor() == pytest.approx(2.286)

    cfg = tmp_path / "interp.toml"
    win.save_config(cfg)
    other = MainWindow()
    qtbot.addWidget(other)
    other.load_config(cfg)
    assert other.current_interp_factor() == pytest.approx(2.286)


def test_gui_table_precision_matches_export(qtbot, synthetic_scan):
    """Screen shows the same 2 dp the CSV gets, so numbers can't disagree."""
    data_dir, scan = synthetic_scan
    win = MainWindow()
    qtbot.addWidget(win)
    win.set_inputs(data_dir, scan)
    win.run()

    cols = list(win.result.results.columns)
    mean = win.table.item(0, cols.index("weighted_mean")).text()
    assert len(mean.split(".")[1]) == 2
    # Counts stay whole numbers rather than gaining ".00".
    assert "." not in win.table.item(0, cols.index("n_voxels")).text()

    # A not-measurable cell reads blank on screen, exactly as it exports —
    # never the literal 'nan'.
    sd_col = cols.index("weighted_sd")
    texts = [win.table.item(r, sd_col).text() for r in range(win.table.rowCount())]
    assert "nan" not in texts


def test_gui_reports_error_without_crashing(qtbot, tmp_path):
    win = MainWindow()
    qtbot.addWidget(win)
    win.set_inputs(tmp_path, "does_not_exist")
    win.run()  # missing files -> handled, not raised
    assert win.result is None
    assert win.status.text().startswith("Error")


def test_gui_config_save_load_roundtrip(qtbot, tmp_path):
    win = MainWindow()
    qtbot.addWidget(win)
    win.set_inputs("/some/dir", "scanZ")
    win.radio_alt.setChecked(True)
    win.alt_edit.setText("naa, glu+gln")
    win.tissue_spin.setValue(0.25)
    win.gm_gate_check.setChecked(True)

    cfg = tmp_path / "saved.toml"
    win.save_config(cfg)
    assert "[gates]" in cfg.read_text()

    # Load into a fresh window and confirm the controls round-trip.
    win2 = MainWindow()
    qtbot.addWidget(win2)
    win2.load_config(cfg)
    assert win2.scan_id_edit.text() == "scanZ"
    assert win2.selected_metabolite_set() == "alt"
    assert win2.alt_edit.text() == "naa, glu+gln"
    assert win2.tissue_spin.value() == 0.25
    assert win2.gm_gate_check.isChecked() is True
    # Applying a config must not trigger a run on its own.
    assert win2.result is None


def test_metabolite_label_for_export_name(qtbot, synthetic_scan):
    data_dir, scan = synthetic_scan
    win = MainWindow()
    qtbot.addWidget(win)
    win.set_inputs(data_dir, scan)

    win.run()
    assert win.metabolite_label() == "core"

    win.radio_all.setChecked(True)
    win.run()
    assert win.metabolite_label() == "all"

    # Alt uses the resolved (canonical-case) metabolite names.
    win.radio_alt.setChecked(True)
    win.alt_edit.setText("naa, glu+gln")
    win.run()
    assert win.metabolite_label() == "NAA-Glu+Gln"


def test_gui_load_invalid_config(qtbot, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("bogus_key = 1\n")
    win = MainWindow()
    qtbot.addWidget(win)
    win.load_config  # sanity: attribute exists
    try:
        win.load_config(bad)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError from invalid config")
