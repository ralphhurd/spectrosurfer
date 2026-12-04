"""Headless GUI tests (pytest-qt / offscreen)."""

from __future__ import annotations

import pytest

pytest.importorskip("pytestqt")
pytest.importorskip("PySide6")    # a server install has no Qt (no `gui` extra)

from mrsi_pipeline.ui.app import MainWindow


def test_gui_run_and_radio_rerun(qtbot, synthetic_scan):
    data_dir, scan = synthetic_scan
    win = MainWindow()
    qtbot.addWidget(win)
    win.set_inputs(data_dir, scan)

    # 6 fixture structures + the synthesised wm75 WM reference (gm/wm present) = 7.
    win.run()
    assert win.result is not None
    assert win.table.rowCount() == 21   # 3 core metabolites x 7 structures
    assert win.export_btn.isEnabled()

    # Switching to "All" re-resolves the metabolite set and refreshes the table
    # automatically (5 non-denominator metabolites x 7 structures = 35 rows).
    win.radio_all.setChecked(True)
    assert win.selected_metabolite_set() == "all"
    assert win.table.rowCount() == 35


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


def test_gui_before_the_recon_has_run_is_not_an_error(qtbot, tmp_path):
    """A study with only a P-file, a T1 and a phase map is the normal start.

    It used to open on 'no LCModel CSV found in …', which read as a broken
    study rather than as the first step not being done yet.
    """
    win = MainWindow()
    qtbot.addWidget(win)
    win.set_inputs(tmp_path, "not_fitted_yet")
    win.run()
    assert win.result is None
    assert "Recon" in win.status.text()
    assert not win.status.text().startswith("Error")


def test_gui_reports_a_real_error_without_crashing(
    qtbot, tmp_path, write_lcmodel_csv
):
    """Fits present but no segmentation: that *is* an error, and must surface."""
    win = MainWindow()
    qtbot.addWidget(win)
    write_lcmodel_csv(
        tmp_path / "s01_r_subcort.csv",
        [(12, 12, {"NAA": (1, 5, 1), "Cre+PCr": (1, 5, 1)})],
        ["NAA", "Cre+PCr"],
    )
    win.set_inputs(tmp_path, "s01")
    win.run()  # missing region files -> handled, not raised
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
    # Glx dropped from the CORE set, not from the pipeline -- an explicit
    # request still resolves.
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


def test_tabs_run_in_the_order_the_work_happens(qtbot):
    """Anatomy, recon, results, figures — the flow, not the history.

    Order is the contract, not the numbering: each stage consumes what the one
    before it produced.

    ⚠️ ANATOMY COMES FIRST, and this assertion was reversed until 2026-08-19.
    The old order put Recon first because the fits are the expensive part, but
    the gates are tissue-based and the ROI join needs the region files, so a
    recon run before segmenting fits everything, skips the join, and has to be
    repeated. The tab order was teaching a round trip that the user then had to
    make on every study.
    """
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    labels = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    assert labels[0].endswith("Anatomy")
    assert labels[1].endswith("Recon + fit")
    assert labels[2].endswith("Results")
    assert win.tabs.indexOf(win.anatomy) < win.tabs.indexOf(win.recon)
    assert win.tabs.indexOf(win.recon) < win.tabs.indexOf(win.segmentation)
    assert win.tabs.indexOf(win.segmentation) < win.tabs.indexOf(win.imaging)


def test_fitting_without_a_segmentation_is_confirmed_first(qtbot, tmp_path):
    """The check runs BEFORE the fits, not after they have cost a minute."""
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    (tmp_path / "study").mkdir()
    tab.data_dir_edit.setText(str(tmp_path / "study"))
    tab.out_dir_edit.setText(str(tmp_path / "out"))
    assert tab.segmentation_missing() == str(tmp_path / "out")

    # ⚠️ Not visible -> proceeds silently. A modal raised from a headless test
    # blocks forever with nothing to click; the suite stopped rather than
    # failed when this was first written.
    assert tab.confirm_without_segmentation(str(tmp_path / "out")) is True


def test_recon_hands_its_csv_to_the_results_page(qtbot, tmp_path, monkeypatch):
    """Stage 1's output is stage 2's input, without the user finding the file."""
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    out = tmp_path / "GUI_out"
    out.mkdir()
    csv = out / "s01_r_subcort.csv"
    csv.write_text("Col , Row , NAA, NAA %SD, NAA/Cre+PCr\n12,12,1.0,5,1.0\n")

    win.recon.data_dir_edit.setText(str(tmp_path / "study"))
    win.recon.out_dir_edit.setText(str(out))
    win.recon.scan_id_edit.setText("s01")
    win._on_recon_finished(0)

    assert win.segmentation.csv_path == csv
    assert win.segmentation.recon_csv() == csv


def test_a_failed_recon_hands_over_nothing(qtbot, tmp_path):
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    win.recon.data_dir_edit.setText(str(tmp_path))
    win.recon.scan_id_edit.setText("s01")
    win._on_recon_finished(1)  # non-zero exit
    assert win.segmentation.csv_path is None


def test_output_root_matches_the_cli_default(qtbot, tmp_path):
    """The page must look where a defaulted run actually writes."""
    from mrsi_pipeline.recon.cli import default_output_root
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    study = tmp_path / "mrsi_data" / "study"
    tab.data_dir_edit.setText(str(study))
    assert tab.output_root() == default_output_root(study)


def test_anatomy_shares_the_recon_output_root(qtbot, tmp_path):
    """One output root for the whole study, owned by the Recon tab.

    The pipeline reads generated files from the out-dir, so a stage writing
    somewhere else would produce a study that cannot be analysed — a failure
    that would show up as missing regions, not as an error.
    """
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    out = tmp_path / "GUI_out"
    win.recon.out_dir_edit.setText(str(out))
    assert win.anatomy.output_root() == out
    assert "--out-dir" in win.anatomy.build_argv()
    argv = win.anatomy.build_argv()
    assert argv[argv.index("--out-dir") + 1] == str(out)


def test_a_long_output_root_does_not_widen_the_window(qtbot, tmp_path):
    """The Anatomy tab's path labels elide; they must not set the window width.

    A plain QLabel's minimum width is its whole text, so a deep output root
    (a temp dir, a server mount) once forced the window to ~1,900 px.
    """
    from mrsi_pipeline.ui.app import AppWindow

    deep = tmp_path.joinpath(*["a_rather_long_directory_name"] * 8)
    win = AppWindow()
    qtbot.addWidget(win)
    win.recon.out_dir_edit.setText(str(deep))
    win.anatomy._sync_enabled()
    win.anatomy.t1_label.setText(str(deep / "T1"))
    assert len(str(deep)) > 190
    assert win.anatomy.out_label.text() == str(deep)
    assert str(deep) in win.anatomy.out_label.toolTip()
    assert win.minimumSizeHint().width() < 1000


def test_anatomy_is_fastsurfer_only(qtbot, tmp_path):
    """Panel 1 does the overall segmentation only (FastSurfer, --segment-only),
    series-independent. A supplied volume IS that segmentation, so nothing runs
    and labels_path follows it (Panel 2 projects it per series)."""
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    win.recon.out_dir_edit.setText(str(tmp_path / "out"))
    win.anatomy.data_dir_edit.setText(str(tmp_path))
    win.anatomy.scan_id_edit.setText("s01")

    argv = win.anatomy.build_argv()
    assert "--segment-only" in argv and "--device" in argv
    assert "--series" not in argv and "--labels" not in argv

    vol = tmp_path / "aparc+aseg.mgz"
    vol.write_bytes(b"")
    win.anatomy.labels_edit.setText(str(vol))
    # Given a volume, that is the one panel E and Panel 2 must use.
    assert win.anatomy.labels_path() == vol


def test_anatomy_hands_its_labels_to_panel_e(qtbot, tmp_path):
    """Figure 2's panel E is drawn from the volume this study actually has."""
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    assert win.imaging.labels_getter == win.anatomy.labels_path
    # Nothing segmented yet: panel E is absent, not an error.
    assert win.anatomy.labels_path() is None


def test_anatomy_finds_the_cached_segmentation(qtbot, tmp_path):
    """A second session picks up the labelled volume the first one produced.

    The segmentation is minutes long and cached, so the tab must locate it
    without a re-run — otherwise a restart silently costs the user that time.
    """
    from mrsi_pipeline.segmentation.fastsurfer import SEG_RELPATH
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    out = tmp_path / "out"
    cached = out / "s01_seg" / "s01" / SEG_RELPATH
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"")
    win.recon.out_dir_edit.setText(str(out))
    win.anatomy.scan_id_edit.setText("s01")
    assert win.anatomy.labels_path() == cached


def test_svs_button_is_enabled_only_for_a_study_that_has_single_voxels(qtbot, tmp_path):
    """The button doubles as an answer to "does this exam carry SVS at all?"."""
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)

    study = tmp_path / "study"
    study.mkdir()
    tab.data_dir_edit.setText(str(study))
    assert not tab.svs_btn.isEnabled()          # nothing there
    assert tab.has_single_voxels() is False


def test_svs_argv_omits_the_grid_only_settings(qtbot, tmp_path):
    """Fermi, ECC, prewhitening and workers are k-space concepts.

    A single voxel has no k-space, so passing them would imply a control that
    does not exist. The SVS command line is deliberately a subset.
    """
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))
    tab.out_dir_edit.setText(str(tmp_path / "out"))
    tab.scan_id_edit.setText("testcsi53")

    argv = tab.build_svs_argv()
    assert "--data-dir" in argv and "--out-dir" in argv
    assert argv[argv.index("--scan-id") + 1] == "testcsi53"
    for grid_only in ("--no-fermi", "--fermi-diameter", "--workers",
                      "--prewhiten", "--ecc-zf", "--reuse"):
        assert grid_only not in argv, f"{grid_only} is meaningless for a voxel"


def test_svs_button_says_why_it_is_disabled(qtbot, tmp_path):
    """A greyed button with no reason is a support question.

    The usual cause is benign — this study has no single-voxel series — but the
    user cannot tell that from a grey button, and several real studies are in
    exactly that state.
    """
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)

    # Before anything is chosen: off, and says so rather than looking broken.
    assert not tab.svs_btn.isEnabled()
    assert "study directory" in tab.svs_btn.toolTip()

    study = tmp_path / "no-svs-here"
    study.mkdir()
    tab.data_dir_edit.setText(str(study))
    assert not tab.svs_btn.isEnabled()
    tip = tab.svs_btn.toolTip()
    assert str(study) in tip, "the tooltip must name the directory it looked in"
    assert "single-voxel" in tip


# --- studies with more than one MRSI ------------------------------------


def test_the_series_row_is_hidden_when_there_is_no_choice(qtbot, tmp_path):
    """A one-entry dropdown is not a choice; the row disappears."""
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    study = tmp_path / "one"
    study.mkdir()
    tab.data_dir_edit.setText(str(study))
    assert tab.current_series() is None
    assert "--series" not in tab.build_argv()


def test_anatomy_is_independent_of_the_recon_series(qtbot):
    """🔑 Panel 1 produces ONE study segmentation; projecting it onto each MRSI
    grid is Panel 2's per-series job. So Anatomy takes no series and never
    re-segments per series, and Panel 2 reaches back for its labelled volume.
    """
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    assert not hasattr(win.anatomy, "series_getter"), "Anatomy has no series now"
    assert win.recon.labels_getter == win.anatomy.labels_path, \
        "Panel 2 projects Panel 1's labelled volume"
    assert "--series" not in win.anatomy.build_argv()


def _add_acq(tab, ident: str, series: int, checked: bool = True):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QListWidgetItem

    it = QListWidgetItem(f"series {ident}")
    it.setData(Qt.UserRole, (ident, series))
    it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
    it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
    tab.series_list.addItem(it)


def test_multi_acquisition_argv_targets_each_pfile_and_scan_id(qtbot, tmp_path):
    """Each acquisition's fit points at ONE staged P-file and its own scan id, so
    two passes of one series never collide on --series."""
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.out_dir_edit.setText(str(tmp_path / "out"))
    staged = tmp_path / "staged"
    pfile = staged / "20061_4_1_pfile.7" / "P1.7"

    r = tab.build_argv(data_dir=str(staged), pfile=pfile, scan_id="base_4_1")
    assert r[r.index("--pfile") + 1] == str(pfile)
    assert r[r.index("--scan-id") + 1] == "base_4_1"
    assert "--series" not in r

    labels = tmp_path / "labels.mgz"
    p = tab._project_argv(staged, pfile, labels, "base_4_1", str(tmp_path / "out"))
    assert p[p.index("--labels") + 1] == str(labels)
    assert p[p.index("--pfile") + 1] == str(pfile)
    assert p[p.index("--scan-id") + 1] == "base_4_1"
    assert p[p.index("--out-dir") + 1] == str(tmp_path / "out")


def test_multi_run_queues_project_then_recon_per_acquisition(qtbot, tmp_path, monkeypatch):
    """The full set in one go: project (reusing Panel 1's labels) then recon for
    each ticked acquisition, in order."""
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    # data dir first: setting it re-runs discovery, which would clear the list.
    tab.data_dir_edit.setText(str(tmp_path))
    tab.scan_id_edit.setText("base")
    _add_acq(tab, "4_1", 4)
    _add_acq(tab, "4_2", 4)
    tab.labels_getter = lambda: tmp_path / "labels.mgz"

    staged = tmp_path / "staged"
    monkeypatch.setattr("mrsi_pipeline.io.sources.resolve_data_dir",
                        lambda d: (object(), staged, None))
    monkeypatch.setattr(
        "mrsi_pipeline.io.sources.staged_mrsi_pfiles",
        lambda s: [("4_1", staged / "20061_4_1_pfile.7" / "P1.7"),
                   ("4_2", staged / "20061_4_2_pfile.7" / "P1.7")])
    monkeypatch.setattr(tab, "_run_next_job", lambda: None)  # don't spawn threads

    tab._run_acquisitions()
    assert [(k, ident) for k, _a, ident, _s in tab._jobs] == [
        ("segment", "4_1"), ("recon", "4_1"),
        ("segment", "4_2"), ("recon", "4_2")]
    # each recon carries its own scan id
    recon_sids = [sid for k, _a, _i, sid in tab._jobs if k == "recon"]
    assert recon_sids == ["base_4_1", "base_4_2"]


def test_single_acquisition_with_labels_is_projected_under_the_base_id(
        qtbot, tmp_path, monkeypatch):
    """⚠️ Anatomy runs --segment-only, so a single-MRSI study that skipped the
    project step got fits but no region files (testcsi27/testcsi44). It must be
    projected too, keeping the series-less scan id it has always had."""
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))
    tab.scan_id_edit.setText("base")
    _add_acq(tab, "4", 4)
    tab.labels_getter = lambda: tmp_path / "labels.mgz"

    staged = tmp_path / "staged"
    monkeypatch.setattr("mrsi_pipeline.io.sources.resolve_data_dir",
                        lambda d: (object(), staged, None))
    monkeypatch.setattr("mrsi_pipeline.io.sources.staged_mrsi_pfiles",
                        lambda s: [("4", staged / "20061_4_1_pfile.7" / "P1.7")])
    monkeypatch.setattr(tab, "_run_next_job", lambda: None)
    monkeypatch.setattr(tab, "_start", lambda *a, **k: pytest.fail("single run"))

    tab.run()
    assert [(k, sid) for k, _a, _i, sid in tab._jobs] == [
        ("segment", "base"), ("recon", "base")]


def test_the_svs_run_does_not_get_an_mrsi_series_number(qtbot):
    """⚠️ mrsi-svs takes --series too, meaning SVS series -- different files.

    Passing the MRSI's number there would select the wrong acquisition, or
    none, so build_svs_argv must not inherit it.
    """
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    _add_acq(tab, "5", 5)
    _add_acq(tab, "6", 6)
    assert tab.current_series() == 5   # first checked acquisition
    assert "--series" not in tab.build_svs_argv()


def test_the_version_is_visible_IN_the_window_not_only_in_its_title(qtbot):
    """🔑 A title bar is not part of the widget.

    So it appears in neither a QWidget.grab() nor a screen-shared window --
    and the manual's figures are grabs. "Which version is this a picture of?"
    is exactly what a stale screenshot leaves unanswerable, and 0.9.0
    re-baselined every fitted number, so it is also the question to ask of a
    result someone is holding up. The label lives in the tab bar's corner for
    that reason; asserting only the title would miss the point.
    """
    from mrsi_pipeline import __version__
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    assert __version__ in win.windowTitle()
    assert win.version_label.text() == __version__
    assert win.tabs.cornerWidget().isAncestorOf(win.version_label)  # beside the workspace


def test_results_uses_the_shown_fits_own_pfile(qtbot, tmp_path):
    """Results must take the P-file of the fit it shows, not the Recon tab's first
    ticked series: the grid check and the interpolation factor (so weighted_se,
    n_independent, snr_roi_effective) come from it. It used to search only the raw
    folder (none for a Flywheel download) and take the Recon tab's series."""
    import json

    from mrsi_pipeline.ui.app import AppWindow

    study = tmp_path / "study"
    for name, pf in (("20061_4_1_pfile.7", "P1.7"), ("20061_6_1_pfile.7", "P2.7")):
        (study / name).mkdir(parents=True)
        (study / name / pf).write_bytes(b"")
    out = tmp_path / "out"
    out.mkdir()
    win = AppWindow()
    qtbot.addWidget(win)
    win.recon.out_dir_edit.setText(str(out))
    res = win.segmentation
    res.data_dir_edit.setText(str(study))

    res.scan_id_edit.setText("study_6")                  # named by series
    assert res.fit_pfile().parent.name == "20061_6_1_pfile.7"
    res.scan_id_edit.setText("study_4")
    assert res.fit_pfile().parent.name == "20061_4_1_pfile.7"

    # a bare-base fit names its acquisition only in its recon manifest
    (out / "study_recon_manifest.json").write_text(
        json.dumps({"pfile": "/tmp/staged/study/20061_6_1_pfile.7/P2.7"}))
    res.scan_id_edit.setText("study")
    assert res.fit_pfile().parent.name == "20061_6_1_pfile.7"
