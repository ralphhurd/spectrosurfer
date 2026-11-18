

def test_the_base_scan_id_is_series_less_and_shared(qtbot, tmp_path):
    """🔑 The scan id is now the BASE, series-less. Per-acquisition ids
    ({base}_{ident}) are formed at run time; a suffix on the base would split
    Panel 1's one FastSurfer cache per series. Anatomy is FastSurfer-only and
    takes no series; both tabs share the one base."""
    from mrsi_pipeline.ui.app import AppWindow

    study = tmp_path / "twoseries"
    for s in (4, 8):
        d = study / f"9001_{s}_1_pfile.7"
        d.mkdir(parents=True)
        (d / f"P{s}.7").write_bytes(b"")

    w = AppWindow()
    qtbot.addWidget(w)
    w.anatomy.data_dir_edit.setText(str(study))

    a = w.anatomy.build_argv()
    assert "--segment-only" in a, "Panel 1 is the overall segmentation only"
    assert "--series" not in a, "Anatomy is series-independent now"
    assert (w.anatomy.scan_id_edit.text() == w.recon.scan_id_edit.text()
            == "twoseries"), "one series-less base, shared by both tabs"


def test_a_single_series_study_keeps_its_plain_name(qtbot, tmp_path):
    """No suffix where there is nothing to disambiguate -- existing studies
    must keep exactly the filenames they already have."""
    from mrsi_pipeline.io.config import effective_scan_id

    study = tmp_path / "oneseries"
    (study / "9002_5_1_pfile.7").mkdir(parents=True)
    (study / "9002_5_1_pfile.7" / "P1.7").write_bytes(b"")
    assert effective_scan_id(study, 5) == "oneseries"
    assert effective_scan_id(study) == "oneseries"


def test_every_tab_shares_the_base_and_the_acquisitions_are_listed(qtbot, tmp_path):
    """All tabs name one study by its series-less base, and the Recon tab lists
    every MRSI acquisition (all ticked), so the full set can be fitted at once."""
    from mrsi_pipeline.ui.app import AppWindow

    study = tmp_path / "many"
    for s in (4, 8):
        d = study / f"9003_{s}_1_pfile.7"
        d.mkdir(parents=True)
        (d / f"P{s}.7").write_bytes(b"")

    w = AppWindow()
    qtbot.addWidget(w)
    w.anatomy.data_dir_edit.setText(str(study))

    ids = {w.anatomy.scan_id_edit.text(), w.recon.scan_id_edit.text(),
           w.segmentation.scan_id_edit.text()}
    assert ids == {"many"}, f"all tabs share the series-less base, got {ids}"
    assert set(w.recon.checked_idents()) == {"4", "8"}, "both acquisitions ticked"


def test_a_stale_csv_is_dropped_when_the_selection_changes(qtbot, tmp_path):
    """⚠️ recon_csv() prefers the handed-over path over the scan id, so a CSV
    left from a previous run still exists and still opens -- Results would show
    the WRONG study rather than fail. Changing the acquisition selection drops it."""
    from PySide6.QtCore import Qt

    from mrsi_pipeline.ui.app import AppWindow

    study = tmp_path / "many2"
    for s in (4, 8):
        d = study / f"9004_{s}_1_pfile.7"
        d.mkdir(parents=True)
        (d / f"P{s}.7").write_bytes(b"")

    w = AppWindow()
    qtbot.addWidget(w)
    w.anatomy.data_dir_edit.setText(str(study))
    if w.recon.series_list.count() < 2:
        return
    stale = tmp_path / "stale_r_subcort.csv"
    stale.write_text("Col ,Row \n")
    w.segmentation.csv_path = stale
    w.recon.series_list.item(0).setCheckState(Qt.Unchecked)  # fires the hook
    assert w.segmentation.csv_path is None, "the handed-over CSV must be dropped"


def test_the_two_ecc_flags_have_DIFFERENT_defaults(qtbot, tmp_path):
    """⚠️ They sit side by side and they are not the same decision.

    **Per-coil ECC is ON in both the GUI and the CLI.** RH tested it against
    SAGE and it wins on spectral quality, so it is simply the default now; the
    GUI no longer differs from the command line here.

    🔑 The lipid gate is OFF in both, and for a reason RH established: it only
    gains where OUT-OF-BAND lipid is present, whose phase is unrelated to the
    metabolites. Lipid inside the voxel shares their phase, and gating on it
    degrades the fit. A lipid/water AMPLITUDE ratio cannot tell those apart, so
    it fires on both. Measured: testcsi30 s8 gains 14 passing sub-voxels, while
    testcsi50 s8 and testcsi51 s6 gain nothing at the region level and degrade
    more voxels than they improve -- with the region counts BIT-IDENTICAL, so
    nothing on the summary line would show it. Turning it on stays deliberate.

    ⚠️ Neither flag appears in argv when it is at its default. The GUI passes
    the NEGATIVE flag to turn per-coil ECC off; see the test below.
    """
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))

    assert not tab.ecc_per_coil_check.isChecked()      # off since 2026-10-18
    assert not tab.ecc_lipid_check.isChecked()
    argv = tab.build_argv()
    assert "--no-ecc-per-coil" in argv and "--ecc-per-coil" not in argv
    assert "--ecc-lipid-limit" not in argv


def test_per_coil_box_passes_an_explicit_flag_both_ways(qtbot, tmp_path):
    """🔑 The default has flipped twice (on 2026-09, off 2026-10-18), so the box
    never relies on it: checked passes --ecc-per-coil, unchecked
    --no-ecc-per-coil."""
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))
    tab.ecc_per_coil_check.setChecked(False)
    assert "--no-ecc-per-coil" in tab.build_argv()
    tab.ecc_per_coil_check.setChecked(True)
    argv = tab.build_argv()
    assert "--ecc-per-coil" in argv and "--no-ecc-per-coil" not in argv


def test_the_lipid_gate_still_offers_0_5_when_switched_on(qtbot, tmp_path):
    """Off by default, but the limit it would use is still the judged one.

    0.5, not 1.0: at 1.0 the voxels that benefit most are never flagged —
    voxel (11,15) of testcsi30 s8 sits at 0.91.
    """
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))
    tab.ecc_lipid_check.setChecked(True)
    argv = tab.build_argv()
    assert argv[argv.index("--ecc-lipid-limit") + 1] == "0.5"


def test_the_ecc_comparison_flags_can_be_turned_off(qtbot, tmp_path):
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))
    tab.ecc_per_coil_check.setChecked(False)
    tab.ecc_lipid_check.setChecked(False)   # already off; pinned explicitly
    argv = tab.build_argv()
    assert "--ecc-per-coil" not in argv and "--ecc-lipid-limit" not in argv


def test_single_voxels_does_not_inherit_the_GRID_ecc_settings(qtbot, tmp_path):
    """🔑 The SVS button has its OWN per-coil ECC box, not the grid's.

    Same flag name, different meaning: for SVS the phase comes from the
    ACQUIRED unsuppressed water, for MRSI from residual water, and the two
    acquisitions are prescribed independently. When the grid's box is ON,
    inheriting it would silently turn per-coil ECC on for every single-voxel
    run — a setting the user never touched, from a different reference.

    ``--ecc-lipid-limit``, Fermi, prewhitening and workers stay out entirely:
    those are k-space and grid concepts a single voxel does not have.
    """
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))

    tab.ecc_per_coil_check.setChecked(True)        # the grid box ON ...
    assert not tab.svs_ecc_check.isChecked()       # the SVS default is off
    svs = tab.build_svs_argv()
    assert "--ecc-per-coil" not in svs, "the grid's setting leaked into SVS"
    for flag in ("--ecc-lipid-limit", "--fermi-diameter", "--prewhiten", "--workers"):
        assert flag not in svs, flag


def test_the_svs_button_can_request_legacy_per_frame_ecc(qtbot, tmp_path):
    """Its own box requests the legacy per-frame ECC; the default is the coherent
    reference-based ECC (no flag). The control has to actually work."""
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))
    assert "--ecc-per-frame" not in tab.build_svs_argv()   # default = reference ECC
    tab.svs_ecc_check.setChecked(True)
    assert "--ecc-per-frame" in tab.build_svs_argv()
    # and turning the GRID box off must not disturb it
    tab.ecc_per_coil_check.setChecked(False)
    assert "--ecc-per-frame" in tab.build_svs_argv()


def test_ecc_reference_defaults_to_smooth_and_passes_brick_when_chosen(qtbot, tmp_path):
    """The water-reference choice reaches mrsi-recon and round-trips settings."""
    from mrsi_pipeline.ui.recon_tab import ReconTab
    from mrsi_pipeline.recon.cli import build_parser

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))
    argv = tab.build_argv()
    assert argv[argv.index("--ecc-reference") + 1] == "smooth"
    assert build_parser().parse_args(argv).ecc_reference == "smooth"

    tab.ecc_reference.setCurrentIndex(0)
    argv = tab.build_argv()
    assert argv[argv.index("--ecc-reference") + 1] == "brick"
    assert build_parser().parse_args(argv).ecc_reference == "brick"

    saved = tab.settings()
    other = ReconTab()
    qtbot.addWidget(other)
    other.apply_settings(saved)
    assert other.settings()["ecc_reference"] == "brick"


def test_ecc_reference_is_disabled_only_when_no_ecc_stage_runs(qtbot):
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    assert tab.ecc_reference.isEnabled()
    for box in (tab.ecc_zf_check, tab.ecc_check, tab.ecc_per_coil_check):
        box.setChecked(False)
    assert not tab.ecc_reference.isEnabled()
    tab.ecc_per_coil_check.setChecked(True)
    assert tab.ecc_reference.isEnabled()


def test_figures_tab_shows_the_recons_panel_ce(qtbot, tmp_path):
    """Panel CE written by the recon appears as a 'Panel CE' page."""
    import pytest
    from mrsi_pipeline.ui.imaging_tab import ImagingTab, _imaging_available
    if not _imaging_available():
        pytest.skip("imaging extra not installed")
    from PySide6.QtGui import QImage

    figs = tmp_path / "20099_figures"; figs.mkdir()
    img = QImage(8, 8, QImage.Format_RGB32); img.fill(0)
    img.save(str(figs / "demo_8_1_panelCE.png"))
    tab = ImagingTab()
    qtbot.addWidget(tab)
    tab.output_root_getter = lambda: tmp_path
    tab.exam_edit.setText("20099")
    tab._selected_scan_id = "demo_8_1"
    assert tab._panel_ce_page() is not None
    assert str(tab._ce_source).endswith("demo_8_1_panelCE.png")


def test_the_basis_list_is_the_standard_folder_without_backups(tmp_path, monkeypatch):
    """The GUI lists the .basis files of $MRSI_BASIS_DIR (else the default basis's
    folder), case-insensitively, and hides editor/backup files."""
    from mrsi_pipeline.recon.cli import basis_dir, list_basis_sets

    for name in ("b.basis", "A.BASIS", "c.basis~", "#c.basis#", ".hidden.basis",
                 "d.basis.bak", "notes.txt"):
        (tmp_path / name).write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "e.basis").write_text("x")
    monkeypatch.setenv("MRSI_BASIS_DIR", str(tmp_path))
    assert basis_dir() == tmp_path
    assert [f.name for f in list_basis_sets()] == ["A.BASIS", "b.basis"]
    assert list_basis_sets(tmp_path / "missing") == []


def test_the_basis_picker_starts_on_the_default_and_passes_a_choice(qtbot, tmp_path, monkeypatch):
    """🔑 Starts on the default (no --basis, RH 2026-11-18: a PRESS basis must not
    carry over); a listed or browsed basis goes to both the grid and SVS runs."""
    from mrsi_pipeline.ui.recon_tab import ReconTab

    other = tmp_path / "press_te35.basis"
    other.write_text("x")
    monkeypatch.setenv("MRSI_BASIS_DIR", str(tmp_path))
    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))
    assert tab.basis_combo.currentIndex() == 0 and tab.basis_path() == ""
    assert "--basis" not in tab.build_argv()
    tab.basis_combo.setCurrentIndex(tab.basis_combo.findData(str(other)))
    argv = tab.build_argv()
    assert argv[argv.index("--basis") + 1] == str(other)
    svs = tab.build_svs_argv()
    assert svs[svs.index("--basis") + 1] == str(other)

    elsewhere = tmp_path / "far" / "x.basis"
    elsewhere.parent.mkdir()
    elsewhere.write_text("x")
    monkeypatch.setattr("mrsi_pipeline.ui.recon_tab.QFileDialog.getOpenFileName",
                        lambda *a, **k: (str(elsewhere), ""))
    tab._browse_basis()
    assert tab.basis_path() == str(elsewhere)
    n = tab.basis_combo.count()
    tab._browse_basis()                      # the same file twice: one entry
    assert tab.basis_combo.count() == n
