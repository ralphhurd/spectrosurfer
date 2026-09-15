

def test_scan_id_carries_the_series_and_both_tabs_agree(qtbot, tmp_path):
    """⚠️ The scan id IS the filename. If it does not move with the series,
    two grids write the same <scan>_percentages_*.txt and the second silently
    replaces the first -- then a 99-row region file meets a 165-voxel grid.

    Three places fill this field: both tabs and app._autofill_ids. The last of
    them was the bare directory name, which undid the other two.
    """
    from mrsi_pipeline.ui.app import AppWindow

    study = tmp_path / "twoseries"
    (study / "9001_4_1_pfile.7").mkdir(parents=True)
    (study / "9001_8_1_pfile.7").mkdir(parents=True)
    (study / "9001_4_1_pfile.7" / "P1.7").write_bytes(b"")
    (study / "9001_8_1_pfile.7" / "P2.7").write_bytes(b"")

    w = AppWindow()
    qtbot.addWidget(w)
    w.anatomy.data_dir_edit.setText(str(study))

    def ids():
        a, r = w.anatomy.build_argv(), w.recon.build_argv()
        get = lambda v, f: v[v.index(f) + 1] if f in v else None
        return (get(a, "--scan-id"), get(a, "--series"),
                get(r, "--scan-id"), get(r, "--series"))

    if w.recon.series_combo.count() >= 2:
        w.recon.series_combo.setCurrentIndex(1)
        a_id, a_s, r_id, r_s = ids()
        assert a_id == r_id, "the two tabs must write the same study"
        assert a_s == r_s, "and project onto the series they fit"
        assert a_id.endswith(f"_{a_s}"), "the id must carry the series"


def test_a_single_series_study_keeps_its_plain_name(qtbot, tmp_path):
    """No suffix where there is nothing to disambiguate -- existing studies
    must keep exactly the filenames they already have."""
    from mrsi_pipeline.io.config import effective_scan_id

    study = tmp_path / "oneseries"
    (study / "9002_5_1_pfile.7").mkdir(parents=True)
    (study / "9002_5_1_pfile.7" / "P1.7").write_bytes(b"")
    assert effective_scan_id(study, 5) == "oneseries"
    assert effective_scan_id(study) == "oneseries"


def test_results_follows_the_series_too(qtbot, tmp_path):
    """⚠️ EVERY tab that names the study, not just Anatomy.

    Results looks the study CSV up by scan id and validates its grid against
    the P-file. Left on the default series it did both wrong: it opened
    <scan>_4_r_subcort.csv (or, via the handed-over path, series 8's CSV under
    series 4's name) and then compared a 15x11 grid to a 9x11 geometry.
    """
    from mrsi_pipeline.ui.app import AppWindow

    study = tmp_path / "many"
    for s in (4, 8):
        d = study / f"9003_{s}_1_pfile.7"
        d.mkdir(parents=True)
        (d / f"P{s}.7").write_bytes(b"")

    w = AppWindow()
    qtbot.addWidget(w)
    w.anatomy.data_dir_edit.setText(str(study))
    if w.recon.series_combo.count() < 2:
        return
    w.recon.series_combo.setCurrentIndex(w.recon.series_combo.findData(8))

    ids = {w.anatomy.scan_id_edit.text(), w.recon.scan_id_edit.text(),
           w.segmentation.scan_id_edit.text()}
    assert len(ids) == 1, f"all three tabs must name one study, got {ids}"
    assert ids.pop().endswith("_8")


def test_a_stale_csv_cannot_survive_a_series_change(qtbot, tmp_path):
    """⚠️ recon_csv() prefers the handed-over path over the scan id, so a CSV
    left from the previous series still exists and still opens -- Results would
    show the WRONG study rather than fail, which is worse than crashing."""
    from mrsi_pipeline.ui.app import AppWindow

    study = tmp_path / "many2"
    for s in (4, 8):
        d = study / f"9004_{s}_1_pfile.7"
        d.mkdir(parents=True)
        (d / f"P{s}.7").write_bytes(b"")

    w = AppWindow()
    qtbot.addWidget(w)
    w.anatomy.data_dir_edit.setText(str(study))
    if w.recon.series_combo.count() < 2:
        return
    stale = tmp_path / "stale_r_subcort.csv"
    stale.write_text("Col ,Row \n")
    w.segmentation.csv_path = stale
    w.recon.series_combo.setCurrentIndex(w.recon.series_combo.findData(8))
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

    assert tab.ecc_per_coil_check.isChecked()
    assert not tab.ecc_lipid_check.isChecked()
    argv = tab.build_argv()
    assert "--no-ecc-per-coil" not in argv
    assert "--ecc-lipid-limit" not in argv


def test_unchecking_per_coil_ecc_passes_the_NEGATIVE_flag(qtbot, tmp_path):
    """🔑 Omitting the flag would now mean "use the default", which is ON.

    Before per-coil ECC became the default the box worked by ADDING
    --ecc-per-coil. Left that way the unchecked box would emit nothing and so
    do nothing -- a control that silently stopped controlling anything.
    """
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))
    tab.ecc_per_coil_check.setChecked(False)
    assert "--no-ecc-per-coil" in tab.build_argv()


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
    acquisitions are prescribed independently. The grid's box defaults ON, so
    inheriting it would silently turn per-coil ECC on for every single-voxel
    run — a setting the user never touched, from a different reference.

    ``--ecc-lipid-limit``, Fermi, prewhitening and workers stay out entirely:
    those are k-space and grid concepts a single voxel does not have.
    """
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path))

    assert tab.ecc_per_coil_check.isChecked()      # the GRID default is on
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
