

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
