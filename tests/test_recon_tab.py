"""Recon tab: defaults, and that they reflect what was measured.

The defaults are not conventional — Fermi and post-zerofill ECC are both ON —
so they are pinned here. A silent flip would change every number the tab
produces.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pytestqt")
pytest.importorskip("PySide6")

from mrsi_pipeline.recon.fermi import (
    DEFAULT_DIAMETER_PCT,
    DEFAULT_TRANSITION_PCT,
)
from mrsi_pipeline.ui.recon_tab import ReconTab


def test_defaults_match_the_measured_recommendation(qtbot):
    tab = ReconTab()
    qtbot.addWidget(tab)
    s = tab.settings()

    # Fermi on at 75/40 — the SNR / spatial-blurring trade. Sits at the minimum
    # of energy landing beyond one acquired voxel (2.1%); the old 90/10 was
    # dominated, paying PSF width for almost no sidelobe suppression.
    assert s["fermi"] is True
    assert (s["fermi_diameter"], s["fermi_transition"]) == (75.0, 40.0)
    assert s["fermi_legacy"] is False  # corrected form; legacy is for reproduction

    # The tab and the CLI must ship the same filter under the same name.
    assert (s["fermi_diameter"], s["fermi_transition"]) == (
        DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT)

    # The MATLAB's own geometry must be reachable from the controls, since it is
    # the comparison arm: 54.9% transition at a 16 matrix, 62.8% at 14.
    assert tab.fermi_transition.maximum() >= 62.8
    assert tab.fermi_diameter.minimum() <= 50.0

    # Post-zerofill ECC on, linear: ~2x N_eff at no lineshape cost.
    assert s["ecc_zf"] is True
    assert s["ecc_extrapolation"] == "linear"

    # Measured inert / a documented negative respectively.
    assert s["ecc"] is False
    assert s["prewhiten"] is False

    # The smooth ECC reference is the default since 2026-09-24; HSVD residual-water
    # removal is OFF by default since 2026-10-13.
    assert s["remove_water"] is False
    assert s["ecc_reference"] == "smooth"


def test_remove_water_flag_speaks_both_ways(qtbot):
    """The grid argv always carries an explicit flag, so a run never depends on
    the CLI default; the single-voxel argv (CLI default off) carries
    --remove-water only when the box is set. Unchecked by default (2026-10-13)."""
    tab = ReconTab()
    qtbot.addWidget(tab)

    assert "--no-remove-water" in tab.build_argv()
    assert "--remove-water" not in tab.build_argv()
    assert "--remove-water" not in tab.build_svs_argv()

    tab.remove_water_check.setChecked(True)
    assert "--remove-water" in tab.build_argv()
    assert "--no-remove-water" not in tab.build_argv()
    assert "--remove-water" in tab.build_svs_argv()


def test_gaba_nomm_box_drives_the_gaba_fit_flag(qtbot):
    """Off by default; the grid argv always names the GABA fit explicitly, and
    the setting round-trips through settings()/apply_settings()."""
    tab = ReconTab()
    qtbot.addWidget(tab)
    assert tab.settings()["gaba_nomm"] is False
    argv = tab.build_argv()
    assert argv[argv.index("--gaba-fit") + 1] == "default"
    tab.gaba_nomm_check.setChecked(True)
    argv = tab.build_argv()
    assert argv[argv.index("--gaba-fit") + 1] == "nomm"
    other = ReconTab()
    qtbot.addWidget(other)
    other.apply_settings(tab.settings())
    assert other.gaba_nomm_check.isChecked()


def test_workers_defaults_to_the_core_count(qtbot):
    """Fits scale near-linearly with cores (measured 10.7x on 18), so the
    default should saturate the machine — and the range must be able to reach
    it: the old max of 16 was below this host's core count."""
    import os

    tab = ReconTab()
    qtbot.addWidget(tab)
    assert tab.settings()["workers"] == (os.cpu_count() or 6)
    assert tab.workers_spin.maximum() >= (os.cpu_count() or 6)


def test_bias_study_switch_is_reachable(qtbot):
    """§3.11 needs post-ZF ECC off — it must be a visible control, not a rebuild."""
    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.ecc_zf_check.setChecked(False)
    assert tab.settings()["ecc_zf"] is False


def test_dependent_controls_grey_out(qtbot):
    tab = ReconTab()
    qtbot.addWidget(tab)

    tab.fermi_check.setChecked(False)
    assert not tab.fermi_diameter.isEnabled()
    assert not tab.fermi_transition.isEnabled()
    assert not tab.fermi_legacy.isEnabled()

    tab.fermi_check.setChecked(True)
    assert tab.fermi_diameter.isEnabled()

    tab.ecc_zf_check.setChecked(False)
    assert not tab.ecc_extrapolation.isEnabled()


def test_settings_round_trip(qtbot):
    """Recon settings must survive save/load — §3.8: two studies months apart
    are only comparable if their recon parameters are known."""
    tab = ReconTab()
    qtbot.addWidget(tab)
    wanted = {
        "fermi": True, "fermi_diameter": 75.0, "fermi_transition": 12.0,
        "fermi_legacy": True, "ecc_zf": False, "ecc": True,
        "ecc_extrapolation": "hold", "prewhiten": True, "workers": 3,
        "reuse": False,
    }
    tab.apply_settings(wanted)
    got = tab.settings()
    for key, value in wanted.items():
        assert got[key] == value, key


def test_argv_reflects_the_controls(qtbot, monkeypatch):
    """The tab drives the same CLI the terminal does — no parallel code path."""
    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText("/tmp/study")
    tab.ecc_zf_check.setChecked(False)
    tab.fermi_check.setChecked(False)

    captured = {}

    def fake_main(argv, progress=None):
        captured["argv"] = argv
        if progress:
            progress(0.5, "fitting")
        return 0

    monkeypatch.setattr("mrsi_pipeline.recon.cli.main", fake_main)
    with qtbot.waitSignal(tab.run_finished, timeout=5000):
        tab.run()

    argv = captured["argv"]
    assert "--no-fermi" in argv and "--no-ecc-zf" in argv
    assert "--data-dir" in argv and "/tmp/study" in argv
    # Fermi geometry is not passed when the filter is off.
    assert "--fermi-diameter" not in argv
    # The bar actually moved, and the run is marked finished.
    assert tab.progress.value() == 100
    assert tab.run_btn.isEnabled()


def test_gates_come_from_the_segmentation_tab(qtbot):
    """A gate change on the other page must reach the fit, not be silently lost."""
    from mrsi_pipeline.io.config import Gates

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText("/tmp/study")
    tab.gates_getter = lambda: Gates(
        tissue_threshold=0.25, metab_crlb_limit=20.0, denom_crlb_limit=5.0,
        gm_gate_enabled=True, gm_min=0.6,
    )

    argv = tab.build_argv()
    assert argv[argv.index("--tissue-threshold") + 1] == "0.25"
    assert argv[argv.index("--metab-crlb") + 1] == "20.0"
    assert argv[argv.index("--denom-crlb") + 1] == "5.0"
    assert "--gm-gate" in argv and argv[argv.index("--gm-min") + 1] == "0.6"
    assert "0.25" in tab.gates_summary()


def test_gates_default_when_the_tab_stands_alone(qtbot):
    from mrsi_pipeline.io.config import Gates

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText("/tmp/study")
    argv = tab.build_argv()
    # Whatever the default is, the tab must pass the *shared* one — a tab with
    # its own copy would fit to different gates than the rest of the pipeline.
    assert argv[argv.index("--denom-crlb") + 1] == str(Gates().denom_crlb_limit)
    assert "--gm-gate" not in argv


def test_a_flywheel_source_is_recognised_in_the_data_dir(qtbot, tmp_path):
    """Pointing the data dir at a Flywheel download shows what was detected,
    enables the SVS button (staged on run), and keys the scan id to the label."""
    import gzip
    import zipfile

    exam = 32599
    ed = tmp_path / "spectrowips" / "testcsi53" / str(exam) / "acq"
    ed.mkdir(parents=True)
    with zipfile.ZipFile(ed / f"{exam}_5_1_pfile.7.zip", "w") as z:
        z.writestr(f"{exam}_5_1_pfile.7/P88064.7.gz", gzip.compress(b"P"))

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(tmp_path / "spectrowips" / "testcsi53"))

    assert "flywheel" in tab.source_label.text()
    assert "testcsi53" in tab.source_label.text()
    assert tab.svs_btn.isEnabled()                 # source enables SVS too
    assert tab.scan_id_edit.text() == "testcsi53"  # keyed to the study label


def test_a_multi_subject_dump_shows_a_subject_picker(qtbot, tmp_path):
    """A spectrowips dump with several subjects offers a picker; choosing one
    points the data dir at that subject/exam and loads it as a single study."""
    import gzip
    import zipfile

    sw = tmp_path / "spectrowips"
    for subj, exam in [("testcsi53", 32599), ("testcsi40", 25986)]:
        ed = sw / subj / str(exam) / "acq"
        ed.mkdir(parents=True)
        with zipfile.ZipFile(ed / f"{exam}_5_1_pfile.7.zip", "w") as z:
            z.writestr(f"{exam}_5_1_pfile.7/P1.7.gz", gzip.compress(b"P"))

    tab = ReconTab()
    qtbot.addWidget(tab)
    tab.data_dir_edit.setText(str(sw))

    assert not tab.subject_combo.isHidden()
    assert tab.subject_combo.count() == 2
    assert "choose a subject" in tab.source_label.text()

    # choosing a subject drills in
    i = next(k for k in range(tab.subject_combo.count())
             if "testcsi53" in tab.subject_combo.itemText(k))
    tab._on_subject_chosen(i)
    assert tab.data_dir_edit.text().endswith("testcsi53/32599")
    assert tab.subject_combo.isHidden()                # now a single study
    assert "flywheel" in tab.source_label.text() and "testcsi53" in tab.source_label.text()


def test_ratio_priors_box_speaks_both_ways(qtbot):
    """Metabolite soft constraints off by default (0.11.7); both argvs always carry an
    explicit --ratio-priors / --no-ratio-priors, so a run never depends on the CLI default."""
    tab = ReconTab()
    qtbot.addWidget(tab)
    assert tab.settings()["ratio_priors"] is False
    assert "--no-ratio-priors" in tab.build_argv() and "--ratio-priors" not in tab.build_argv()
    assert "--no-ratio-priors" in tab.build_svs_argv()

    tab.ratio_priors_check.setChecked(True)
    assert "--ratio-priors" in tab.build_argv() and "--no-ratio-priors" not in tab.build_argv()
    assert "--ratio-priors" in tab.build_svs_argv()

    tab.apply_settings({"ratio_priors": False})
    assert not tab.ratio_priors_check.isChecked()
