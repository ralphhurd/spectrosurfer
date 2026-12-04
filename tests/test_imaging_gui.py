"""Imaging tab + exam discovery (gated on the reference exam data + imaging deps)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

DATA = Path(os.environ.get("MRSI_TEST_IMAGES_EXAM", "/Users/ralphh/Desktop/mrsi_data/testcsi_test"))
EXAM = "32599"

_has_exam = (DATA / f"{EXAM}_2_1.dicom").exists() and (DATA / f"{EXAM}_5_1_pfile.7").exists()


@pytest.mark.skipif(not _has_exam, reason=f"exam {EXAM} not found under {DATA}")
def test_discover_exam_inputs():
    pytest.importorskip("pydicom")
    from mrsi_pipeline.imaging.discover import discover_exam_inputs

    ex = discover_exam_inputs(DATA, EXAM)
    assert ex.missing() == []
    assert ex.t1.name.endswith(".dicom")
    assert ex.pfile.name.startswith("P") and ex.pfile.suffix == ".7"
    assert "hos" in ex.phase_candidates[0].description.lower() or ex.phase is not None


def test_is_phase_recognizes_shim_and_hos_labels():
    """GE builds label the HOS B0 field map variously: HOS/HOSpatch, or just
    'Shim' (the slaser_csf_null protocol). All must be recognized; ordinary
    anatomy must not."""
    from mrsi_pipeline.imaging.discover import _is_phase

    for desc in ("GE HOSpatch FOV28", "GE HOS FOV28", "Shim", "B0map", "field map"):
        assert _is_phase(desc), desc
    for desc in ("3D T1 FSPGR BRAVO", "LOCALIZER", "T2 anatomy", "slaser_null_csf_svs"):
        assert not _is_phase(desc), desc


def test_default_gui_output_dir():
    from pathlib import Path

    pytest.importorskip("PySide6")                 # ui/ imports Qt

    from mrsi_pipeline.ui.imaging_tab import default_gui_output_dir

    # One fixed, syncable location regardless of where the source study sits.
    expected = str(Path.home() / "Desktop" / "GUI_output")
    assert default_gui_output_dir("/Users/x/Desktop/mrsi_data/testcsi_test") == expected
    assert default_gui_output_dir("") == expected


def test_discover_returns_missing_for_empty(tmp_path):
    pytest.importorskip("pydicom")
    from mrsi_pipeline.imaging.discover import discover_exam_inputs

    ex = discover_exam_inputs(tmp_path, "99999")
    assert set(ex.missing()) == {"t1", "phase", "pfile"}


@pytest.mark.skipif(not _has_exam, reason=f"exam {EXAM} not found under {DATA}")
def test_imaging_tab_render(qtbot):
    pytest.importorskip("spec2nii")
    from mrsi_pipeline.ui.imaging_tab import ImagingTab, _imaging_available

    if not _imaging_available():
        pytest.skip("imaging extra not installed")

    tab = ImagingTab()
    qtbot.addWidget(tab)
    tab.dir_edit.setText(str(DATA))
    tab.exam_edit.setText(EXAM)
    ex = tab.discover()
    assert ex is not None and not ex.missing()

    tab.render()
    assert tab._result is not None
    assert tab.fig_tabs.count() == 4  # A, B, D, Phase stats
    assert tab.fig_tabs.tabText(3) == "Phase stats"
    assert tab.export_btn.isEnabled()
    assert tab._result.stats is not None and len(tab._result.stats) > 0


def test_figures_defaults_and_compact_controls(qtbot):
    """The 3x3 boxes default off (RH, 2026-10-05), and window/level lives in the
    Render options box rather than a group of its own."""
    pytest.importorskip("matplotlib")
    from PySide6.QtWidgets import QGroupBox

    from mrsi_pipeline.ui.imaging_tab import ImagingTab

    tab = ImagingTab()
    qtbot.addWidget(tab)
    assert tab.macro_check.isChecked() is False
    assert tab.subvox_check.isChecked() is True
    titles = [b.title() for b in tab.findChildren(QGroupBox)]
    assert titles == ["Inputs (data directory + exam number)", "Render options"]


def test_a_base_named_fit_finds_its_pfile_from_its_manifest(qtbot, tmp_path):
    """A fit named by the bare base (testcsi53, no series ident) used to fall back
    to the Recon tab's first ticked series and draw a single voxel's box in panel
    A. Its recon manifest names the P-file it was made from."""
    import json

    from mrsi_pipeline.ui.imaging_tab import ImagingTab

    root = tmp_path / "out"
    root.mkdir()
    (root / "testcsi53_recon_manifest.json").write_text(
        json.dumps({"pfile": "/somewhere/else/32599_5_1_pfile.7/P88064.7"}))
    staged = [("5", tmp_path / "32599_5_1_pfile.7" / "P88064.7"),
              ("7", tmp_path / "32599_7_1_pfile.7" / "P90000.7")]
    tab = ImagingTab()
    qtbot.addWidget(tab)
    tab.output_root_getter = lambda: root
    assert tab._manifest_pfile("testcsi53", staged) == staged[0][1]
    assert tab._manifest_pfile("testcsi99", staged) is None      # no manifest


def test_choosing_another_fit_redraws_panels_from_its_own_pfile(qtbot, tmp_path, monkeypatch):
    """Choosing another completed fit used to swap only panel C, so an export filed the
    first series' panels A/B/D/E under the new scan id (testcsi56_16 got series 10's
    box; RH, 2026-12-02). Now a different acquisition triggers a redraw, and the same
    one only swaps panel C."""
    import mrsi_pipeline.io.sources as sources
    from mrsi_pipeline.ui.imaging_tab import ImagingTab

    tab = ImagingTab()
    qtbot.addWidget(tab)
    tab.dir_edit.setText(str(tmp_path))
    monkeypatch.setattr(sources, "resolve_data_dir", lambda d: (None, tmp_path, None))
    pf = {"s_10": tmp_path / "10.7", "s_16": tmp_path / "16.7"}
    monkeypatch.setattr(tab, "_selected_pfile", lambda staged: pf.get(tab._selected_scan_id))
    monkeypatch.setattr(tab, "_fit_zerofill", lambda: None)
    calls = []
    monkeypatch.setattr(tab, "render", lambda: calls.append("render"))
    monkeypatch.setattr(tab, "_replace_panel_c", lambda: calls.append("panel C"))
    tab._result = object()
    tab._vol_key = (str(pf["s_10"]), "t1", "phase", True, None)
    tab.fit_combo.addItems(["s_10", "s_16"])

    tab._on_fit_chosen(0)                     # the acquisition already drawn
    assert calls == ["panel C"]
    tab._on_fit_chosen(1)                     # another acquisition: redraw A/B/D/E
    assert calls == ["panel C", "render"] and tab._exam is None
