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


def test_default_gui_output_dir():
    from mrsi_pipeline.ui.imaging_tab import default_gui_output_dir

    # A study under mrsi_data -> GUI_out is a sibling of mrsi_data (input tree stays clean).
    assert default_gui_output_dir("/Users/x/Desktop/mrsi_data/testcsi_test") == \
        "/Users/x/Desktop/GUI_out"
    # Shallow / empty paths still yield a usable GUI_out.
    assert default_gui_output_dir("").endswith("/GUI_out")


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
