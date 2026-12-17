"""The display / drawing reference series (imaging.reference, RH 2026-12-14).

Synthetic DICOM series of one "exam": a T1, a FLAIR and a localizer. The FLAIR shares
the T1's frame of reference (same study key in the writer); a series written under
another study key is another frame and must be refused.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pydicom")

from mrsi_pipeline.imaging import reference as R  # noqa: E402
from mrsi_pipeline.imaging.discover import _is_reference_candidate, discover_exam_inputs  # noqa: E402
from mrsi_pipeline.synthetic.dicom import write_series  # noqa: E402

AFFINE = np.diag([2.0, 2.0, 3.0, 1.0])


def _vol(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(10, 1000, size=(8, 8, 4))


@pytest.fixture()
def exam(tmp_path: Path) -> Path:
    d = tmp_path / "study"
    write_series(_vol(1), AFFINE, d / "123_2_1.dicom", series_description="T1w 1mm",
                 series_number=2)
    write_series(_vol(2), AFFINE, d / "123_7_1.dicom", series_description="Ax T2 FLAIR",
                 series_number=7)
    write_series(_vol(3), AFFINE, d / "123_1_1.dicom", series_description="3Plane Loc fgre",
                 series_number=1)
    return d


def test_candidate_filter_words():
    assert not _is_reference_candidate("3Plane Loc fgre")
    assert not _is_reference_candidate("Processed Images - axial")
    assert not _is_reference_candidate("ASSET calibration")
    for ok in ("T1w 1mm", "Ax T2 FLAIR", "Sag CUBE T1 post", "Ax T2 blocks"):
        assert _is_reference_candidate(ok), ok


def test_discovery_lists_image_series_not_localizers(exam):
    ex = discover_exam_inputs(exam, "123")
    assert ex.t1.name == "123_2_1.dicom"
    assert [s.path.name for s in ex.series] == ["123_2_1.dicom", "123_7_1.dicom"]


def test_reference_json_round_trip_and_reset(exam, tmp_path):
    ex = discover_exam_inputs(exam, "123")
    flair = next(s for s in ex.series if "FLAIR" in s.description)
    choice = R.choice_for(flair)
    assert choice.series_uid and choice.frame_uid
    out = tmp_path / "out"
    R.write_reference(out, "study", choice)
    assert R.read_reference(out, "study") == choice
    # a series-suffixed scan id finds the study-level (base) file
    assert R.read_reference(out, "study_8") == choice
    # two acquisitions of one series: <base>_<series>_<n>, base ending in digits
    R.write_reference(out, "troy_9_18_26", choice)
    assert R.read_reference(out, "troy_9_18_26_8_1") == choice
    R.write_reference(out, "study", None)
    assert R.read_reference(out, "study") is None
    assert R.read_reference(None, "study") is None


def test_resolve_by_folder_then_by_uid_after_restaging(exam):
    ex = discover_exam_inputs(exam, "123")
    flair = next(s for s in ex.series if "FLAIR" in s.description)
    choice = R.choice_for(flair)
    assert R.resolve(ex, choice) == flair.path
    shutil.move(str(flair.path), str(exam / "123_9_1.dicom"))
    ex2 = discover_exam_inputs(exam, "123")
    assert R.resolve(ex2, choice).name == "123_9_1.dicom"
    assert R.resolve(ex2, None) is None


def test_other_frame_of_reference_is_refused(exam, tmp_path):
    ex = discover_exam_inputs(exam, "123")
    flair = next(s for s in ex.series if "FLAIR" in s.description)
    R.check_frame(ex.t1, flair.path)            # same exam: fine
    R.check_frame(ex.t1, ex.t1)
    other = write_series(_vol(4), AFFINE, tmp_path / "other" / "9_3_1.dicom",
                         series_description="Ax T2 FLAIR", study_key="another session")
    with pytest.raises(R.ReferenceMismatch):
        R.check_frame(ex.t1, other)


def test_window_is_t1_auto_only_for_a_t1(exam):
    ex = discover_exam_inputs(exam, "123")
    flair = next(s for s in ex.series if "FLAIR" in s.description)
    assert R.display_clip(ex, None) is None
    assert R.display_clip(ex, ex.t1) is None
    assert R.display_clip(ex, flair.path) == R.NON_T1_CLIP


def test_multi_echo_series_loads_the_first_echo_magnitude(tmp_path):
    import pydicom

    echoes = {1: _vol(11), 2: _vol(12)}
    combined = tmp_path / "123_5_1.dicom"
    combined.mkdir()
    for e, data in echoes.items():
        part = write_series(data, AFFINE, tmp_path / f"e{e}", series_description="FSPGR ME",
                            series_number=5)
        for f in sorted(part.glob("*.dcm")):
            ds = pydicom.dcmread(f)
            ds.EchoNumbers = e
            ds.ImageType = ["ORIGINAL", "PRIMARY", "M"]
            ds.SOPInstanceUID = pydicom.uid.generate_uid()
            ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
            ds.save_as(combined / f"e{e}_{f.name}", enforce_file_format=True)
    vol = R.load_reference_volume(combined)
    single = R.load_reference_volume(write_series(echoes[1], AFFINE, tmp_path / "ref1"))
    np.testing.assert_allclose(vol.data, single.data)


def test_figures_cli_reads_the_study_reference(exam, tmp_path, capsys):
    from mrsi_pipeline.imaging.cli import _reference_series

    ex = discover_exam_inputs(exam, "123")
    flair = next(s for s in ex.series if "FLAIR" in s.description)
    out = tmp_path / "out"
    args = argparse.Namespace(reference_series=None, data_dir=exam, out_dir=out,
                              scan_id="study", exam="123")
    assert _reference_series(args, ex.t1) == (ex.t1, None)          # no choice: the T1
    R.write_reference(out, "study", R.choice_for(flair))
    assert _reference_series(args, ex.t1) == (flair.path, R.NON_T1_CLIP)
    assert "reference image" in capsys.readouterr().err
    args.reference_series = ex.t1                                     # explicit override
    assert _reference_series(args, ex.t1) == (ex.t1, None)


def test_anatomy_tab_picks_and_saves_the_reference(qtbot, exam, tmp_path):
    """The Anatomy tab lists the exam's series, saves the pick with the study, and the
    Figures tab reads it; picking the T1 again removes the file."""
    from mrsi_pipeline.ui.app import AppWindow

    win = AppWindow()
    qtbot.addWidget(win)
    out = tmp_path / "GUI_out"
    win.recon.out_dir_edit.setText(str(out))
    win.anatomy.data_dir_edit.setText(str(exam))
    win.anatomy.scan_id_edit.setText("study")
    combo = win.anatomy.reference_combo
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert labels[0] == "T1 (default)"
    assert any("Ax T2 FLAIR" in t for t in labels)
    assert not any("Loc" in t for t in labels)
    i = next(i for i, t in enumerate(labels) if "FLAIR" in t)
    combo.setCurrentIndex(i)
    win.anatomy._on_reference_picked(i)
    saved = R.read_reference(out, "study")
    assert saved is not None and saved.description == "Ax T2 FLAIR"
    assert win.imaging.reference_getter() == saved
    win.anatomy._on_reference_picked(0)
    assert R.read_reference(out, "study") is None
    assert win.imaging.reference_getter() is None
    assert win.minimumSizeHint().width() < 1000
