"""The progress bar is driven by parsing FastSurfer's log, so pin the parse.

FastSurfer is not installed on every machine that runs these tests, and a real
run is minutes long, so the subprocess is a shell script emitting the same lines.
That is the right level: what can break here is the *parsing*, not FastSurfer.
"""

from __future__ import annotations

import pytest

from mrsi_pipeline.segmentation.fastsurfer import (
    PLANES_END,
    PLANES_START,
    _run_streaming,
)

#: Real shapes, transcribed from an actual run: milestones go to stdout with a
#: logging prefix, tqdm's bar to stderr ending in \r rather than \n.
#:
#: ⚠️ The first four lines are the trap, and they are real. FastSurfer announces
#: its view-aggregation device and saves the *conformed* image during setup,
#: before any prediction runs. Matching those at face value drove the bar to
#: 85 % in the first second, after which it fell back to 4 %. The planes also
#: come out coronal, sagittal, axial — not in the order one would guess.
FAKE_LOG = r"""
printf '[INFO: run_prediction.py:  235]: Running view aggregation on cpu\n'
printf '[INFO: run_prediction.py:  314]: Successfully loaded image.\n'
printf '[INFO: run_prediction.py:  324]: Conforming image...\n'
printf '[INFO: run_prediction.py:  332]: Saving conformed image to conf.mgz...\n'
printf '[INFO: run_prediction.py:  385]: Run coronal prediction\n'
printf '  8%%|#         | 1/12 [00:01<00:12,  1.1batch/s]\r' >&2
printf ' 50%%|#####     | 6/12 [00:05<00:05,  1.1batch/s]\r' >&2
printf '100%%|##########| 12/12 [00:11<00:00,  1.1batch/s]\n' >&2
printf '[INFO: run_prediction.py:  385]: Run sagittal prediction\n'
printf ' 50%%|#####     | 6/12 [00:05<00:05,  1.1batch/s]\r' >&2
printf '[INFO: run_prediction.py:  385]: Run axial prediction\n'
printf ' 50%%|#####     | 6/12 [00:05<00:05,  1.1batch/s]\r' >&2
printf '[INFO: run_prediction.py:  235]: Running view aggregation on cpu\n'
printf '[INFO: run_prediction.py:  436]: Successfully saved image as out.mgz.\n'
"""


def _run() -> list[tuple[float, str]]:
    seen: list[tuple[float, str]] = []
    code, log = _run_streaming(["sh", "-c", FAKE_LOG], None, None, 60,
                               lambda f, stage: seen.append((f, stage)))
    assert code == 0
    return seen


def test_progress_is_monotonic_and_bounded():
    """A bar that goes backwards is worse than no bar."""
    seen = _run()
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions)
    assert all(0.0 <= f <= 1.0 for f in fractions)


def test_each_plane_advances_the_bar():
    """Three planes are most of the runtime, so each must move the bar."""
    seen = _run()
    starts = [f for f, stage in seen if "plane (" in stage]
    assert len(starts) == 3
    span = (PLANES_END - PLANES_START) / 3.0
    assert starts == pytest.approx([PLANES_START + span * i for i in range(3)])


def test_batches_move_the_bar_inside_a_plane():
    """Without this the bar sits still for ~36 s and reads as a hang."""
    seen = _run()
    within = [f for f, stage in seen if "6/12" in stage]
    assert within, "no per-batch progress was reported"
    span = (PLANES_END - PLANES_START) / 3.0
    # Half way through the first plane.
    assert within[0] == pytest.approx(PLANES_START + span * 0.5)


def test_the_tail_is_reported():
    """Aggregation and writing are the rest; the bar must not stop at 80 %."""
    seen = _run()
    stages = [stage for _, stage in seen]
    assert any("aggregating" in s for s in stages)
    assert any("writing" in s for s in stages)
    assert seen[-1][0] >= PLANES_END


def test_the_log_is_captured_as_well_as_parsed():
    """Streaming must not cost the log — it is what a failure is diagnosed from."""
    code, log = _run_streaming(["sh", "-c", FAKE_LOG], None, None, 60, None)
    assert code == 0
    assert "Run sagittal prediction" in log
    assert "Successfully saved image" in log


def test_tqdm_redraws_stay_out_of_the_log():
    """One bar rewritten ~770 times would bury the milestones."""
    code, log = _run_streaming(["sh", "-c", FAKE_LOG], None, None, 60, None)
    assert code == 0
    assert "batch/s" not in log
    assert "Conforming image" in log


def test_batch_progress_is_throttled_to_whole_percent():
    """~770 updates to move a bar 75 % is cost with nothing to show for it."""
    seen = _run()
    batches = [int(round(100 * f)) for f, stage in seen if "—" in stage]
    assert len(batches) == len(set(batches)), "a batch percent was reported twice"


def test_milestones_bypass_the_throttle():
    """A plane can start at the percent the previous one ended on.

    There the *label* is the information: throttling on the number alone loses
    "predicting sagittal plane" and leaves a stale stage on screen.
    """
    seen = _run()
    stages = [stage for _, stage in seen]
    for plane in ("axial", "coronal", "sagittal"):
        assert any(plane in s for s in stages), f"lost the {plane} milestone"


def test_setup_chatter_does_not_jump_the_bar():
    """FastSurfer's setup lines must not be read as the tail of the run.

    It announces its view-aggregation device and saves the *conformed* image
    before predicting anything. Taken at face value the bar reached 85 % in the
    first second and then retreated to 4 % — found on a real run, not in review.
    """
    seen = _run()
    first_plane_at = next(i for i, (_, s) in enumerate(seen) if "coronal" in s)
    assert first_plane_at > 0, "no setup stage was reported at all"
    assert all(f <= PLANES_START for f, _ in seen[:first_plane_at]), \
        "a setup line advanced the bar into the prediction range"


def test_segment_writes_panel_e_into_the_figures_directory(tmp_path, monkeypatch):
    """Panel E comes out of the segmentation step, beside the other panels.

    Drawn here for the same reason panel C is drawn by the recon: this is the
    step that has the labels. Produced only from the imaging tab, the check that
    the anatomy being counted is where the spectra are sampled would exist only
    if someone thought to go and look — and it checks the projection just
    written. The renderer is stubbed; what is under test is where it lands.
    """
    import argparse
    from pathlib import Path

    from mrsi_pipeline.cli import segment

    study = tmp_path / "study"
    (study / "32599_2_1.dicom").mkdir(parents=True)
    out_dir = tmp_path / "out"
    seen = {}

    class FakeFig:
        def savefig(self, path, **kwargs):
            seen["out"] = Path(path)
            Path(path).write_bytes(b"")

    monkeypatch.setattr("mrsi_pipeline.imaging.figures.render_panel_E",
                        lambda *a, **k: (FakeFig(), {}))
    monkeypatch.setattr("mrsi_pipeline.imaging.dicom.load_dicom_series",
                        lambda d: object())

    # ⚠️ Mirror the real parser's fields. A Namespace missing one raises
    # AttributeError inside a best-effort handler that reports "panel E
    # skipped" — so an incomplete fake here hides exactly the class of bug this
    # test exists to catch (a missing --fastsurfer is how panel E failed on the
    # server while the segmentation itself succeeded).
    args = argparse.Namespace(t1=study / "32599_2_1.dicom", data_dir=study,
                              no_panel_e=False, fastsurfer=None)
    segment._render_panel_e(args, object(), object(), out_dir, "testcsi53")

    assert seen["out"] == out_dir / "32599_figures" / "32599_panelE.png", \
        "panel E was skipped -- check the captured stderr for the reason"


def test_segment_only_runs_fastsurfer_and_skips_projection(tmp_path, monkeypatch):
    """Panel 1's --segment-only: FastSurfer on the study, no projection and no
    P-file needed. Projecting per series is Panel 2's job."""
    from mrsi_pipeline.cli import segment

    calls = {"fs": 0, "proj": 0}

    def fake_fs(args, out_dir, scan_id, progress):
        calls["fs"] += 1
        return tmp_path / "labels.mgz"

    monkeypatch.setattr(segment, "_run_fastsurfer", fake_fs)
    monkeypatch.setattr("mrsi_pipeline.segmentation.project.project_study",
                        lambda *a, **k: calls.__setitem__("proj", calls["proj"] + 1))

    study = tmp_path / "study"
    (study / "20061_4_1_pfile.7").mkdir(parents=True)
    (study / "20061_4_1_pfile.7" / "P1.7").write_bytes(b"")

    code = segment.main(["--data-dir", str(study), "--out-dir", str(tmp_path / "out"),
                         "--scan-id", "s01", "--segment-only"])
    assert code == 0
    assert calls["fs"] == 1 and calls["proj"] == 0


def _segment_only_study(tmp_path):
    study = tmp_path / "study"
    (study / "20061_4_1_pfile.7").mkdir(parents=True)
    (study / "20061_4_1_pfile.7" / "P1.7").write_bytes(b"")
    return study


def test_segment_cli_prints_progress_by_default(tmp_path, monkeypatch, capsys):
    """The command line -- and the web Segment job that captures this subprocess's
    stderr -- shows FastSurfer's milestones instead of sitting silent for minutes."""
    from mrsi_pipeline.cli import segment

    def fake_fs(args, out_dir, scan_id, progress):
        progress(0.34, "predicting coronal plane (1 of 3)")
        return tmp_path / "labels.mgz"

    monkeypatch.setattr(segment, "_run_fastsurfer", fake_fs)
    code = segment.main(["--data-dir", str(_segment_only_study(tmp_path)),
                         "--out-dir", str(tmp_path / "out"), "--scan-id", "s01",
                         "--segment-only"])
    err = capsys.readouterr().err
    assert code == 0
    assert "predicting coronal plane (1 of 3)" in err and "%]" in err


def test_segment_cli_quiet_suppresses_progress(tmp_path, monkeypatch, capsys):
    from mrsi_pipeline.cli import segment

    def fake_fs(args, out_dir, scan_id, progress):
        progress(0.5, "predicting coronal plane (1 of 3)")
        return tmp_path / "labels.mgz"

    monkeypatch.setattr(segment, "_run_fastsurfer", fake_fs)
    code = segment.main(["--data-dir", str(_segment_only_study(tmp_path)),
                         "--out-dir", str(tmp_path / "out"), "--scan-id", "s01",
                         "--segment-only", "--quiet"])
    assert code == 0
    assert "%]" not in capsys.readouterr().err


def test_completed_fits_lists_one_per_fitted_acquisition(tmp_path):
    from mrsi_pipeline.io.config import completed_fits

    for name in ("base_4_1", "base_4_2", "base_5"):
        (tmp_path / f"{name}_r_subcort.csv").write_text("x\n")
    (tmp_path / "notes.txt").write_text("ignore")
    assert completed_fits(tmp_path) == ["base_4_1", "base_4_2", "base_5"]


def test_completed_fits_filters_to_one_study_by_base(tmp_path):
    """The output root is shared across studies, so the pickers must restrict to
    the study on screen (base / base_<ident>), not list every study's fits."""
    from mrsi_pipeline.io.config import completed_fits

    for name in ("troyX_4_1", "troyX_4_2", "cniY_4", "cniY_6"):
        (tmp_path / f"{name}_r_subcort.csv").write_text("x\n")
    assert completed_fits(tmp_path, base="troyX") == ["troyX_4_1", "troyX_4_2"]
    assert completed_fits(tmp_path, base="cniY") == ["cniY_4", "cniY_6"]
    # a base that is a prefix of another study's name must not leak it
    (tmp_path / "cni_9_r_subcort.csv").write_text("x\n")
    assert completed_fits(tmp_path, base="cni") == ["cni_9"]  # not cniY_*


def test_panel_e_failure_does_not_fail_the_projection(tmp_path, monkeypatch, capsys):
    """The .txt files are the deliverable; the figure is evidence for them.

    A missing matplotlib or an unreadable T1 must not throw away a projection
    that succeeded.
    """
    import argparse

    from mrsi_pipeline.cli import segment

    study = tmp_path / "study"
    (study / "32599_2_1.dicom").mkdir(parents=True)

    def boom(*a, **k):
        raise RuntimeError("no matplotlib")

    monkeypatch.setattr("mrsi_pipeline.imaging.figures.render_panel_E", boom)

    args = argparse.Namespace(t1=study / "32599_2_1.dicom", data_dir=study,
                              no_panel_e=False)
    segment._render_panel_e(args, object(), object(), tmp_path / "out", "testcsi53")
    assert "panel E skipped" in capsys.readouterr().err
