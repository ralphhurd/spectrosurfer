"""``mrsi-bias``'s argument surface. The arms themselves are tested elsewhere."""

from __future__ import annotations

import pytest

from mrsi_pipeline.sim.cli import build_parser, main


def test_an_arm_must_be_named():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


@pytest.mark.parametrize("arm", ["grid", "arm1", "arm2", "arm3"])
def test_every_arm_is_reachable(arm):
    extra = ["--data-dir", "d"] if arm == "arm3" else []
    args = build_parser().parse_args(
        [arm, "--truth", "t.COORD", "--out-dir", "o"] + extra)
    assert args.arm == arm


def test_the_defaults_reproduce_the_published_runs():
    """A re-run should reproduce, not re-explore."""
    arm1 = build_parser().parse_args(["arm1", "--truth", "t", "--out-dir", "o"])
    assert arm1.replicates == 8
    # Arm 1 as published used a uniform field; the ECC-relevant settings are
    # opt-in so the headline run is not silently changed.
    assert arm1.b0_sd_hz == 0.0 and arm1.eddy_scale == 0.0
    arm3 = build_parser().parse_args(
        ["arm3", "--truth", "t", "--out-dir", "o", "--data-dir", "d"])
    assert arm3.replicates == 6


def test_the_acquisition_field_defaults_to_the_study_not_the_basis():
    """ppm is the link between two scanners; using the basis' field is the
    error this default exists to prevent."""
    args = build_parser().parse_args(["arm2", "--truth", "t", "--out-dir", "o"])
    assert args.hzppm == pytest.approx(127.798625)
    assert args.hzppm != pytest.approx(127.765091)      # the basis' value


def test_avg_subvoxels_is_off_by_default_and_opt_in():
    """The 25-sub-voxel avg_of_fits estimator is 25x the fits, so it is opt-in."""
    off = build_parser().parse_args(["arm2", "--truth", "t", "--out-dir", "o"])
    assert off.avg_subvoxels is False
    on = build_parser().parse_args(
        ["arm2", "--truth", "t", "--out-dir", "o", "--avg-subvoxels"])
    assert on.avg_subvoxels is True


def test_a_noiseless_run_is_refused(tmp_path):
    """Not a null test — the spline overfits and invents a residual that
    vanishes at realistic SNR (Glu +5.4%, Gln +42.6% when it was believed)."""
    code = main(["arm1", "--truth", str(tmp_path / "t.COORD"),
                 "--out-dir", str(tmp_path), "--replicates", "0"])
    assert code == 2


def test_arm3_requires_the_study_for_its_field_map():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["arm3", "--truth", "t", "--out-dir", "o"])
