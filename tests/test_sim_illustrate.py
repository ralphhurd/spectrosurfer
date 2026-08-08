"""The matched no-ECC / +ECC illustration pair."""

from __future__ import annotations

import pytest

from mrsi_pipeline.sim.cli import build_parser
from mrsi_pipeline.sim.illustrate import ANALYSED, CONDITIONS


def test_both_conditions_are_produced_in_a_stable_order():
    labels = [c[0] for c in CONDITIONS]
    assert labels == ["fermi", "fermi+zfecc"]
    assert [c[2] for c in CONDITIONS] == [False, True]      # ECC off, then on


def test_the_summed_grid_is_the_full_ungated_analysed_array():
    """The real panels were n=60 and n=61 under the default gates — different
    membership per condition, which makes them incomparable before anything
    else does. Reproduce them with --denom-crlb 999 --tissue-threshold 0."""
    assert ANALYSED == 9
    assert ANALYSED ** 2 == 81


@pytest.mark.parametrize("flag,default", [("linewidth", 0.060), ("seed", 7)])
def test_pair_defaults(flag, default):
    args = build_parser().parse_args(["pair", "--truth", "t", "--out-dir", "o"])
    assert getattr(args, flag) == default


def test_the_linewidth_default_is_the_input_not_the_reported_value():
    """LCModel under-reports FWHM by ~18%, so the 0.060 target comes back as
    0.048 — testcsi53's reported value. Setting 0.048 here would give a
    visibly sharper spectrum than the data (reports 0.043, and 0.038 under
    ECC)."""
    args = build_parser().parse_args(["pair", "--truth", "t", "--out-dir", "o"])
    assert args.linewidth > 0.048
    assert args.linewidth / 0.048 == pytest.approx(1 / 0.82, rel=0.05)


def test_target_snr_is_available_for_matching_a_real_panel():
    args = build_parser().parse_args(
        ["pair", "--truth", "t", "--out-dir", "o", "--target-snr", "37"])
    assert args.target_snr == pytest.approx(37.0)


def test_one_noise_realisation_is_the_point():
    """A single seed argument, not one per condition — both plots must see the
    same k-space or the comparison shows noise as well as the correction."""
    args = build_parser().parse_args(["pair", "--truth", "t", "--out-dir", "o"])
    assert isinstance(args.seed, int)
    assert not hasattr(args, "seed_ecc")
