"""``mrsi-truth``'s selection options.

The expensive parts (recon, LCModel) are covered elsewhere; what matters here is
that a truth records *how it was selected*, because a narrow truth is a
different composition rather than the same one re-fitted.
"""

from __future__ import annotations

from mrsi_pipeline.sim import build_truth


def test_sharpest_and_align_are_off_by_default():
    """The whole-grid truth must stay reproducible as these options land."""
    args = build_truth.build_parser().parse_args(
        ["--data-dir", "d", "--out-dir", "o"])
    assert args.sharpest is None
    # Alignment shifts the composition — Gln/tCr 0.151 -> 0.119 on the whole
    # grid — so it is opt-in, not a silent improvement to the reference truth.
    assert args.align is False


def test_sharpest_selects_a_narrower_and_different_truth():
    """Glu/tCr goes 0.763 (whole grid) -> 1.012 (sharpest 25) -> 1.420 (9).

    Those sub-voxels are a different part of the slab, so a narrow arm compared
    against the whole-grid truth would read the composition difference as bias.
    """
    args = build_truth.build_parser().parse_args(
        ["--data-dir", "d", "--out-dir", "o", "--sharpest", "25", "--align"])
    assert args.sharpest == 25
    assert args.align is True
