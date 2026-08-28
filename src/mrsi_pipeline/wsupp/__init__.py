"""Water-suppression design: shape the *residual* water by tissue T1.

This is an acquisition-side design tool, not part of the recon/fit path. It
answers one question: given a fixed water-suppression pulse *train* (the
interpulse delays are set by the sequence), what per-pulse tip angles leave a
small, B1-robust residual water signal in GM and WM while nulling CSF?

Why null CSF specifically. The residual water is kept on purpose, as the phase
reference for eddy-current correction (ECC). CSF water is not just spatially
separate from the metabolite volume; pulsatile flow gives it unwanted,
shot-to-shot phase. If CSF contributes to the residual, it corrupts the ECC
reference exactly where it is worst (ventricle-adjacent voxels). Nulling CSF
while keeping 2-5% from static parenchyma gives a clean reference.

Why this cannot be done by backing off B1 on VAPOR. VAPOR is designed to null
GM/WM/CSF *uniformly* -- its residual-vs-T1 curve is deliberately flat. A single
global transmit scale (B1) lifts that flat curve as a whole, so GM, WM and CSF
residual rise together. Selectivity by T1 requires the opposite of VAPOR's goal:
a residual that is high at GM/WM T1 and near zero at CSF T1. That needs per-pulse
tip-angle control -- which CHESS provides.

See :mod:`mrsi_pipeline.wsupp.model` for the (perfect-spoiling T1-recovery)
physics and :mod:`mrsi_pipeline.wsupp.design` for the optimizer.
"""

from .model import (
    SCHEMES,
    T1_3T,
    SuppressionScheme,
    Tissue,
    residual_curve,
    steady_state_read,
    worst_case_stats,
)

__all__ = [
    "SCHEMES",
    "T1_3T",
    "SuppressionScheme",
    "Tissue",
    "residual_curve",
    "steady_state_read",
    "worst_case_stats",
]
