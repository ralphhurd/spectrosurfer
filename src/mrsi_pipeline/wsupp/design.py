"""Find per-pulse tip angles that null CSF and keep 2-5% residual in GM/WM.

The objective is evaluated at the *worst corner* over B1 +/-20% and the T1 spread
(:func:`mrsi_pipeline.wsupp.model.worst_case_stats`'s samples), not at the
nominal point -- a design that only works at B1 = 1.0 is not a design.

Two modes:

* ``soft`` -- keep GM/WM inside [2, 5]% and, subject to that, minimize the CSF
  residual. Best B1-robustness of the parenchyma residual; CSF ends ~2-3x below.
* ``hard`` -- weight the CSF residual heavily and relax the GM/WM floor to 1%.
  Drives CSF toward zero at the cost of parenchyma headroom (GM can dip below the
  ~1-2% you want for a usable ECC reference), so prefer ``soft`` unless a study
  is CSF-heavy.

The residual-vs-T1 curve found is monotone in this regime, so "null" means a
small tail at CSF T1, not a placed zero-crossing. That tail *is* the T1
selectivity a global-B1 knob on VAPOR cannot produce.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import (
    DEG,
    SuppressionScheme,
    Tissue,
    T1_3T,
    b1_range,
    steady_state_read,
    worst_case_stats,
)

MODES = ("soft", "hard")


@dataclass
class DesignResult:
    scheme: SuppressionScheme
    mode: str
    tr_ms: float
    tips_deg: np.ndarray
    objective: float


def _objective(
    tips_deg: np.ndarray,
    scheme: SuppressionScheme,
    tr_ms: float,
    mode: str,
    tissues: dict[str, Tissue],
    b1s: np.ndarray,
) -> float:
    tips = np.asarray(tips_deg, dtype=float) * DEG
    csf = max(
        abs(steady_state_read(tips, scheme, t, b1, tr_ms))
        for t in tissues["CSF"].t1_samples()
        for b1 in b1s
    )
    if mode == "soft":
        band, csf_w = (0.02, 0.05), 1.0
    else:  # hard
        band, csf_w = (0.010, 0.05), 12.0
    pen = 0.0
    for name in ("GM", "WM"):
        for t in tissues[name].t1_samples():
            for b1 in b1s:
                v = steady_state_read(tips, scheme, t, b1, tr_ms)
                if v < band[0]:
                    pen += band[0] - v
                elif v > band[1]:
                    pen += v - band[1]
                if v < 0:  # a sign flip in parenchyma corrupts the phase reference
                    pen += 2.0 * (-v)
    return csf_w * csf + 5.0 * pen


def optimize_tip_angles(
    scheme: SuppressionScheme,
    tr_ms: float,
    mode: str = "soft",
    *,
    tissues: dict[str, Tissue] | None = None,
    b1_spread: float = 0.20,
    bounds_deg: tuple[float, float] = (30.0, 175.0),
    seed: int = 3,
    maxiter: int = 300,
    popsize: int = 25,
    workers: int = 1,
) -> DesignResult:
    """Global search (differential evolution) for the per-pulse tip angles."""
    from scipy.optimize import differential_evolution

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    tissues = tissues or T1_3T
    b1s = b1_range(b1_spread)
    res = differential_evolution(
        _objective,
        [bounds_deg] * scheme.n_pulses,
        args=(scheme, tr_ms, mode, tissues, b1s),
        tol=1e-8,
        maxiter=maxiter,
        seed=seed,
        popsize=popsize,
        mutation=(0.4, 1.1),
        recombination=0.85,
        polish=True,
        workers=workers,
        updating="deferred" if workers != 1 else "immediate",
    )
    return DesignResult(scheme, mode, tr_ms, np.asarray(res.x), float(res.fun))


def format_result(result: DesignResult, tissues: dict[str, Tissue] | None = None) -> str:
    """Human-readable summary: tip angles plus worst-case residual per tissue."""
    tissues = tissues or T1_3T
    stats = worst_case_stats(result.tips_deg, result.scheme, result.tr_ms, tissues)
    tips = ", ".join(f"{a:.1f}" for a in result.tips_deg)
    lines = [
        f"{result.scheme.name}  {result.mode} null  (TR {result.tr_ms:.0f} ms)",
        f"  tip angles (deg): {tips}",
    ]
    for name in ("GM", "WM", "CSF"):
        s = stats[name]
        lines.append(
            f"  {name:3s} residual  {s.lo:+.2f} .. {s.hi:+.2f} %"
            f"   (|max| {s.abs_max:.2f}%)"
        )
    return "\n".join(lines)
