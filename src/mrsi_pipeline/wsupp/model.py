"""Perfect-spoiling T1-recovery model of a water-suppression pulse train.

The model is the standard WET/VAPOR design model (Ogg 1994; Tkac 1999): every
suppression pulse tips water toward the transverse plane and the following
spoiler dephases it, so only the longitudinal component survives to the next
pulse. Between events, Mz recovers by T1. T2 loss during the (few-ms) pulses is
neglected and spoiling is assumed perfect.

State ``m = Mz / M0``:

    pulse(beta):      m -> m * cos(beta * b1)          b1 = B1 scale (tissue-independent)
    recover(tau,T1):  m -> 1 - (1 - m) * exp(-tau/T1)

The suppression train sits at the *end* of TR, immediately before the localizing
excitation. One TR cycle, starting just after excitation, is::

    recover(TR - Ttrain)  ->  [ pulse_1, tau_1, ..., pulse_N, tau_N ]  ->  READ  ->  excite

``tau_i`` is the max-point-to-max-point delay from pulse ``i`` to the next event;
the last ``tau_N`` is pulse ``N`` to the excitation. The value read (``m_R``) is
the residual water fraction just before excitation. Because TR is finite and
T1_CSF (~4 s) is long, we iterate the cycle to steady state rather than assuming
full recovery -- this matters: at TR 2 s CSF barely recovers between shots, and
that is a real part of why CSF nulls easily.

All times are in milliseconds; tip angles in radians unless a name says ``_deg``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEG = np.pi / 180.0


@dataclass(frozen=True)
class SuppressionScheme:
    """A water-suppression train defined by its fixed interpulse delays.

    ``delays_ms[i]`` is the delay from pulse ``i`` (max point) to the next event
    (max point); the final entry is the last pulse to the excitation. The number
    of pulses is ``len(delays_ms)``. Tip angles are *not* stored here -- they are
    the design variable passed to the model functions.
    """

    name: str
    delays_ms: tuple[float, ...]
    note: str = ""

    @property
    def n_pulses(self) -> int:
        return len(self.delays_ms)

    @property
    def train_ms(self) -> float:
        return float(sum(self.delays_ms))


@dataclass(frozen=True)
class Tissue:
    """A water pool: central T1 and the low/high of its literature spread (ms)."""

    name: str
    t1_c: float
    t1_lo: float
    t1_hi: float

    def t1_samples(self) -> tuple[float, float, float]:
        return (self.t1_lo, self.t1_c, self.t1_hi)


# --- The two schemes, with RH's measured max-point-to-max-point timings ---
# CHESS: 3 pulses, 69 / 69 / 62.3 ms (the last interval carries six default OVS
# pulses, assumed not to touch in-VOI water). VAPOR: 8 pulses.
SCHEMES: dict[str, SuppressionScheme] = {
    "CHESS": SuppressionScheme(
        "CHESS",
        (69.0, 69.0, 62.3),
        note="3 pulses; last interval contains the six default OVS pulses.",
    ),
    "VAPOR": SuppressionScheme(
        "VAPOR",
        (160.0, 110.0, 132.0, 116.0, 112.0, 87.0, 96.0, 40.0),
        note="8 pulses; stock pattern nulls GM/WM/CSF uniformly (T1-flat).",
    ),
}

# --- 3T water T1 (ms). Central values with a literature spread; override on the
# CLI if you prefer different references (Stanisz 2005, Wansapura 1999, Lu 2005).
T1_3T: dict[str, Tissue] = {
    "GM": Tissue("GM", 1350.0, 1200.0, 1500.0),
    "WM": Tissue("WM", 950.0, 800.0, 1100.0),
    "CSF": Tissue("CSF", 4000.0, 3700.0, 4500.0),
}


def steady_state_read(
    tips: np.ndarray,
    scheme: SuppressionScheme,
    t1_ms: float,
    b1: float,
    tr_ms: float,
    *,
    beta_exc: float = 90.0 * DEG,
    n_iter: int = 120,
) -> float:
    """Residual water fraction ``m_R`` at the read point, in steady state.

    ``tips`` are the per-pulse tip angles in *radians* (length ``n_pulses``).
    ``b1`` scales every tip angle (and the excitation) -- it is the transmit
    field relative to nominal, tissue-independent within a voxel. Convergence is
    geometric and complete well before ``n_iter`` even for CSF (checked to 1e-4).
    """
    tips = np.asarray(tips, dtype=float)
    delays = scheme.delays_ms
    t_free = max(tr_ms - scheme.train_ms, 0.0)
    m = 0.0  # start just after excitation; iterate to steady state
    for _ in range(n_iter):
        m = 1.0 - (1.0 - m) * np.exp(-t_free / t1_ms)
        for beta, tau in zip(tips, delays):
            m = m * np.cos(beta * b1)
            m = 1.0 - (1.0 - m) * np.exp(-tau / t1_ms)
        m_r = m
        m = m_r * np.cos(beta_exc * b1)
    return float(m_r)


def residual_curve(
    tips: np.ndarray,
    scheme: SuppressionScheme,
    t1_grid_ms: np.ndarray,
    b1: float,
    tr_ms: float,
) -> np.ndarray:
    """``m_R`` as a function of water T1 over ``t1_grid_ms`` (fraction, not %)."""
    return np.array(
        [steady_state_read(tips, scheme, t, b1, tr_ms) for t in np.asarray(t1_grid_ms)]
    )


def b1_range(spread: float = 0.20, n: int = 5) -> np.ndarray:
    """B1 scale samples over +/- ``spread`` (default +/-20%)."""
    return np.linspace(1.0 - spread, 1.0 + spread, n)


@dataclass
class TissueStat:
    """Worst-case residual (percent) for one tissue over the B1 x T1 box."""

    lo: float
    hi: float

    @property
    def abs_max(self) -> float:
        return max(abs(self.lo), abs(self.hi))


def worst_case_stats(
    tips_deg: np.ndarray,
    scheme: SuppressionScheme,
    tr_ms: float,
    tissues: dict[str, Tissue] | None = None,
    b1s: np.ndarray | None = None,
) -> dict[str, TissueStat]:
    """Min/max residual (%) for each tissue over the B1 and T1-spread samples.

    This is the number that matters: a design is only as good as its worst corner
    over B1 +/-20% and the literature T1 range, not its value at the nominal
    point.
    """
    tissues = tissues or T1_3T
    b1s = b1_range() if b1s is None else b1s
    tips = np.asarray(tips_deg, dtype=float) * DEG
    out: dict[str, TissueStat] = {}
    for name, tis in tissues.items():
        vals = [
            steady_state_read(tips, scheme, t, b1, tr_ms) * 100.0
            for t in tis.t1_samples()
            for b1 in b1s
        ]
        out[name] = TissueStat(min(vals), max(vals))
    return out
