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
#
# VAPOR delays were re-measured on 3t2 (plotter) and CONFIRMED (RH, 2026-09):
# 160/110/132/115/112/71/88/23 ms (train 811 ms), replacing the earlier
# 160/110/132/116/112/87/96/40 (train 853 ms) -- the last three gaps are shorter.
# Both the product and the modified sequence run this same timing; only the flip
# angles differ. Residual is dominated by T1 regrowth in the final gaps, so this
# timing change matters: the recommended angles below are re-optimized for it.
SCHEMES: dict[str, SuppressionScheme] = {
    "CHESS": SuppressionScheme(
        "CHESS",
        (69.0, 69.0, 62.3),
        note="3 pulses; last interval contains the six default OVS pulses.",
    ),
    "VAPOR": SuppressionScheme(
        "VAPOR",
        (160.0, 110.0, 132.0, 115.0, 112.0, 71.0, 88.0, 23.0),
        note="8 pulses; timing measured + confirmed on 3t2 (2026-09). "
             "Stock pattern nulls GM/WM/CSF uniformly (T1-flat).",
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
    df_hz: float = 0.0,
    pulse_ms: float = 25.0,
) -> float:
    """Residual water fraction ``m_R`` at the read point, in steady state.

    ``tips`` are the per-pulse tip angles in *radians* (length ``n_pulses``).
    ``b1`` scales every tip angle (and the excitation) -- it is the transmit
    field relative to nominal, tissue-independent within a voxel. Convergence is
    geometric and complete well before ``n_iter`` even for CSF (checked to 1e-4).

    ``df_hz`` is the water off-resonance (B0 offset / flow shift). On-resonance
    each spoiled pulse takes ``Mz -> Mz cos(beta b1)``; off-resonance the pulse
    rotates about a tilted effective field, so ``Mz -> Mz (sin^2 t + cos^2 t
    cos Phi)`` with ``Phi = hypot(beta b1, w)`` and ``w = 2 pi df pulse_ms`` the
    z-rotation accumulated during the pulse (``pulse_ms`` = RF pulse duration).
    This is a hard-pulse (rectangular) approximation -- it captures the
    off-resonance trend, not the exact profile of the real shaped pulses. At
    ``df_hz = 0`` it is identical to the on-resonance model for any ``pulse_ms``.
    Spoiling is still assumed perfect, so free precession between pulses does not
    enter; the off-resonance effect is the tilted rotation during each pulse.
    """
    tips = np.asarray(tips, dtype=float)
    delays = scheme.delays_ms
    t_free = max(tr_ms - scheme.train_ms, 0.0)
    w = 2.0 * np.pi * df_hz * (pulse_ms / 1000.0)  # rad accrued during a pulse
    m = 0.0  # start just after excitation; iterate to steady state
    for _ in range(n_iter):
        m = 1.0 - (1.0 - m) * np.exp(-t_free / t1_ms)
        for beta, tau in zip(tips, delays):
            m = m * _mz_pulse_factor(beta * b1, w)
            m = 1.0 - (1.0 - m) * np.exp(-tau / t1_ms)
        m_r = m
        m = m_r * np.cos(beta_exc * b1)
    return float(m_r)


def _mz_pulse_factor(beta_b1: float, w: float) -> float:
    """Longitudinal attenuation of a spoiled rectangular pulse (effective field).

    ``beta_b1`` is the on-resonance flip (rad); ``w`` the off-resonance rotation
    accrued during the pulse (rad). Returns ``Mz_after / Mz_before``. Reduces to
    ``cos(beta_b1)`` when ``w = 0``.
    """
    phi = float(np.hypot(beta_b1, w))
    if phi == 0.0:
        return 1.0
    cos_t2 = (beta_b1 / phi) ** 2  # cos^2(theta), theta = atan2(w, beta_b1)
    return (1.0 - cos_t2) + cos_t2 * np.cos(phi)


def residual_curve(
    tips: np.ndarray,
    scheme: SuppressionScheme,
    t1_grid_ms: np.ndarray,
    b1: float,
    tr_ms: float,
    df_hz: float = 0.0,
    pulse_ms: float = 25.0,
) -> np.ndarray:
    """``m_R`` as a function of water T1 over ``t1_grid_ms`` (fraction, not %)."""
    return np.array(
        [steady_state_read(tips, scheme, t, b1, tr_ms, df_hz=df_hz, pulse_ms=pulse_ms)
         for t in np.asarray(t1_grid_ms)]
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
