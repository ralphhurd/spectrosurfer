"""Single-voxel reconstruction: water-referenced combination, ECC, average.

Four steps, and the first two are where SVS differs from MRSI::

    per coil:  average the water frames -> W_c ;  average the suppressed -> M_c
    combine:   weight and phase from W_c, applied to M_c   (not from M_c itself)
    ECC:       phase from the combined W, removed from the combined M
    result:    one FID, ready for the same LCModel control and basis as the MRSI

**Why the water reference changes the combination.** The MRSI path derives each
channel's phase and weight from the metabolite signal's own first point, because
that is all it has. Here the unsuppressed reference is ~40x larger and carries
the same channel phase and sensitivity, so it estimates both far better — and it
is not contaminated by the metabolites being combined.

The weighting is deliberately the **same estimator** as MRSI's — amplitude
squared, i.e. ``sum(w^2 * s) / sum(w^2)`` — so an SVS-versus-MRSI comparison is
not confounded by a different combiner. Only the *source* of ``w`` changes.

⚠️ **Frequency drift across the 196 averages is not corrected.** They are summed
as acquired. Drift over a ~6.5 minute acquisition broadens the line, and
linewidth is a reported endpoint, so this is a known refinement rather than a
settled choice. Per-average frequency/phase alignment would go in
:func:`average_frames`, which is why it is a separate function.

The core works from an **iterable of per-coil frame pairs**, not from a path.
That is what lets a simulated acquisition enter the same path as a real one, the
way the MRSI recon was opened up for the §3.11 bias study — a simulator supplies
a list, a P-file supplies a generator, and neither is a special case.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from ..recon.ecc import DEFAULT_LOWPASS_HZ, Extrapolation, phase_from_water
from .pfile import SVSLayout, read_coil_frames, read_svs_layout, split_frames


@dataclass
class SVSResult:
    """The combined FID, plus what it took to get there."""

    fid: np.ndarray  # (points,) complex, ECC applied
    water: np.ndarray  # (points,) complex, combined water reference
    n_coils: int
    n_water: int
    n_average: int
    spectral_width: float
    hzppm: float
    ecc_applied: bool

    @property
    def points(self) -> int:
        return int(self.fid.shape[-1])


def align_frames(frames: np.ndarray) -> np.ndarray:
    """Rotate each repeat onto the first one's ``t=0`` phase.

    🔑 **The water reference is phase-cycled and cannot be averaged without
    this.** Measured on both example series: the 8 unsuppressed frames sit in
    two groups 180 degrees apart (0, -1, 168, 166, 3, 3, 170, 166), so a plain
    mean cancels them almost completely — coherence 0.149. That does not merely
    weaken the reference, it randomises it, and since the reference supplies
    every channel's phase and weight the *metabolite* combination collapses with
    it: the first working version produced a spectrum with no NAA at all.

    The suppressed averages are **not** cycled (195 of 196 within 60 degrees of
    the first) but do scatter by tens of degrees, so aligning them too recovers
    the residual incoherence — 0.942 to 1.000 — and absorbs phase drift across
    the acquisition.

    ⚠️ Alignment is to **frame 0 of this coil**, not to zero. Rotating every
    coil onto a common phase would erase the inter-coil phase difference that
    the combination exists to exploit.
    """
    frames = np.asarray(frames)
    delta = np.angle(frames[:, 0]) - np.angle(frames[0, 0])
    return frames * np.exp(-1j * delta)[:, None]


def average_frames(frames: np.ndarray) -> np.ndarray:
    """Align repeats, then mean — ``(n_frames, points)`` to ``(points,)``.

    Per-average *frequency* alignment would also go here; only phase is
    corrected today. See :func:`align_frames`.
    """
    return align_frames(frames).mean(axis=0)


def coherence(frames: np.ndarray) -> float:
    """How much of the repeats survives averaging: 1.0 is perfectly in phase.

    A QC number worth recording rather than inferring. Phase cycling shows up
    here as ~0.15 and nothing else does, so it separates "this acquisition is
    cycled" from "this acquisition drifted".
    """
    frames = np.asarray(frames)
    scale = np.abs(frames[:, 0]).mean()
    return float(np.abs(frames.mean(axis=0)[0]) / scale) if scale else 0.0


def combine_with_water(pairs: Iterable[tuple[np.ndarray, np.ndarray]]
                       ) -> tuple[np.ndarray, np.ndarray, int]:
    """Combine channels using water for phase and weight.

    ``pairs`` yields ``(water_frames, metabolite_frames)`` per coil, each
    ``(n_frames, points)``. Streaming, so a 32-channel file never has to be
    resident at once. Returns ``(metabolite, water, n_coils)``.
    """
    total = water_total = None
    weight_sum = 0.0
    n_coils = 0

    for water_frames, metab_frames in pairs:
        w = average_frames(water_frames)
        m = average_frames(metab_frames)
        if w.shape != m.shape:
            raise ValueError(
                f"water {w.shape} and metabolite {m.shape} differ in length; "
                f"they must come from the same acquisition"
            )
        # Phase and weight from WATER, applied to the metabolite signal.
        phase = np.angle(w[0])
        weight = float(np.abs(w[0])) ** 2
        rotation = np.exp(-1j * phase)
        if total is None:
            total = np.zeros_like(m, dtype=np.complex128)
            water_total = np.zeros_like(w, dtype=np.complex128)
        total += m * rotation * weight
        water_total += w * rotation * weight
        weight_sum += weight
        n_coils += 1

    if n_coils == 0:
        raise ValueError("no coils were supplied")
    if weight_sum <= 0:
        raise ValueError(
            "every channel's water reference has zero amplitude at t=0; the "
            "combination has nothing to weight by"
        )
    return total / weight_sum, water_total / weight_sum, n_coils


def reconstruct(
    pairs: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    spectral_width: float,
    hzppm: float,
    n_water: int = 0,
    n_average: int = 0,
    ecc: bool = True,
    extrapolation: Extrapolation = "linear",
    lowpass_hz: float = DEFAULT_LOWPASS_HZ,
) -> SVSResult:
    """Combine, correct and average — the whole post-acquisition path.

    ⚠️ The acquired water reference is passed to :func:`phase_from_water`
    **without low-passing**. Low-passing is how the MRSI path *isolates*
    residual water from a metabolite FID; an unsuppressed acquisition is already
    water, and filtering it again would only discard the wings of the very
    signal being measured. ``lowpass_hz`` is accepted so the setting round-trips
    into the manifest, not because it is applied here.
    """
    metab, water, n_coils = combine_with_water(pairs)

    ecc_applied = False
    if ecc:
        phase = phase_from_water(water, extrapolation=extrapolation)
        metab = metab * np.exp(-1j * phase)
        ecc_applied = True

    return SVSResult(
        fid=metab, water=water, n_coils=n_coils,
        n_water=n_water, n_average=n_average,
        spectral_width=spectral_width, hzppm=hzppm, ecc_applied=ecc_applied,
    )


def iter_coil_pairs(path: str | Path, layout: SVSLayout
                    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(water, metabolite)`` frames per coil, one coil resident at a time."""
    for coil in range(layout.n_coils):
        yield split_frames(read_coil_frames(path, coil, layout), layout)


def reconstruct_pfile(path: str | Path, **kwargs) -> SVSResult:
    """Reconstruct a single-voxel P-file straight from disk."""
    path = Path(path)
    layout = read_svs_layout(path)
    return reconstruct(
        iter_coil_pairs(path, layout),
        spectral_width=layout.spectral_width, hzppm=layout.hzppm,
        n_water=layout.n_water, n_average=layout.n_average, **kwargs,
    )
