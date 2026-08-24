"""Recon-level quality checks.

Currently one: whether residual water stays inside the excited volume.

**Why it matters.** Water suppression works by putting water inside a narrow
stop-band. A focal high-order shim optimises B0 over the PRESS box, which can
leave the field well off-resonance *outside* it — far enough to push out-of-volume
water clear of the stop-band, where it is not suppressed at all. That water then
appears as a large artefact, and a receive channel sitting near the offending
gradient sees far more of it than the rest of the array.

Two consequences, both quiet:

* the coil-combination weight for that channel is set by an artefact rather than
  by its sensitivity to the volume of interest, so it is wrong;
* if the artefact reaches the off-resonance band used to estimate the noise
  covariance, ``Ψ`` is wrong too.

Neither shows up as an error. Measured on the two studies to hand this does not
fire — water is 4-16x stronger inside PRESS than outside on `testcsi53`, and no
channel of 32 exceeds parity on either study — but neither is a focally shimmed
acquisition, which is the case the mechanism predicts. Hence a standing check
rather than a one-off look.

⚠️ **Simulated studies trip the outlier rule by construction, and the flag is
true rather than spurious — do not raise the threshold to silence it.**
Investigated 2026-08-11 after every cell of the simulated matrix flagged the
same channel:

* **Channel 8 has the highest peripheral sensitivity in this array** — mean
  |s| outside PRESS over inside is **0.931 against a 0.328 median, rank 1 of
  32**. It sees out of the box almost as well as into it. That is a property of
  the coil, not of any acquisition.
* On the **real** study that yields an out-of-PRESS water ratio of 0.264 against
  a 0.141 median — **1.88x, under the 3x rule, not flagged** — because a real
  head has water everywhere, so both the in- and out-of-box terms are tissue.
* A **simulation's object is confined to the PRESS box**, so everything outside
  it is point-spread leakage rather than tissue. The same peripheral sensitivity
  then divides a sidelobe by a much smaller denominator: **2.3x raw, ~3.05x
  through the recon**, which crosses the outlier rule.

⟹ The check is doing its job: it is reporting a genuine asymmetry in the array,
amplified by the phantom's spatial support. It is **harmless for our path** —
combination weights come from the water-dominated first FID point *inside* the
box, prewhitening (which would use a contaminated covariance) is off, and the
analysed 9x9 lies entirely within PRESS. Expect it on every simulated study.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..imaging.pfile import MRSIGeometry
from .prewhiten import ppm_axis

#: Band taken as residual water (ppm).
WATER_BAND = (4.0, 5.4)

#: A channel is flagged when out-of-volume water reaches this fraction of the
#: in-volume signal. 1.0 means "more water outside the excited volume than
#: inside", which is unambiguous; observed values are 0.06-0.56.
DEFAULT_RATIO_LIMIT = 1.0

#: ...or when it is this many times the array median, which catches a single
#: badly placed channel long before it reaches parity.
DEFAULT_OUTLIER_FACTOR = 3.0


def press_mask(geometry: MRSIGeometry, matrix: tuple[int, int]) -> np.ndarray:
    """Boolean ``(nx, ny)`` mask of the excited volume on the **acquired** grid.

    Note the acquired voxel is ``fov / matrix``, not ``fov / zerofill`` — the
    latter is the interpolated recon voxel and would give a mask far too small.

    🔑 **Isocenter is at ``n / 2``, not ``(n - 1) / 2``.** This centred the box
    on the array midpoint, which assumes the samples are symmetric about k=0.
    They are not: **k=0 IS sampled and an even number of phase encodes is
    asymmetric about it** (RH), so the samples run ``-n/2 .. n/2-1`` and the DFT
    puts zero frequency at index ``n/2``. Measured: a sub-voxel PRESS box at
    isocenter (``piglet_3t3_5_7_24/P58880.7``, 8x8, box 7.9x9.9 mm against 30 mm
    voxels) puts its point source at acquired index **(4,4) = n/2**, and
    ``testcsi_test``'s phantom sits at **7.95 on a 16 grid**. The old form put
    the mask half a voxel low on both axes.

    ⚠️ ``press_center`` is deliberately not consulted: it equals ``geometry
    .center`` in every study checked (all of testcsi30/50/51, testcsi_test and
    the piglet), because the recon grid is centred on the box by construction.
    If an acquisition ever prescribes them apart this must take the offset from
    ``press_center`` through :meth:`MRSIGeometry.cell_center`, so that where a
    cell sits has one definition.
    """
    nx, ny = matrix
    vx, vy = geometry.fov[0] / nx, geometry.fov[1] / ny
    half_x = max(geometry.press_size[0] / vx, 1.0) / 2.0
    half_y = max(geometry.press_size[1] / vy, 1.0) / 2.0

    x = np.abs(np.arange(nx) - nx / 2.0)
    y = np.abs(np.arange(ny) - ny / 2.0)
    return (x[:, None] <= half_x) & (y[None, :] <= half_y)


@dataclass
class WaterContainment:
    """Per-channel out-of-volume water, and which channels look wrong."""

    ratio: np.ndarray  # out-of-PRESS / in-PRESS water, per channel
    ratio_limit: float = DEFAULT_RATIO_LIMIT
    outlier_factor: float = DEFAULT_OUTLIER_FACTOR
    flagged: list[int] = field(default_factory=list)

    @property
    def median_ratio(self) -> float:
        return float(np.median(self.ratio))

    @property
    def worst(self) -> int:
        return int(np.argmax(self.ratio))

    def summary(self) -> str:
        text = (
            f"out-of-PRESS water {self.ratio.min():.2f}-{self.ratio.max():.2f} "
            f"(median {self.median_ratio:.2f})"
        )
        if self.flagged:
            return f"{text} — FLAGGED channels {self.flagged}"
        return f"{text} — all channels contained"


def water_containment(
    in_press: np.ndarray,
    out_press: np.ndarray,
    *,
    ratio_limit: float = DEFAULT_RATIO_LIMIT,
    outlier_factor: float = DEFAULT_OUTLIER_FACTOR,
) -> WaterContainment:
    """Assess per-channel water containment from summed in/out band energies.

    Both arrays are ``(n_coils,)`` mean water-band magnitude. Kept separate from
    the measurement so the recon can accumulate them per channel while streaming,
    rather than holding every channel in memory.
    """
    in_press = np.asarray(in_press, dtype=float)
    out_press = np.asarray(out_press, dtype=float)
    ratio = out_press / np.where(in_press > 0, in_press, np.inf)

    median = float(np.median(ratio))
    flagged = sorted(
        set(np.flatnonzero(ratio > ratio_limit).tolist())
        | set(np.flatnonzero(ratio > outlier_factor * median).tolist())
        if median > 0
        else np.flatnonzero(ratio > ratio_limit).tolist()
    )
    return WaterContainment(
        ratio=ratio, ratio_limit=ratio_limit,
        outlier_factor=outlier_factor, flagged=[int(i) for i in flagged],
    )


def water_band_energy(
    image: np.ndarray, sw: float, hzppm: float, mask: np.ndarray
) -> tuple[float, float]:
    """Mean water-band magnitude inside and outside ``mask`` for one channel."""
    spectrum = np.fft.fftshift(np.fft.fft(image, axis=-1), axes=-1)
    ppm = ppm_axis(spectrum.shape[-1], sw, hzppm)
    lo, hi = min(WATER_BAND), max(WATER_BAND)
    band = (ppm > lo) & (ppm < hi)
    energy = np.abs(spectrum[..., band]).mean(axis=-1)
    return float(energy[mask].mean()), float(energy[~mask].mean())
