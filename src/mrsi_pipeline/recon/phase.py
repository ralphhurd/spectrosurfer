"""Repair the sub-voxels whose residual water came back the wrong way up.

Water suppression is not uniform across the slab. Depending on the local T1 and
B1, a voxel's residual water can come back **positive**, **inverted**, or
sitting on its **null** -- and ECC phases each voxel to that water, so the
recon faithfully hands on whatever the water did:

===========  ========================================  =========================
water        what ECC then does to the metabolites     repair
===========  ========================================  =========================
positive     correct                                   none needed
inverted     rotates them 180 deg -- LCModel cannot     multiply by -1
             fit that, ``sddegz`` is a 3 deg prior
null         no trustworthy reference, so an            NONE POSSIBLE
             arbitrary rotation                        (flag and exclude)
===========  ========================================  =========================

**The recon is not wrong.** It produces the right answer for the water it was
given. This repairs what is repairable afterwards; the real fix is a recon that
removes and ignores water throughout, which is a different tool (RH).

🔑 **Inversion is a SIGN, not an angle.** Multiplying the water by -1 does not
change its phase relative to the metabolites except within a hair of the null
itself, so the population is a two-state axis. Measured across ten real series
the bimodality is **0.83 to 1.00** -- it is a genuine axis in every study.

⚠️ **The axis is NOT at zero and its position varies by series** (+48 to +82 deg
across those ten, and it is *not* a fixed FID-start offset -- that was measured
and refuted). So the axis is estimated from each grid's own data. Testing
against zero instead mis-sorts perfectly healthy voxels, which is exactly how an
earlier version of this function damaged the ACC region of testcsi51_6.

⚠️ **Classify BEFORE ECC.** ECC rotates the water to zero phase by
construction, erasing the evidence. Confirmed on testcsi50 s8: of the voxels
this classifies as flipped pre-ECC, **13 of 13** come out 164-177 deg away from
their neighbours afterwards.
"""

from __future__ import annotations

import numpy as np

#: Residual water.
WATER_BAND_PPM = (4.3, 5.4)

#: The metabolite reference for classification: **NAA alone**, deliberately
#: narrow and far from water.
#:
#: ⚠️ NOT the 0.5-4.0 ppm window LCModel fits. That reaches to within 89 Hz of
#: water, which is inside the residual water's DISPERSIVE WING -- and a
#: one-sided FID always has one, whatever the lineshape, because the spectrum
#: is a Hilbert pair and the dispersive part falls off only as 1/df. Measured
#: on the synthetic grid, inverting the water moved the 0.5-4.0 band's phase by
#: 145 deg, so the "metabolite" reference was partly water and the two flipped
#: together. NAA at 2.0 ppm is 345 Hz away and clean.
CLASSIFY_BAND_PPM = (1.8, 2.2)

#: Within this of the axis: the same way up as the rest, leave alone.
ON_AXIS_DEG = 30.0
#: Beyond this: inverted, and repairable by a sign.
FLIPPED_DEG = 150.0

#: Metabolite signal below this fraction of the grid median has no phase worth
#: classifying, only noise. Such voxels are never touched and never flagged.
MIN_BAND_SNR = 0.1


def _band_value(fids: np.ndarray, sw: float, hzppm: float,
                band: tuple[float, float]) -> np.ndarray:
    """Complex sum over a ppm band, per sub-voxel."""
    points = fids.shape[-1]
    spec = np.fft.fftshift(np.fft.fft(fids, axis=-1), axes=-1)
    hz = np.fft.fftshift(np.fft.fftfreq(points, d=1.0 / sw))
    ppm = 4.7 - hz / hzppm
    mask = (ppm >= band[0]) & (ppm <= band[1])
    return spec[..., mask].sum(axis=-1)


class WaterPhaseRepair:
    """Which sub-voxels were repaired, which cannot be, and on what axis."""

    def __init__(self, axis: float, deviation: np.ndarray,
                 flipped: np.ndarray, unrepairable: np.ndarray,
                 weak: np.ndarray) -> None:
        self.axis = axis                    # radians, this grid's own axis
        self.deviation = deviation          # radians from that axis, per voxel
        self.flipped = flipped              # repaired by -1
        self.unrepairable = unrepairable    # near the null: no phase to trust
        self.weak = weak                    # no metabolite signal to judge

    @property
    def bimodality(self) -> float:
        """|mean e^(2i.theta)|. 1.0 is a perfect two-state axis."""
        judged = ~self.weak
        if not judged.any():
            return float("nan")
        return float(np.abs(np.mean(np.exp(2j * self.deviation[judged]))))

    def summary(self, total: int) -> str:
        parts = [f"water phase: {int(self.flipped.sum())} of {total} sub-voxels "
                 f"inverted and flipped"]
        if self.unrepairable.any():
            parts.append(f"{int(self.unrepairable.sum())} near the suppression "
                         f"null and NOT repairable")
        if self.weak.any():
            parts.append(f"{int(self.weak.sum())} too weak to judge")
        parts.append(f"axis {np.degrees(self.axis):+.0f} deg, "
                     f"bimodality {self.bimodality:.2f}")
        return ", ".join(parts)


def repair_water_phase(fids: np.ndarray, fids_pre_ecc: np.ndarray, *,
                       sw: float, hzppm: float
                       ) -> tuple[np.ndarray, WaterPhaseRepair]:
    """Flip the inverted sub-voxels; flag the ones sitting on the null.

    ``fids`` is what the pipeline will fit; ``fids_pre_ecc`` is the same grid
    before ECC, used only to classify. A grid whose water is uniformly one way
    up is returned **unchanged, bit for bit**.
    """
    fids = np.asarray(fids)
    pre = np.asarray(fids_pre_ecc)

    water = _band_value(pre, sw, hzppm, WATER_BAND_PPM)
    metab = _band_value(pre, sw, hzppm, CLASSIFY_BAND_PPM)
    amp = np.abs(metab)
    median = float(np.median(amp)) if amp.size else 0.0
    weak = amp < MIN_BAND_SNR * median if median > 0 else np.zeros(len(amp), bool)

    # Water relative to the metabolites: the voxel's own common phase cancels,
    # leaving only what the suppression did.
    rel = np.angle(water * np.conj(metab))
    judged = ~weak
    if not judged.any():
        zeros = np.zeros(len(amp), bool)
        return fids, WaterPhaseRepair(0.0, np.zeros(len(amp)), zeros, zeros, weak)

    # The doubled angle is the standard estimator for AXIAL data: a population
    # split between 0 and 180 piles up at 0 once doubled, and its mean direction
    # is the axis. Halving it recovers the axis itself.
    axis = float(np.angle(np.mean(np.exp(2j * rel[judged]))) / 2.0)
    dev = np.angle(np.exp(1j * (rel - axis)))
    mag = np.abs(np.degrees(dev))

    flipped = judged & (mag > FLIPPED_DEG)
    unrepairable = judged & (mag >= ON_AXIS_DEG) & (mag <= FLIPPED_DEG)
    repair = WaterPhaseRepair(axis, dev, flipped, unrepairable, weak)
    if not flipped.any():
        return fids, repair
    return fids * np.where(flipped, -1.0, 1.0)[:, None], repair
