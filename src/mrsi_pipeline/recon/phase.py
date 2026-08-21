"""Put every sub-voxel's metabolites on the same phase before they are fitted.

Residual water left by a suppression that was not T1/B1-insensitive can sit in
phase with the metabolites, be nulled, or be **inverted** — and which one varies
sub-voxel to sub-voxel, because it depends on T1 and B1. ECC then transfers that
onto the metabolites, since it references the voxel's own water.

🔑 **LCModel cannot undo it.** ``sddegz`` is a 3-degree prior on the zero-order
phase, so 180 degrees is not merely unlikely, it is forbidden. Measured on
testcsi50 series 8, the worst sub-voxel (+179 deg off the grid):

======================  ============  ========  =========
                        Cre+PCr %SD   NAA %SD   NAA/Cre
======================  ============  ========  =========
as acquired                      37        37      0.989
rotated onto the grid             4         5      0.899
======================  ============  ========  =========

It goes from failing the gate to a clean fit — and the ratio moves 10 %, so an
inverted voxel that slips past the gate carries a WRONG number, not just a noisy
one. That is why this is on by default.

**Relative to the grid's own consensus**, never to zero. A study whose voxels
already agree is left bit-for-bit alone, which is what makes it safe to apply
everywhere rather than to studies someone has decided are bad.

⚠️ A voxel with no metabolite signal has no phase to measure, only noise.
Rotating it would spin noise into a confident-looking orientation, so voxels
below :data:`MIN_BAND_SNR` are left exactly as they are and counted separately.
"""

from __future__ import annotations

import numpy as np

from ..lcmodel.regional import METAB_BAND_PPM, _band_value

#: A sub-voxel needs this much metabolite-band amplitude, relative to the grid
#: median, before its phase is believed. Below it the estimate is noise.
MIN_BAND_SNR = 0.1

#: Corrections are reported at the same threshold they are applied at.
REPORT_ABOVE_DEG = 20.0

#: Only rotations at least this large are applied.
#:
#: 🔑 ``sddegz`` is a prior SD, not a hard limit: LCModel moves the zero-order
#: phase freely within a few degrees and further at a penalty. So a voxel a few
#: degrees out is ALREADY handled, and rotating it would change every existing
#: study's numbers to fix something that was not broken — measured across four
#: real series, the well-behaved ones sit at a median 2.6 deg and a max of 6.8.
#: What LCModel genuinely cannot reach is the large error, and 20 deg is well
#: clear of both the prior and of any study that is behaving.
#:
#: ⟹ A study whose voxels agree to better than this comes back BIT-FOR-BIT
#: unchanged, which is what makes the correction safe to leave on.
NEGLIGIBLE_DEG = REPORT_ABOVE_DEG  # unused by the flip; kept for the tests


class PhaseAlignment:
    """What :func:`align_grid_phase` did, for the run to report."""

    def __init__(self, theta: np.ndarray, skipped: np.ndarray) -> None:
        self.theta = theta          # radians applied, per sub-voxel
        self.skipped = skipped      # too little signal to phase

    @property
    def rotated(self) -> int:
        deg = np.abs(np.degrees(self.theta))
        return int(((deg > REPORT_ABOVE_DEG) & ~self.skipped).sum())

    @property
    def inverted(self) -> int:
        """Sub-voxels more than 90 degrees out — the ones LCModel cannot fit."""
        deg = np.abs(np.degrees(self.theta))
        return int(((deg > 90.0) & ~self.skipped).sum())

    @property
    def coherence(self) -> float:
        """|R| of the metabolite phase BEFORE correction. 1.0 is perfect."""
        kept = ~self.skipped
        if not kept.any():
            return float("nan")
        return float(np.abs(np.mean(np.exp(1j * self.theta[kept]))))

    def summary(self, total: int) -> str:
        return (f"phase alignment: {self.rotated} of {total} sub-voxels rotated "
                f">{REPORT_ABOVE_DEG:.0f} deg ({self.inverted} inverted), "
                f"coherence before {self.coherence:.2f}"
                + (f", {int(self.skipped.sum())} too weak to phase"
                   if self.skipped.any() else ""))


def align_grid_phase(fids: np.ndarray, *, sw: float, hzppm: float
                     ) -> tuple[np.ndarray, PhaseAlignment]:
    """Invert the sub-voxels whose metabolites came back the wrong way up.

    🔑 **A DISCRETE SIGN, never a continuous rotation.** Water driven through
    its null by an unfavourable T1/B1 comes back INVERTED -- multiplied by -1 --
    and inversion does not change the water's phase relative to the metabolites
    except within a hair of the null itself (RH). So the population is bimodal,
    at 0 and 180 degrees, and the correction is a flip.

    ⚠️ Rotating by the measured angle instead is worse than doing nothing. It
    lands the residual water at an arbitrary phase, so its wing becomes
    dispersive under the metabolites, the baseline spline has to absorb it, and
    the region fit comes back BROADENED AND MIS-PHASED -- which is exactly what
    a continuous version of this function did to the ACC region of testcsi51_6.
    Full ECC keeps the water absorptive; the flip keeps it that way.
    """
    fids = np.asarray(fids)
    value = _band_value(fids, sw, hzppm, METAB_BAND_PPM)
    amp = np.abs(value)
    median = float(np.median(amp)) if amp.size else 0.0
    skipped = amp < MIN_BAND_SNR * median if median > 0 else np.zeros(len(amp), bool)

    usable = ~skipped
    theta = np.zeros(len(amp))
    if not usable.any():
        return fids, PhaseAlignment(theta, skipped)

    reference = np.sum(value[usable])
    if reference == 0:
        return fids, PhaseAlignment(theta, skipped)

    # The only question asked of each voxel: same way up as the rest, or not.
    projection = np.real(value * np.conj(reference))
    flip = usable & (projection < 0)
    theta[flip] = np.pi
    if not flip.any():
        return fids, PhaseAlignment(theta, skipped)
    sign = np.where(flip, -1.0, 1.0)
    return fids * sign[:, None], PhaseAlignment(theta, skipped)
