"""Ground truth for the §3.11 bias study, from the 9x9 sum fit.

RH's construction: fit the sum of the whole analysed array — high SNR, so the
metabolite composition is well determined — and use that fit as the truth a
phantom is built from. The non-metabolite terms (spline baseline, macromolecules
and lipids) come along as one composite to re-add, since under these control
parameters their absolute *shape* does not matter (``DKNTMN=0.02`` holds the
spline stiff).

Everything is taken from the ``.COORD``, which means:

* **No basis reconstruction is involved.** The MMs and lipids are LCModel's own
  simulated components and appear in no basis file; the ``.COORD`` is the only
  place their shapes exist. Nothing here has to reproduce LCModel's internal
  scaling, phase or shift conventions, which is where a from-the-basis forward
  model would be fragile.
* **Truth is exact by construction.** With no scaling applied, the rebuilt
  spectrum *is* LCModel's own fit, so a noiseless phantom must return the
  reference concentrations. Any departure is the recon or the noise, which is
  the whole point.
* **Titration is one scale factor.** Each component's curve is available
  separately, so scaling Glu is exactly that, with no refitting and no
  assumption about how Glu trades against its neighbours.

**The ``.COORD`` covers the fitted range only** (4.30 to 0.10 ppm here, 881
points). Everything outside — the residual water in particular — is absent, so a
phantom built from this alone has nothing for the eddy-current correction to act
on. Water has to be supplied separately when ECC is under test; see
:mod:`~mrsi_pipeline.sim.phantom`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .coord import Coord, read_coord

#: Components whose truth is zero and which exist to absorb artefacts rather
#: than to be measured. RH: ``-CrCH2`` is "really a fudge factor for poor water
#: suppression slop", and ``Crn`` fits to zero here too. Excluded from the
#: summed-absolute-bias readout; reported individually as diagnostics.
ARTEFACT_COMPONENTS = ("-CrCH2", "Crn")


@dataclass
class GroundTruth:
    """A composition the phantom can be built from, and compared against."""

    ppm: np.ndarray
    #: Metabolite -> the concentration LCModel reported for the sum fit. This is
    #: the truth a simulated fit is scored against.
    amplitudes: dict[str, float]
    #: Metabolite -> its spectral shape **per unit concentration**, so that
    #: scaling is linear and a titration is a multiplication.
    unit_curves: dict[str, np.ndarray] = field(repr=False, default_factory=dict)
    #: Baseline + macromolecules + lipids, as one term to re-add unchanged.
    composite: np.ndarray = field(repr=False, default=None)
    source: Path | None = field(default=None, repr=False)

    @property
    def metabolites(self) -> list[str]:
        return list(self.amplitudes)

    @property
    def measured(self) -> list[str]:
        """Metabolites the bias readout sums over — artefact terms excluded."""
        return [m for m in self.amplitudes if m not in ARTEFACT_COMPONENTS]

    def spectrum(self, scale: dict[str, float] | None = None) -> np.ndarray:
        """The truth spectrum, optionally with some metabolites rescaled.

        ``scale`` maps a metabolite to a multiplier on its true concentration;
        anything absent stays at 1. With no scaling this reproduces LCModel's
        own fit to the sum, which is what makes the null test exact.
        """
        scale = scale or {}
        total = np.array(self.composite, dtype=float, copy=True)
        for name, amplitude in self.amplitudes.items():
            factor = scale.get(name, 1.0)
            if factor and amplitude:
                total += factor * amplitude * self.unit_curves[name]
        return total

    def linewidth_ppm(self, reference: str = "NAA") -> float:
        """The linewidth the truth curves already carry, in ppm.

        The floor for any linewidth sweep: apodisation broadens, so no arm below
        this is reachable from this truth. Measured on a singlet rather than
        taken from LCModel's reported FWHM, which is a different statistic —
        0.0565 ppm here against a reported 0.048.
        """
        from .lineshape import measured_fwhm

        name = reference if reference in self.unit_curves else max(
            self.amplitudes, key=lambda m: self.amplitudes[m])
        return abs(measured_fwhm(self.unit_curves[name], self.ppm))

    def scaled_amplitudes(self, scale: dict[str, float] | None = None
                          ) -> dict[str, float]:
        """The truth that goes with :meth:`spectrum` under the same ``scale``."""
        scale = scale or {}
        return {n: a * scale.get(n, 1.0) for n, a in self.amplitudes.items()}


#: The creatine study's non-metabolite background: a single broad Gaussian.
#: RH: "a simple non-metabolite background of a 25 Hz Gaussian at 3.85 ppm".
#: Deliberately *not* realistic — the point is that it is one clean shape whose
#: fit quality can be reasoned about, against the measured composite which is
#: baseline + MM + Lip + residual water + model mismatch all at once.
GAUSSIAN_BACKGROUND_PPM = 3.85
GAUSSIAN_BACKGROUND_FWHM_HZ = 25.0


def gaussian_background(ppm: np.ndarray, *, hzppm: float,
                        centre_ppm: float = GAUSSIAN_BACKGROUND_PPM,
                        fwhm_hz: float = GAUSSIAN_BACKGROUND_FWHM_HZ,
                        amplitude: float = 1.0) -> np.ndarray:
    """A single broad Gaussian standing in for the non-metabolite background.

    **Why swap the background at all.** Everything is reported as a ratio to
    Cre+PCr, so a background the fit handles badly moves **tCr** — and that
    shifts *every* metabolite ratio in common mode, not just the ones near the
    background. RH's creatine work found the largest effect on PCr/tCr. With a
    single fixed composite the study cannot separate "this metabolite is hard"
    from "the background is hard"; swapping the background does.
    """
    fwhm_ppm = fwhm_hz / hzppm
    sigma = fwhm_ppm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return amplitude * np.exp(-((np.asarray(ppm) - centre_ppm) ** 2)
                              / (2.0 * sigma ** 2))


def with_background(truth: "GroundTruth", background: np.ndarray, *,
                    match: str | None = "area") -> "GroundTruth":
    """Copy of ``truth`` with a different non-metabolite background.

    ``match`` rescales the replacement against the original so the comparison is
    about *shape* rather than amount:

    * ``"area"`` (default) — same total non-metabolite signal. This is the
      meaningful one, since what the background does is compete with the
      metabolites for signal.
    * ``"peak"`` — same peak height. Note these are very different: the
      creatine study's 25 Hz Gaussian is 0.196 ppm wide against a composite
      spanning the whole fitted range, so peak-matched it carries only **11 %**
      of the measured area.
    * ``None`` — use the supplied amplitude as given.
    """
    background = np.asarray(background, dtype=float)
    if truth.composite is not None and background.max() > 0:
        if match == "area":
            total = background.sum()
            if total:
                background = background * (truth.composite.sum() / total)
        elif match == "peak":
            background = background * (truth.composite.max() / background.max())
    return GroundTruth(ppm=truth.ppm, amplitudes=dict(truth.amplitudes),
                       unit_curves=dict(truth.unit_curves),
                       composite=background, source=truth.source)


def truth_from_coord(coord: Coord) -> GroundTruth:
    """Build ground truth from a parsed ``.COORD``."""
    amplitudes: dict[str, float] = {}
    unit_curves: dict[str, np.ndarray] = {}
    for name in coord.metabolites:
        conc = coord.concentrations.get(name, 0.0)
        contribution = coord.contribution(name)
        amplitudes[name] = conc
        # A zero-concentration component has a flat (zero) curve, so its unit
        # shape is undefined. Keep it at amplitude zero with a zero shape rather
        # than dividing — it contributes nothing either way, but it must stay in
        # the truth so a fit that invents signal for it is scored as bias.
        unit_curves[name] = contribution / conc if conc else np.zeros_like(contribution)
    return GroundTruth(
        ppm=coord.ppm, amplitudes=amplitudes, unit_curves=unit_curves,
        composite=coord.composite(), source=coord.source,
    )


def read_truth(path: str | Path) -> GroundTruth:
    """Build ground truth straight from a ``.COORD`` on disk."""
    return truth_from_coord(read_coord(path))
