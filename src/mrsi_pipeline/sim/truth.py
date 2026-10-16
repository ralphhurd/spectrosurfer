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


#: Width (ppm) over which :func:`extend_composite` rolls the composite to zero.
EXTEND_PPM = 0.4


def extend_composite(truth: "GroundTruth", width: float = EXTEND_PPM) -> "GroundTruth":
    """``truth`` with its composite continued past both window edges.

    A ``.COORD`` exists only on the fitted window (4.3-0.1 ppm), and its
    non-metabolite part is still large at the edges (~0.2 of the NAA peak at
    4.3 ppm in ACC). Rebuilt as an FID, that step rings at both edges (RH,
    2026-10-15: noiseless-fit residual 0.025 / 0.054 of peak, against 0.002 for
    the metabolites alone). Here the composite continues past each edge with a
    raised-cosine decay to zero over ``width`` ppm; window values are untouched
    and the metabolite curves are zero outside. Any width >= 0.2 ppm gave the
    same fit (scripts/ideal_ref).
    """
    ppm = np.asarray(truth.ppm, float)
    d = float(np.median(np.abs(np.diff(ppm))))
    n = max(int(round(width / d)), 1)
    roll = 0.5 * (1 + np.cos(np.pi * np.arange(1, n + 1) / n))
    order = np.argsort(ppm)
    lo = ppm[order[0]] - d * np.arange(1, n + 1)[::-1]
    hi = ppm[order[-1]] + d * np.arange(1, n + 1)
    comp = np.asarray(truth.composite, float)[order]
    new_ppm = np.concatenate([lo, ppm[order], hi])
    new_comp = np.concatenate([(comp[0] * roll)[::-1], comp, comp[-1] * roll])
    zeros = np.zeros(n)
    curves = {k: np.concatenate([zeros, np.asarray(v, float)[order], zeros])
              for k, v in truth.unit_curves.items()}
    return GroundTruth(ppm=new_ppm, amplitudes=dict(truth.amplitudes), unit_curves=curves,
                       composite=new_comp, source=truth.source)


def composite_from(truth: "GroundTruth", donor: "GroundTruth") -> "GroundTruth":
    """``truth``'s metabolites with ``donor``'s non-metabolite composite.

    RH (2026-10-13): one fixed metabolite set, several real non-metabolite
    contributions — spline baseline, MMs and lipids, including whatever
    spatially out-of-band signal the spline absorbed in the donor's fit — so a
    bias difference between runs can only come from the background.

    The donor's composite is put on ``truth``'s ppm axis and scaled so its
    **integrated size relative to the metabolites** is the donor's own: a region
    whose fit carried twice the background per unit metabolite signal still
    does. The integral is what the phantom matches on too
    (:func:`~mrsi_pipeline.sim.phantom._composite_scale`).
    """
    if donor.composite is None:
        raise ValueError("the donor truth carries no composite")

    def metabolite_area(t: "GroundTruth") -> float:
        total = sum(a * t.unit_curves[m] for m, a in t.amplitudes.items())
        return abs(float(np.trapezoid(np.real(total), t.ppm)))

    lo, hi = max(truth.ppm.min(), donor.ppm.min()), min(truth.ppm.max(), donor.ppm.max())
    if lo > truth.ppm.min() + 0.05 or hi < truth.ppm.max() - 0.05:
        raise ValueError(f"donor covers {donor.ppm.min():.2f}-{donor.ppm.max():.2f} ppm, "
                         f"truth {truth.ppm.min():.2f}-{truth.ppm.max():.2f}")
    order = np.argsort(donor.ppm)
    background = np.interp(truth.ppm, donor.ppm[order], np.real(donor.composite)[order])
    donor_ratio = (abs(float(np.trapezoid(np.real(donor.composite), donor.ppm)))
                   / metabolite_area(donor))
    here = abs(float(np.trapezoid(background, truth.ppm)))
    if here:
        background = background * donor_ratio * metabolite_area(truth) / here
    swapped = with_background(truth, background, match=None)
    return swapped


#: Gaussians used to approximate the measured composite. 10 fits testcsi53's to
#: 0.64 % rms / 1.79 % max of its peak. Raising it risks the background absorbing
#: metabolite structure, which is the failure this is meant to avoid.
ANALYTIC_COMPOSITE_K = 10

#: Refuse a fit worse than this (max |residual| / composite peak). A background
#: that does not match is a different experiment, not a cleaner one.
ANALYTIC_COMPOSITE_MAX_RESIDUAL = 0.03

#: Refuse a fit still carrying this much 2 ppm outside the window. The whole
#: point is that it decays on its own; one that does not has just moved the step.
ANALYTIC_COMPOSITE_MAX_TAIL = 0.05

#: Where the analytic composite's high-field tail is rolled to zero, in ppm.
#:
#: Spanning the whole band is what removes the band-edge ringing, but it also
#: put **8 % of the composite's peak at 4.7 ppm — under the water carrier**,
#: where post-ZF ECC estimates its phase. That cost ECC a third of its S/N gain
#: (1.33 -> 1.12 against the measured composite). Rolling the tail to zero by
#: 4.5 ppm keeps the smooth roll-off that fixes the edge while leaving the water
#: clean. ``None`` disables the roll-off and restores the unbounded model.
ANALYTIC_COMPOSITE_TAIL_PPM = 4.5


def analytic_composite(truth: "GroundTruth", *, points: int, dwell: float,
                       hzppm: float, k: int = ANALYTIC_COMPOSITE_K,
                       max_residual: float = ANALYTIC_COMPOSITE_MAX_RESIDUAL,
                       max_tail: float = ANALYTIC_COMPOSITE_MAX_TAIL,
                       tail_ppm: float | None = ANALYTIC_COMPOSITE_TAIL_PPM,
                       ) -> "GroundTruth":
    """``truth`` with its composite replaced by a full-band analytic fit.

    **Why this exists.** The ``.COORD`` composite is realistic but is defined
    only over the fitted range, where it is still **11-15 % of the fit peak** at
    the band edges. Zeroing beyond it is a step of that size, and because the
    Hilbert transform is non-local the ringing is not confined to the edge —
    RH spotted it as "a suspect noise point at the ends of the spectrum". Every
    way of smoothing that step *inside* the window (taper, endpoint subtraction)
    removes or adds signal and shifts the metabolite partition instead.

    A sum of Gaussians fits the same shape and **decays on its own**, so it can
    be evaluated over the whole acquired band and never truncated. Measured on
    the noiseless null, basis-route metabolites, against the measured composite:

    ======================== ======== ======= ======== ======= ======== =======
    composite                edge/sd  Glu     Gln      NAA     MYO      GPC
    ======================== ======== ======= ======== ======= ======== =======
    measured (truncated)      10.0    -0.0 %  +65.0 %  -5.4 %  -11.1 %  +3.2 %
    **analytic (full band)**   3.0    +1.0 %  -26.1 %  +2.2 %   -1.5 %  -3.0 %
    ======================== ======== ======= ======== ======= ======== =======

    The artefact falls 3x and the well-conditioned metabolites all land inside
    ±3 % at once, which no other construction here manages. ⚠️ **The residual
    3.0 is not zero** — that is the basis' own 10 kHz -> 5 kHz cut, a separate
    truncation. ⚠️ **Gln still fails**, so absolute Glx stays unquotable.

    ⚠️ **Not a drop-in for back-comparison.** The biases differ from the
    measured-composite construction, so this is a better *forward* truth, not a
    way to reinterpret runs made against the old one.

    ⚠️ **LCModel reports a smaller ECC "S/N gain" on this background — and that
    is a property of the METRIC, not of ECC.** Measured at matched absolute
    water, 8 replicates, post-ZF ECC S/N gain on the 9x9 sum:

    ==========================  ================
    background                  ECC S/N gain
    ==========================  ================
    measured composite          1.33 +/- 0.02
    25 Hz Gaussian @ peak       1.44 +/- 0.04
    25 Hz Gaussian @ MM09       1.40 +/- 0.02
    **analytic (this)**         **1.12 +/- 0.04**
    ==========================  ================

    🔑 **ECC's actual effect is identical on all of them.** On the NOISELESS 9x9
    sum the NAA peak rises **x1.056 (measured), x1.056 (analytic), x1.078
    (Gaussian)** — background-independent, and small, because post-ZF ECC is not
    a signal gain (see
    :data:`~mrsi_pipeline.sim.phantom.MIN_WATER_RATIO_FOR_ECC`). The spread
    above is in LCModel's *denominator*, i.e. in how well the summed noise
    averaged down, not in the signal.

    ❌ **Three wrong explanations, recorded so they are not re-proposed.**
    (1) That the full-band tail contaminated ECC's phase estimate by sitting
    under the water carrier: it does put 8 % of peak at 4.7 ppm, but rolling
    that to zero by 4.5 ppm (:data:`ANALYTIC_COMPOSITE_TAIL_PPM`, now the
    default) left the gain at 1.08 +/- 0.04 — unchanged. (2) That the water
    linewidth differed: ``shared_gaussian_hz`` takes its floor from the **basis**
    when one is passed, so water is identical across backgrounds. (3) That the
    reported gain was mostly *fit quality* — RH: "we really dont see a lot of
    fit quality difference". It is noise decorrelation; measured, see
    :data:`~mrsi_pipeline.sim.phantom.MIN_WATER_RATIO_FOR_ECC`.

    The returned truth lives on the **full acquired ppm grid**, so it must be
    built with the same ``points``/``dwell``/``hzppm`` the phantom will use.
    """
    from scipy.optimize import least_squares

    from .phantom import WATER_PPM

    ppm = np.asarray(truth.ppm, dtype=float)
    comp = np.asarray(truth.composite, dtype=float)
    order = np.argsort(ppm)
    ppm, comp = ppm[order], comp[order]
    peak = float(np.abs(comp).max())
    if not peak:
        raise ValueError("composite is empty; nothing to approximate")

    def model(p, x):
        p = p.reshape(k, 3)
        return sum(a * np.exp(-((x - c) ** 2) / (2.0 * max(w, 1e-3) ** 2))
                   for a, c, w in p)

    start = np.concatenate([[peak * 0.5, c, 0.25] for c in
                            np.linspace(ppm.min() + 0.2, ppm.max() - 0.2, k)])
    lower = np.concatenate([[-3 * peak, ppm.min() - 1.0, 0.02] for _ in range(k)])
    upper = np.concatenate([[3 * peak, ppm.max() + 1.0, 3.0] for _ in range(k)])
    fit = least_squares(lambda p: model(p, ppm) - comp, start,
                        bounds=(lower, upper), max_nfev=40000)

    residual = float(np.abs(model(fit.x, ppm) - comp).max()) / peak
    if residual > max_residual:
        raise ValueError(
            f"analytic composite fits to only {residual:.1%} of peak "
            f"(limit {max_residual:.1%}); a background that does not match the "
            f"measured one is a different experiment, not a cleaner one")
    tail = float(np.abs(model(fit.x, np.array(
        [ppm.max() + 2.0, ppm.min() - 2.0]))).max()) / peak
    if tail > max_tail:
        raise ValueError(
            f"analytic composite is still {tail:.1%} of peak 2 ppm outside the "
            f"window (limit {max_tail:.1%}); it has moved the step, not removed it")

    # The FFT frequency grid itself, so the phantom's interpolation is exact.
    freqs = np.fft.fftshift(np.fft.fftfreq(points, dwell))
    ppm_full = np.sort(WATER_PPM - freqs / hzppm)
    curves = {name: np.interp(ppm_full, ppm, np.asarray(curve)[order],
                              left=0.0, right=0.0)
              for name, curve in truth.unit_curves.items()}

    background = model(fit.x, ppm_full)
    if tail_ppm is not None:
        # Raised cosine from the fitted range's edge out to `tail_ppm`: exactly
        # 1 everywhere inside the fit, smoothly 0 before the water. The low-field
        # side is unconstrained (nothing lives below 0.1 ppm), so it gets the
        # same width for symmetry.
        width = float(tail_ppm) - float(ppm.max())
        if width <= 0:
            raise ValueError(
                f"tail_ppm {tail_ppm} must sit above the fitted range's "
                f"{ppm.max():.2f} ppm edge")
        window = np.ones_like(ppm_full)
        hi = ppm_full > ppm.max()
        window[hi] = 0.5 * (1.0 + np.cos(np.pi * np.clip(
            (ppm_full[hi] - ppm.max()) / width, 0.0, 1.0)))
        lo = ppm_full < ppm.min()
        window[lo] = 0.5 * (1.0 + np.cos(np.pi * np.clip(
            (ppm.min() - ppm_full[lo]) / width, 0.0, 1.0)))
        background = background * window

    return GroundTruth(ppm=ppm_full, amplitudes=dict(truth.amplitudes),
                       unit_curves=curves, composite=background,
                       source=truth.source)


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
