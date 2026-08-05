"""Voigt lineshape for the §3.11 phantom: metabolite T2 plus a T2\\* term.

Two contributions, deliberately separated because they answer different
questions:

* a fixed **1.25 Hz Lorentzian**, standing for metabolite T2 (T2 = 1/(pi*fL)
  = 255 ms). This is a property of the metabolites, not of the shim, so it does
  not move across the sweep.
* a **Gaussian**, standing for T2\\* — intra-voxel B0 dispersion. This is the
  swept variable, and in arm 3 it is replaced by the measured field map so that
  local shim gradient becomes the independent variable.

The sweep targets are stated as the **total Voigt FWHM in ppm**, because that is
how linewidth is quoted and compared against the data. The Gaussian needed to
hit each target follows from the Voigt width approximation, and is what the
simulator actually applies.
"""

from __future__ import annotations

import numpy as np

#: Lorentzian FWHM (Hz) from metabolite T2. Fixed across every arm.
METABOLITE_T2_HZ = 1.25

#: Total Voigt FWHM targets (ppm) for arm 1.
#:
#: 0.04/0.05/0.06 were added to the original 0.02/0.03/0.07/0.09 because the
#: coarse set stepped straight over the range the data actually occupies:
#: `testcsi53` runs a median of 0.048 ppm (0.019-0.096 across the grid) and its
#: centre voxel 0.057. A bias-vs-linewidth curve sampled only outside the
#: observed range would have to be interpolated exactly where it is read.
VOIGT_TARGETS_PPM = (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.09)

#: Olivero & Longbothum (1977), accurate to ~0.02 % — far finer than the
#: linewidth is known.
_VOIGT_A = 0.5346
_VOIGT_B = 0.2166


def voigt_fwhm(lorentzian_hz: float, gaussian_hz: float) -> float:
    """Total Voigt FWHM (Hz) from its Lorentzian and Gaussian components."""
    return (_VOIGT_A * lorentzian_hz
            + np.sqrt(_VOIGT_B * lorentzian_hz ** 2 + gaussian_hz ** 2))


def gaussian_for_target(target_hz: float,
                        lorentzian_hz: float = METABOLITE_T2_HZ) -> float:
    """Gaussian FWHM (Hz) that, with ``lorentzian_hz``, gives ``target_hz``.

    Inverts :func:`voigt_fwhm`. Raises if the target is narrower than the
    Lorentzian alone can be — no Gaussian broadening makes a line *narrower*,
    and silently returning zero would quietly simulate the wrong linewidth.
    """
    inner = (target_hz - _VOIGT_A * lorentzian_hz) ** 2 - _VOIGT_B * lorentzian_hz ** 2
    if inner <= 0:
        raise ValueError(
            f"a {target_hz:.3f} Hz Voigt is unreachable with a "
            f"{lorentzian_hz:.3f} Hz Lorentzian: the Lorentzian alone is "
            f"{voigt_fwhm(lorentzian_hz, 0.0):.3f} Hz"
        )
    return float(np.sqrt(inner))


def apodisation(n_points: int, dwell: float, *, target_ppm: float, hzppm: float,
                lorentzian_hz: float = METABOLITE_T2_HZ) -> np.ndarray:
    """Time-domain weights giving a ``target_ppm`` Voigt line.

    Multiply a FID by this. Lorentzian broadening is ``exp(-pi*fL*t)`` and
    Gaussian is ``exp(-(pi*fG*t)^2 / (4 ln2))``; their product is a Voigt in the
    spectrum, since a product in time is a convolution in frequency.
    """
    target_hz = target_ppm * hzppm
    gaussian_hz = gaussian_for_target(target_hz, lorentzian_hz)
    t = np.arange(n_points) * dwell
    lorentz = np.exp(-np.pi * lorentzian_hz * t)
    gauss = np.exp(-((np.pi * gaussian_hz * t) ** 2) / (4.0 * np.log(2.0)))
    return lorentz * gauss


def measured_fwhm(spectrum: np.ndarray, freqs: np.ndarray) -> float:
    """FWHM (Hz) of the tallest peak, by interpolated half-maximum crossings.

    Verifies that :func:`apodisation` delivers the width it promises; an
    analytic formula never checked against a transform is a formula, not a
    measurement.

    Two things this has to get right, both of which bite at these linewidths:

    * **Pass the absorption line, not the magnitude.** A FID is one-sided, and
      the magnitude spectrum of a one-sided Gaussian is ~1.7x wider than the
      Gaussian it came from. Linewidth is defined on the real part of a
      correctly phased spectrum.
    * **Interpolate the crossings.** At 1.22 Hz bins a 6 Hz line spans five
      points, so counting whole bins underestimates by 15-25 %. Linear
      interpolation across the half-maximum crossing removes almost all of it.
    """
    values = np.asarray(spectrum)
    peak = int(np.argmax(values))
    half = values[peak] / 2.0

    def crossing(step: int) -> float:
        """Where the curve falls through ``half``, walking away from the peak."""
        index = peak
        while 0 <= index + step < len(values) and values[index + step] >= half:
            index += step
        edge = index + step
        if not (0 <= edge < len(values)):
            return float(freqs[index])
        span = values[index] - values[edge]
        frac = 0.0 if span == 0 else (values[index] - half) / span
        return float(freqs[index] + frac * (freqs[edge] - freqs[index]))

    return abs(crossing(1) - crossing(-1))
