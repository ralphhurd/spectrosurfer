"""The k-space Fermi filter, in the form the lab's recon actually applies.

The MATLAB computes each axis' weight as::

    fermi_weight = 1 ./ (1 + exp(f - cutoff) / kt)

which divides by ``kt`` **outside** the exponential. A standard Fermi filter is
``1 / (1 + exp((f - cutoff) / kt))``. The difference is not cosmetic — it is a
sharper transition, flatter in the centre and much harder at the edge:

===========  =====  =====  ==========  =====  =====
|k| index        0      2   4 (cutoff)      6     8
===========  =====  =====  ==========  =====  =====
as written   0.991  0.937       0.667  0.213  0.035
standard     0.881  0.731       0.500  0.269  0.119
===========  =====  =====  ==========  =====  =====

This is a bug, but it is the filter **every existing study was reconned with**,
so reproducing a legacy result requires it. Both forms therefore ship, selected
by ``legacy=``, and the corrected form is the default. Measured on the full 9x9
grid of `testcsi53` at the MATLAB's own geometry with post-ZF ECC on, correcting
it gains sub-voxels at no cost: **73 % pass the `<7` denominator gate versus
64 %**, S/N 10 versus 9, at the same median CRLB (5 %SD) and linewidth
(0.048 ppm). The gain is at the grid edge, where the sharper roll-off discards
real signal; at the centre voxel — dominated by low k, where both weightings are
~1 — the two are indistinguishable.

**What the MATLAB's fixed parameters actually specify.** They are
``fermi_cutoff = matrix_size/4`` and ``kt = 2``, and ``cutoff`` is a *radius*.
Read as a correct Fermi in SAGE's convention that is a **50 % diameter, 54.9 %
transition** filter — soft and wide. It has been written up repeatedly as a
"25 % diameter" filter, which mistook the radius for a diameter and made it look
far more aggressive than the lab ever asked for. :func:`matlab_percentages`
returns the right numbers, and they are what a comparison against the MATLAB
should use: **the filter its parameters describe, not the shape its arithmetic
slip produced.**

The slip is nonetheless exactly characterisable — see
:func:`as_written_equivalent`. Dividing by ``kt`` outside the exponential yields
precisely a Fermi of scale 1 with the cutoff shifted out by ``ln kt``, i.e.
diameter 58.7 % and transition 27.5 %. So ``legacy=True`` is not an unprincipled
curve; it is simply a different filter from the one intended, and it is kept for
byte-exact reproduction of prior analyses only.

The default: 75 % diameter, 40 % transition
-------------------------------------------

Apodisation trades SNR against spatial resolution, and a pipeline that assigns
each voxel to an anatomical structure by tissue fraction cares about both: the
partial-volume weighting assumes a voxel's signal came from *that voxel*, so
blur is an unmodelled contamination, not merely a softer picture.

Measured on `testcsi53` (9x9 grid, post-ZF ECC on). PSF metrics are from the
image-domain transform of the k-space window, in units of the **acquired** voxel:

=============  ========  ========  =========  =======  ====  ====  =====
geometry       PSF FWHM  sidelobe  >1 voxel   Cre+PCr   <7    S/N  N_eff
=============  ========  ========  =========  =======  ====  ====  =====
none (boxcar)      1.20     22.0 %     9.6 %      8.0   28 %    6   49.8
90/10 (was)        1.33     20.4 %     6.3 %      7.0   37 %    6   47.2
**75/40 (now)**    1.48      9.6 %     2.1 %      6.0   58 %    8   40.3
MATLAB 50/54.9     1.64      3.6 %     3.4 %      5.0   73 %   10   46.9
=============  ========  ========  =========  =======  ====  ====  =====

Three things decided it:

* **The old 90/10 was dominated.** A 10 % transition is nearly a boxcar, so it
  paid 11 % in PSF width and bought almost no sidelobe suppression (20.4 % vs
  22 % unfiltered). Every geometry below is better on both axes at once.
* **75/40 sits at the minimum of *distant* contamination.** Energy landing
  beyond ±1 acquired voxel bottoms out at ~2 % across a broad basin
  (diameter 72-80, transition 40-60) and **rises again** for the MATLAB's
  heavier filter (3.4 %), whose main lobe is itself wider than a voxel. Heavier
  apodisation is not monotonically cleaner. What apodisation really does here is
  convert *distant* leakage — skull lipid reaching mid-brain — into *local*
  blur, which is the benign kind and partly absorbed by the tissue weighting,
  since a neighbour usually belongs to the same structure.
* **It takes most of the SNR.** Gate pass 37 % -> 58 %, S/N 6 -> 8, median
  Cre+PCr 7 -> 6 %SD. The MATLAB geometry does better still (73 %, S/N 10) but
  costs another 11 % of PSF width *and* more distant contamination — the wrong
  trade for this pipeline. Use ``--fermi-matlab`` to compare against it.

The cost is ~15 % of the measured independent-sample count (N_eff 47.2 -> 40.3),
still roughly double what running without post-zerofill ECC gives.
"""

from __future__ import annotations

import numpy as np

#: MATLAB's fixed parameters: ``fermi_cutoff = matrix_size/4``, ``kt = 2``
#: (``recon_slaser_csi_lcmodel_individual.m`` line 32). ``cutoff`` is a **radius**.
DEFAULT_CUTOFF_FRACTION = 0.25
DEFAULT_KT = 2.0

#: SAGE parameterises a Fermi by the **diameter** at the 50 % point and the
#: transition as the 90 %->10 % width, both as a percentage of the matrix. Our
#: ``cutoff``/``kt`` are a radius and an exponential scale, so::
#:
#:     cutoff = (D/100) * N / 2          D = 200 * cutoff / N
#:     kt     = (T/100) * N / (2 ln 9)   T = 200 * ln9 * kt / N
#:
#: One conversion, shared by the CLI, the GUI and the docs. Quoting a filter in
#: the wrong convention is how ``matrix/4`` came to be written up as a "25 %
#: diameter" filter when it describes a 50 % one.
_LN9 = float(np.log(9.0))

#: The shipped default geometry, in SAGE percentages. Chosen as the SNR /
#: spatial-blurring trade rather than either extreme — see the module docstring.
#: One definition, shared by ``mrsi-recon`` and the Recon tab.
DEFAULT_DIAMETER_PCT = 75.0
DEFAULT_TRANSITION_PCT = 40.0


def sage_percentages(cutoff: float, kt: float, matrix: int) -> tuple[float, float]:
    """``(cutoff, kt)`` -> SAGE's ``(diameter %, transition %)``."""
    return 200.0 * cutoff / matrix, 200.0 * _LN9 * kt / matrix


def sage_parameters(diameter_pct: float, transition_pct: float,
                    matrix: int) -> tuple[float, float]:
    """SAGE's ``(diameter %, transition %)`` -> ``(cutoff, kt)``."""
    return ((diameter_pct / 100.0) * matrix / 2.0,
            (transition_pct / 100.0) * matrix / (2.0 * _LN9))


def matlab_percentages(matrix: int) -> tuple[float, float]:
    """The MATLAB's fixed parameters, read as a **correct** Fermi.

    ``cutoff = matrix/4`` with ``kt = 2`` is, in SAGE's convention, a **50 %
    diameter, 54.9 % transition** filter — a soft, wide roll-off, not the
    aggressive one the "25 %" label long attached to it implied. That label
    mistook the cutoff *radius* for a diameter.

    This is the parameterisation to compare against: the correct filter the
    MATLAB's own numbers describe, rather than the shape its arithmetic slip
    happened to produce.
    """
    return sage_percentages(matrix * DEFAULT_CUTOFF_FRACTION, DEFAULT_KT, matrix)


def as_written_equivalent(cutoff: float, kt: float) -> tuple[float, float]:
    """``(cutoff, kt)`` of the correct Fermi identical to the as-written curve.

    Dividing by ``kt`` outside the exponential does not produce a different
    *family* of curve — it is exactly a Fermi with a different pair of
    parameters::

        1 / (1 + e^(f-c)/kt)  ==  1 / (1 + e^((f - (c + ln kt)) / 1))

    So the legacy filter is a Fermi of scale **1** whose cutoff is shifted out by
    ``ln kt``: on the MATLAB's own numbers, diameter 58.7 % and transition
    27.5 % rather than the intended 50 % and 54.9 %. Wider *and* twice as sharp,
    which is what costs signal at the grid edge.
    """
    return cutoff + float(np.log(kt)), 1.0


def fermi_axis(
    n: int,
    *,
    cutoff: float | None = None,
    kt: float = DEFAULT_KT,
    legacy: bool = False,
) -> np.ndarray:
    """Fermi weights along one k-space axis of length ``n``.

    Distance is measured from ``n/2 + 1`` in MATLAB's 1-based indexing, which is
    index ``n/2`` here.
    """
    if cutoff is None:
        cutoff = n * DEFAULT_CUTOFF_FRACTION
    distance = np.abs(np.arange(n) - n / 2.0)
    if legacy:
        return 1.0 / (1.0 + np.exp(distance - cutoff) / kt)
    return 1.0 / (1.0 + np.exp((distance - cutoff) / kt))


def fermi_weights(
    shape: tuple[int, int],
    *,
    cutoff: float | None = None,
    kt: float = DEFAULT_KT,
    legacy: bool = False,
) -> np.ndarray:
    """Separable 2-D Fermi weights, ``w[kx, ky] = w_x[kx] * w_y[ky]``."""
    nx, ny = shape
    wx = fermi_axis(nx, cutoff=cutoff, kt=kt, legacy=legacy)
    wy = fermi_axis(ny, cutoff=cutoff, kt=kt, legacy=legacy)
    return np.outer(wx, wy)


def apply_fermi(
    kspace: np.ndarray,
    *,
    cutoff: float | None = None,
    kt: float = DEFAULT_KT,
    legacy: bool = False,
) -> np.ndarray:
    """Weight ``(nx, ny, t)`` k-space by the Fermi filter."""
    if kspace.ndim != 3:
        raise ValueError(f"expected (nx, ny, t) k-space; got {kspace.shape}")
    weights = fermi_weights(kspace.shape[:2], cutoff=cutoff, kt=kt, legacy=legacy)
    return kspace * weights[:, :, None].astype(kspace.dtype)
