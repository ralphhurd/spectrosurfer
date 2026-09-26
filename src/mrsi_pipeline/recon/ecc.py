"""Eddy-current correction from the voxel's own residual water.

Klose/Webb internal water referencing: the residual water in each voxel carries
the same time-dependent phase that eddy currents and B0 drift impose on the
metabolites, so removing its phase removes theirs.

::

    W(t)      = lowpass(FID)              # residual water, at the carrier
    phi(t)    = unwrap(arg W)
    corrected = FID * exp(-i phi)

The correction is **phase-only** — unit modulus, so it cannot change the
envelope and therefore cannot change per-voxel linewidth. Verified against the
SAGE reference: ``|FID_ecc / FID_noecc| = 1.0000000`` to 3.6e-07.

**Step three is a free parameter, and it matters more than the rest.** Residual
water falls ~40x between 20 ms and 200 ms, so past that ``arg W`` is tracking
noise, not field. Whatever is done there — hold, extrapolate, or follow the
noise — is where the tail behaviour (and any denoising effect) comes from, which
is why it is exposed rather than hardcoded (``docs/recon-plan.md`` §3.4).

Applied on the **acquired grid**, after coil combination and before zero-filling:
that is the physical correction. The optional second pass on the zero-filled
array is a different thing entirely — it removes an interpolation artefact, not
a field effect — and stays off until the §3.11 bias study clears it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

#: Half-width of the water low-pass (Hz). Metabolites sit >300 Hz from water
#: (NAA is 2.69 ppm away, ~345 Hz at 3 T), so anything well under that isolates
#: water. 40 Hz is the measured optimum against the SAGE reference — swept over
#: 10-200 Hz, brick-wall and Gaussian, with and without zero-padding.
DEFAULT_LOWPASS_HZ = 40.0

#: Water is considered lost once its magnitude falls this far below its peak.
#: Past that point ``arg W`` is noise.
DEFAULT_WATER_FLOOR = 0.02

Extrapolation = Literal["hold", "linear", "none"]

#: How the reference phase is obtained.
#:
#: * ``"brick"`` -- **the default, for now.** Brick-wall low-pass at
#:   ``lowpass_hz`` and the raw ``unwrap(arg W)`` up to the hold point. This is
#:   the original implementation, tuned against SAGE.
#: * ``"smooth"`` -- raised-cosine low-pass (flat to 0.6x, zero by 1.5x
#:   ``lowpass_hz``) and a **smooth phase model** fitted to it (see
#:   :func:`phase_model`).
#: * ``"taper"`` -- the raised-cosine low-pass with the raw ``unwrap(arg W)``
#:   and the usual hold/extrapolation: brick-wall's behaviour minus the ringing.
#:   This is what the ``smooth`` recon uses for the **per-coil** stage.
#:
#: ⚠️ Why per-coil is ``taper`` and not ``smooth`` (RH, troy_3t2 8_2 voxels
#: (17,17) and (23,17), 2026-09-23). A single coil's residual water is noisy,
#: and in CSF-nulled voxels it beats (two compartments, a null ~55 ms in). The
#: phase model then misfits differently coil by coil, the coils are combined
#: carrying different phase trajectories, and the sum shows a high-frequency
#: ripple across 3.7-4.6 ppm -- the artefact first seen with CSF-null residual
#: water. Applying the model only to the COMBINED signal (post-zero-fill, or
#: acquired-grid) and the raw tapered phase per coil removes it: 0 of 315
#: sub-voxels flagged on either troy series, against 1 with ``smooth``
#: everywhere and ~50 with brick-wall (its +-40 Hz sidebands).
#:
#: ⚠️ Why ``smooth`` exists (RH/2026-09-23, troy_3t2 + testcsi35 + the SAGE
#: fixtures). The brick-wall edge rings: the reference phase carries a
#: ~0.05 rad oscillation AT the cutoff frequency, and applying ``exp(-i phi)``
#: stamps that onto every signal as phase modulation -- symmetric sidebands at
#: +-``lowpass_hz`` around water AND every metabolite, ~1.5-2 % each. Moving the
#: cutoff moves them (25/40/60/80 Hz -> 26/42/63/81 Hz); without ECC they are
#: absent. SAGE's own correction has ~0.003 rad there. They were first taken
#: for gradient-vibration sidebands and are what HSVD water removal was
#: over-fitting at 4.4 ppm. ``smooth`` removes them, tracks SAGE at least as
#: well (<20 ms 0.052 vs 0.056 rad; 20-80 ms 0.22 vs 0.27 on the zf fixture),
#: and decorrelates noise at least as much (fixture N_eff 80 vs 68 of 81).
ReferenceKind = Literal["brick", "taper", "smooth"]
DEFAULT_REFERENCE: ReferenceKind = "brick"
#: Raised-cosine edges, as fractions of ``lowpass_hz``.
TAPER_START, TAPER_STOP = 0.6, 1.5
#: Decay constants (ms) of the exponential terms in the phase model. Eddy
#: currents on a clinical system span roughly 1-100 ms; a fixed dictionary keeps
#: the fit linear, so it is fast and cannot fail to converge.
PHASE_MODEL_TAUS_MS = (1.0, 3.0, 10.0, 30.0, 100.0)


def water_reference(
    fid: np.ndarray, sw: float, lowpass_hz: float = DEFAULT_LOWPASS_HZ,
    shape: Literal["brick", "taper"] = "brick",
) -> np.ndarray:
    """Isolate residual water by low-passing about the carrier.

    ``fid`` may be any shape with time last. Residual water sits at the carrier
    in this acquisition (measured: +1.2 Hz), so no demodulation is needed.
    ``shape="taper"`` uses a raised-cosine edge instead of a brick wall, so the
    reference does not ring at the cutoff (see :data:`ReferenceKind`).
    """
    n = fid.shape[-1]
    freqs = np.abs(np.fft.fftfreq(n, 1.0 / sw))
    spectrum = np.fft.fft(fid, axis=-1)
    if shape == "brick":
        window = (freqs < lowpass_hz).astype(float)
    elif shape == "taper":
        lo, hi = TAPER_START * lowpass_hz, TAPER_STOP * lowpass_hz
        window = np.where(freqs <= lo, 1.0, np.where(
            freqs >= hi, 0.0, 0.5 * (1.0 + np.cos(np.pi * (freqs - lo) / (hi - lo)))))
    else:
        raise ValueError(f"unknown low-pass shape {shape!r}")
    return np.fft.ifft(spectrum * window, axis=-1)


def phase_model(
    water: np.ndarray,
    sw: float,
    *,
    floor: float = DEFAULT_WATER_FLOOR,
    taus_ms: tuple[float, ...] = PHASE_MODEL_TAUS_MS,
    extrapolation: Extrapolation = "linear",
) -> np.ndarray:
    """A smooth model of ``unwrap(arg W)``, per voxel, shaped like ``water``.

    ``phi(t) = a0 + a1*t + sum_k b_k exp(-t/tau_k)``, fitted by least squares
    weighted by ``|W|^2`` over each voxel's own reliable stretch (from its water
    peak until ``|W|`` falls below ``floor`` of that peak), then evaluated over
    the whole FID. The exponentials carry the eddy currents, ``a1`` the voxel's
    frequency offset, so past the data the model *is* a linear continuation.

    The model cannot represent an oscillation, so truncation ringing and noise in
    the reference do not reach the correction. ``extrapolation="hold"`` freezes
    the model at the end of the reliable stretch instead of continuing it.
    """
    water = np.asarray(water)
    shape = water.shape
    flat = water.reshape(-1, shape[-1])
    n = shape[-1]
    t = np.arange(n) / sw
    basis = np.column_stack(
        [np.ones(n), t] + [np.exp(-t / (tau / 1000.0)) for tau in taus_ms])
    phase = np.unwrap(np.angle(flat), axis=-1)
    magnitude = np.abs(flat)
    out = np.empty_like(phase)
    min_points = basis.shape[1] + 4
    for i in range(flat.shape[0]):
        m = magnitude[i]
        peak = m.max()
        if not peak > 0:
            out[i] = phase[i]
            continue
        start = int(np.argmax(m))
        below = np.flatnonzero(m[start:] < floor * peak)
        end = start + (int(below[0]) if below.size else n - start)
        end = int(np.clip(end, min_points, n))
        weights = m[:end] ** 2
        a = basis[:end] * weights[:, None]
        gram = a.T @ basis[:end]
        gram += 1e-12 * np.trace(gram) * np.eye(gram.shape[0])
        coef = np.linalg.solve(gram, a.T @ phase[i, :end])
        model = basis @ coef
        if extrapolation == "hold" and end < n:
            model[end:] = model[end - 1]
        out[i] = model
    return out.reshape(shape)


def water_hold_index(
    water: np.ndarray, floor: float = DEFAULT_WATER_FLOOR
) -> int:
    """First sample where the water magnitude has decayed below ``floor``.

    Measured from the peak rather than from ``t=0``: the water envelope often
    rises for the first millisecond or two.
    """
    magnitude = np.abs(water)
    if magnitude.ndim > 1:
        magnitude = magnitude.reshape(-1, magnitude.shape[-1]).mean(axis=0)
    peak = magnitude.max()
    if peak <= 0:
        return magnitude.size
    below = np.flatnonzero(magnitude < floor * peak)
    return int(below[0]) if below.size else magnitude.size


def ecc_phase(
    fid: np.ndarray,
    sw: float,
    *,
    lowpass_hz: float = DEFAULT_LOWPASS_HZ,
    extrapolation: Extrapolation = "linear",
    hold_index: int | None = None,
    floor: float = DEFAULT_WATER_FLOOR,
    reference: ReferenceKind = DEFAULT_REFERENCE,
) -> np.ndarray:
    """The phase to remove, shaped like ``fid``.

    ``reference`` selects the brick-wall + raw-phase original or the smooth
    taper + phase-model reference; see :data:`ReferenceKind`.

    ``extrapolation`` governs behaviour once water has decayed:

    * ``"hold"`` — freeze the phase at ``hold_index``. Conservative: adds no
      structure where there is no measurement.
    * ``"linear"`` — **the default.** Continue at the average slope measured over
      the reliable stretch, i.e. treat the residual as a constant frequency
      offset, which is what an off-resonance voxel actually does. Measured
      against the SAGE reference matrix this is decisively the best of the three
      (see the table below); ``hold`` under-delivers and ``none`` is worse than
      no correction at all.
    * ``"none"`` — follow ``arg W`` throughout, noise included. This is closest
      to what SAGE appears to do late in the FID, and is what produces the
      pseudo-random tail phase behind the decorrelation in §2.3.
    """
    if reference == "smooth":
        if extrapolation not in ("linear", "hold", "none"):
            raise ValueError(f"unknown extrapolation {extrapolation!r}")
        return phase_model(
            water_reference(fid, sw, lowpass_hz, shape="taper"), sw,
            floor=floor, extrapolation=extrapolation)
    if reference not in ("brick", "taper"):
        raise ValueError(f"unknown ECC reference {reference!r}")
    return phase_from_water(
        water_reference(fid, sw, lowpass_hz, shape=reference),
        extrapolation=extrapolation, hold_index=hold_index, floor=floor,
    )


def phase_from_water(
    water: np.ndarray,
    *,
    extrapolation: Extrapolation = "linear",
    hold_index: int | None = None,
    floor: float = DEFAULT_WATER_FLOOR,
) -> np.ndarray:
    """The phase to remove, given the water signal itself.

    Split out of :func:`ecc_phase` so the water can come from **an acquired
    unsuppressed reference** rather than from the metabolite FID's own residual.
    Single-voxel acquisitions collect that reference explicitly (8 unsuppressed
    frames ahead of the suppressed averages), and it is a far better estimate
    than residual water: it is ~40x larger and is not contaminated by the
    metabolites it is being used to correct.

    ⚠️ ``water`` must already be isolated. :func:`ecc_phase` low-passes the FID
    to get there; an acquired reference needs no isolation and must not be
    low-passed a second time on the assumption that it does.
    """
    phase = np.unwrap(np.angle(water), axis=-1)

    if extrapolation == "none":
        return phase

    index = water_hold_index(water, floor) if hold_index is None else hold_index
    index = int(np.clip(index, 1, phase.shape[-1]))
    if index >= phase.shape[-1]:
        return phase

    held = phase[..., index - 1][..., None]
    if extrapolation == "hold":
        tail = np.broadcast_to(held, phase[..., index:].shape)
    elif extrapolation == "linear":
        # Average slope over the reliable stretch, continued forward.
        span = max(index // 2, 1)
        slope = (
            (phase[..., index - 1] - phase[..., index - 1 - span]) / span
        )[..., None]
        steps = np.arange(1, phase.shape[-1] - index + 1, dtype=float)
        tail = held + slope * steps
    else:
        raise ValueError(f"unknown extrapolation {extrapolation!r}")

    return np.concatenate([phase[..., :index], tail], axis=-1)


@dataclass
class ECCSettings:
    """How the correction is applied; round-trips through the config."""

    lowpass_hz: float = DEFAULT_LOWPASS_HZ
    extrapolation: Extrapolation = "linear"
    floor: float = DEFAULT_WATER_FLOOR
    #: Brick-wall + raw phase, or taper + smooth phase model. See
    #: :data:`ReferenceKind` for why the second exists.
    reference: ReferenceKind = DEFAULT_REFERENCE
    #: Remove only the TIME-VARYING part of the water phase, leaving phi(0) in
    #: place. 🔑 The eddy current is what varies with t; phi(0) is the water's
    #: own zeroth-order phase, which before T1/B1-insensitive suppression was
    #: designed in, depends on T1 and B1, and therefore differs sub-voxel to
    #: sub-voxel — it can be in phase with the metabolites, nulled, or INVERTED.
    #: Subtracting it transfers that error onto the metabolites: a voxel whose
    #: water was inverted comes out with its metabolites 180 deg from its
    #: neighbours', and they then cancel when sub-voxels are averaged.
    #:
    #: Measured on testcsi50 series 8 (15x11, 17 of 165 sub-voxels inverted):
    #: ECC took the NAA phase spread from 0.261 to 0.420 and the coherent
    #: fraction on averaging from 0.851 to 0.760. On series 4, whose water is
    #: uniform, it changed nothing either way.
    #:
    #: ⚠️ Off restores the old behaviour exactly, for reproducing prior work.
    zeroth_order: bool = True

    #: Refuse a voxel's own water as the phase reference when its LIPID exceeds
    #: that water by more than this, and take the neighbours' phase instead.
    #: ``None`` disables the check, which is what every existing analysis was
    #: made with. See :func:`reference_quality` for why the ratio is the right
    #: measure and not the ECC passband content.
    lipid_limit: float | None = None
    #: ppm<->Hz scale. Needed only to locate the lipid and water bands, so it
    #: is required when ``lipid_limit`` is set and ignored otherwise.
    hzppm: float = 0.0
    #: Average each voxel's phase trajectory over a neighbourhood of this
    #: radius before applying it: 1 gives 3x3. 0 disables. Threshold-free
    #: alternative to ``lipid_limit`` -- see :func:`_smooth_phase`.
    spatial_smooth: int = 0
    #: Order of the surface fitted to the good voxels' phase and used for the
    #: flagged ones. 0 falls back to the neighbour rule, which CANNOT reach a
    #: contiguous patch -- see :func:`_polynomial_phase`.
    lipid_fit_order: int = 2


#: Lipid band, and the residual water it has to compete with, in ppm.
LIPID_BAND_PPM = (0.5, 2.0)
WATER_BAND_PPM = (4.3, 5.4)
#: What LCModel fits. A voxel is worth CORRECTING if it has signal here.
METAB_BAND_PPM = (0.5, 4.0)


def _band_masks(band_signal: np.ndarray) -> np.ndarray:
    """Is there real signal here, as opposed to background air?

    The same 20%-of-the-90th-percentile rule for water and for metabolites, so
    the two selections differ only in WHICH band they look at.
    """
    return band_signal > 0.2 * np.percentile(band_signal, 90)

#: A voxel whose lipid exceeds its residual water by more than this cannot
#: reference its own water. Measured on testcsi30 s8: the grid median ratio is
#: 0.23, but 15 of 165 voxels exceed 1.0 and they sit together in one corner.
#:
#: ⚠️⚠️ **THE GATE IS NOT GENERAL, and RH established why.** It gains only where
#: the lipid is OUT OF BAND -- ripple whose phase is unrelated to the
#: metabolites, so using it as the ECC reference stamps a wrong phase onto them.
#: Lipid that is genuinely INSIDE the voxel shares the metabolites' phase, and
#: replacing that voxel's phase degrades the fit. 🔑 **A lipid/water AMPLITUDE
#: ratio cannot distinguish the two cases**, so the gate fires on both and only
#: half of what it catches is worth catching. RH: *"it only gains if out of band
#: lipid (wrong phase) is present. For lipid that is in the voxel (same phase as
#: metabolites) it degrades the result."*
#:
#: That is the measured pattern: testcsi30 s8 gains 14 passing sub-voxels, while
#: testcsi50 s8 and testcsi51 s6 gain NOTHING at the region level and make more
#: voxels worse than better -- testcsi51's c09_r12 goes 0.029 to 0.053 ppm. ⚠️
#: Their region counts and FWHM range are BIT-IDENTICAL between arms, so the
#: damage is invisible on the summary line. Off by default in both the CLI and
#: the GUI; the real fix is at the scanner, ensuring residual water dominates.
#:
#: 0.5 rather than 1.0 because RH compared voxel (11,15) of testcsi30 s8 at
#: 0/0.3/0.5/0.7/1.0 and judged 0.5 best by eye; it sits at ratio 0.91, so a
#: limit of 1.0 never touches it. ⚠️ Nothing reads this on the default path --
#: the gate is off unless a limit is passed -- so it documents the judged value
#: rather than setting it. Keep it equal to the GUI spin's default.
DEFAULT_LIPID_LIMIT = 0.5


def reference_quality(volume: np.ndarray, sw: float, hzppm: float, *,
                      with_water: bool = False):
    """Lipid-to-residual-water amplitude per voxel. Large means untrustworthy.

    ⚠️ The lipid does NOT reach the ECC lowpass: at 1.3 ppm it sits ~435 Hz
    from the carrier and the +/-40 Hz filter rejects it (measured: the in-band
    content tracks the water, 0.78-0.86x, in good and bad voxels alike). The
    damage is subtler. When the water is weak and the lipid is 2-3x larger,
    what survives the filter at later ``t`` is a BEAT at the water-lipid
    difference, so ``arg W(t)`` ripples; ECC then applies that ripple to the
    metabolites as sidebands. RH: "out of band lipid ripple doesnt share phase
    with the metabolites ... kind of destroys the spectral quality."

    So this measures the *competition*, not what lands in the passband.

    🔑 **Evaluate it at whatever stage ECC is being applied, never once on the
    combined image.** Coil combination is itself a lipid suppressor: water adds
    coherently across channels while lipid, arising from scattered origins with
    different coil sensitivities, does not. Measured on testcsi_test (a study
    with no lipid problem at all by the combined measure):

    ========================  ==================  ===============
    stage                     median lipid/water  voxels over 1.0
    ========================  ==================  ===============
    combined image                          0.14         0 of 81
    a single channel                   1.05-1.20        17-24
    ========================  ==================  ===============

    31 of its 32 channels hold at least one voxel over the limit. So the
    combined ratio UNDERSTATES per-channel contamination about sevenfold, and
    gating ``--ecc-per-coil`` on it would leave every channel's correction
    keyed to lipid-dominated water. RH: "per coil lip/water ratio is probably a
    good idea if ecc is to be applied on a per coil basis. the post zf ecc can
    take care of any differences caused by coil combination."
    """
    points = volume.shape[-1]
    spec = np.fft.fftshift(np.fft.fft(volume, axis=-1), axes=-1)
    hz = np.fft.fftshift(np.fft.fftfreq(points, d=1.0 / sw))
    ppm = 4.7 - hz / hzppm
    lip = np.abs(spec[..., (ppm >= LIPID_BAND_PPM[0]) & (ppm <= LIPID_BAND_PPM[1])]).sum(-1)
    wat = np.abs(spec[..., (ppm >= WATER_BAND_PPM[0]) & (ppm <= WATER_BAND_PPM[1])]).sum(-1)
    met = np.abs(spec[..., (ppm >= METAB_BAND_PPM[0]) & (ppm <= METAB_BAND_PPM[1])]).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(wat > 0, lip / wat, np.inf)
    return (ratio, wat, met) if with_water else ratio


def _neighbour_phase(phase: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Replace each bad voxel's phase trajectory with its neighbours' mean.

    🔑 Licensed by the field's own smoothness: where water IS trustworthy, a
    voxel's water phase sits **0.3 degrees** from the mean of its four
    neighbours (testcsi30 s8, 125 voxels). Eddy currents are a smooth function
    of position, so a voxel that cannot measure its own phase can borrow one --
    and independent per-voxel estimation was discarding that redundancy.

    Averaged as unit vectors, so it is a circular mean and cannot be dragged by
    a wrap. Voxels with no good neighbour keep their own phase and stay flagged.
    """
    if phase.ndim < 3 or not bad.any():
        return phase
    out = phase.copy()
    rows, cols = bad.shape
    for i, j in zip(*np.nonzero(bad)):
        good = [(a, b) for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
                if 0 <= a < rows and 0 <= b < cols and not bad[a, b]]
        if good:
            stack = np.stack([np.exp(1j * phase[a, b]) for a, b in good])
            out[i, j] = np.angle(stack.mean(axis=0))
    return out


def _polynomial_phase(phase: np.ndarray, bad: np.ndarray, usable: np.ndarray,
                     order: int = 2, max_distance: int = 3
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Fit a smooth 2-D surface to the GOOD voxels' phase, use it for the bad.

    🔑 Written because the neighbour fallback does not work on the shape the
    problem actually has. Lipid contamination is never scattered -- it is a
    CORNER -- so a flagged voxel is usually surrounded by other flagged ones.
    Measured on testcsi30 s8: **9 of 15 flagged sub-voxels had no good
    neighbour at all** and were therefore left completely uncorrected, which is
    exactly what RH saw in panel C: "nothing in 10,14 or 10,13. maybe a small
    effect in 10,15" -- and (10,15) was the one with two good neighbours.

    A surface fitted to all ~150 good voxels at once can reach into a patch
    that no local rule can. The field is smooth to 0.3 degrees between
    neighbours, so a low order is enough and a high one would only chase noise.

    ⚠️ Fitted to the COMPLEX unit vector, never to the angle: phase wraps, and
    a polynomial through wrapped values is meaningless.

    ⚠️ A corner is where extrapolation is weakest, so voxels further than
    ``max_distance`` from any good voxel are LEFT ALONE and returned in the
    second value. Inventing a phase for them would be worse than admitting the
    data cannot say.
    """
    rows, cols = bad.shape
    fit_on = usable & ~bad
    if fit_on.sum() < (order + 1) * (order + 2) // 2 or not bad.any():
        return phase, np.zeros_like(bad)

    ii, jj = np.mgrid[0:rows, 0:cols]
    # Centred and scaled, or ii**2 reaches ~1000 and the fit is ill-conditioned.
    u = (ii - (rows - 1) / 2) / max((rows - 1) / 2, 1)
    v = (jj - (cols - 1) / 2) / max((cols - 1) / 2, 1)
    terms = [u**a * v**b for a in range(order + 1)
             for b in range(order + 1 - a)]
    A = np.stack([t.ravel() for t in terms], axis=1)

    flat = np.exp(1j * phase).reshape(rows * cols, -1)
    coef, *_ = np.linalg.lstsq(A[fit_on.ravel()], flat[fit_on.ravel()],
                               rcond=None)
    predicted = A @ coef

    # Distance to the nearest voxel the fit was built on, so the corner cannot
    # be filled from arbitrarily far away.
    dist = np.full(bad.shape, np.inf)
    gi, gj = np.nonzero(fit_on)
    for i, j in zip(*np.nonzero(bad)):
        dist[i, j] = np.min(np.abs(gi - i) + np.abs(gj - j))
    reachable = bad & (dist <= max_distance)

    out = phase.reshape(rows * cols, -1).copy()
    out[reachable.ravel()] = np.angle(predicted[reachable.ravel()])
    return out.reshape(phase.shape), bad & ~reachable


def gate_summary(volume: np.ndarray, sw: float, hzppm: float, limit: float,
                 max_distance: int = 3) -> dict:
    """Counts for reporting the lipid gate, using the SAME rules it applies.

    Shared with the correction rather than reimplemented, so the numbers a run
    prints cannot drift from the numbers it acted on.

    ⚠️ The two selections look alike and are not. Choosing TARGETS by water --
    which this did at first -- drops a voxel with very weak water before the
    lipid ratio is consulted, and weak water beside strong lipid is precisely
    the case the gate exists for. It cost 4 of 165 sub-voxels on testcsi30 s8.
    Targets are now chosen on metabolite signal and all 40 over the ratio are
    flagged; the fit pool is still water, because water is what the phase came
    from.
    """
    quality, water, metab = reference_quality(volume, sw, hzppm, with_water=True)
    # 🔑 TWO DIFFERENT QUESTIONS, and they were conflated.
    #   "may this voxel DEFINE the surface?"  -> it needs real WATER, since the
    #                                            phase being fitted came from it
    #   "is this voxel worth CORRECTING?"     -> it needs real METABOLITES
    # Selecting targets on water dropped the worst cases before the lipid ratio
    # was consulted: weak water with strong lipid is exactly what this exists
    # for. Measured before the fix: 4 of 165 sub-voxels on testcsi30 s8 were
    # over the ratio and silently excluded.
    bad = (quality > limit) & _band_masks(metab)
    fit_on = _band_masks(water) & ~bad
    unreachable = np.zeros_like(bad)
    if bad.any() and fit_on.any():
        gi, gj = np.nonzero(fit_on)
        for i, j in zip(*np.nonzero(bad)):
            if np.min(np.abs(gi - i) + np.abs(gj - j)) > max_distance:
                unreachable[i, j] = True
    elif bad.any():
        unreachable = bad.copy()      # nothing to fit from: none can be reached
    return {"flagged": bad, "unreachable": unreachable, "pool": int(fit_on.sum())}


def _smooth_phase(phase: np.ndarray, radius: int = 1) -> np.ndarray:
    """Circular-average each voxel's phase trajectory with its neighbours.

    🔑 The threshold-free version of the lipid gate, and the better-founded of
    the two. Eddy currents are a smooth function of POSITION -- measured on
    testcsi30 s8, a water-dominated voxel's phase sits **0.3 degrees** from the
    mean of its four neighbours -- so estimating every voxel's phase in
    isolation throws that redundancy away. Averaging over a small neighbourhood
    keeps the field and suppresses whatever is peculiar to one voxel, with no
    ratio to tune and no cliff to fall off.

    ⚠️ It is a SPATIAL average of the phase, never of the signal: the
    correction stays phase-only, so ``|corrected| == |fid|`` still holds
    exactly and the lineshape cannot be touched.

    Averaged as unit vectors, so wraps cannot drag the mean.
    """
    if phase.ndim < 3:
        return phase
    rows, cols = phase.shape[0], phase.shape[1]
    unit = np.exp(1j * phase)
    acc = np.zeros_like(unit)
    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            acc += np.roll(np.roll(unit, di, axis=0), dj, axis=1)
    # ⚠️ np.roll WRAPS, so the grid edges borrow from the opposite side. The
    # analysed sub-voxels sit well inside the zero-filled array, so the wrapped
    # region is background the pipeline never reads -- but do not reuse this on
    # an array whose edge matters.
    return np.angle(acc)


def apply_ecc(
    fid: np.ndarray,
    sw: float,
    settings: ECCSettings | None = None,
    **kwargs,
) -> np.ndarray:
    """Remove the water-referenced phase from ``fid``.

    Phase-only by construction, so ``|corrected| == |fid|`` exactly.
    """
    settings = settings or ECCSettings(**kwargs)
    phase = ecc_phase(
        fid, sw,
        lowpass_hz=settings.lowpass_hz,
        extrapolation=settings.extrapolation,
        floor=settings.floor,
        reference=settings.reference,
    )
    if settings.lipid_limit is not None and settings.hzppm:
        quality, water, metab = reference_quality(fid, sw, settings.hzppm,
                                                  with_water=True)
        # Targets are chosen on METABOLITE signal, the fit pool on WATER --
        # see the note in gate_summary for why conflating them was wrong.
        bad = (np.asarray(quality) > settings.lipid_limit) & _band_masks(metab)
        usable = _band_masks(water)
        if settings.lipid_fit_order:
            phase, unreachable = _polynomial_phase(
                phase, bad, usable, order=settings.lipid_fit_order)
        else:
            phase = _neighbour_phase(phase, bad)
    if settings.spatial_smooth:
        phase = _smooth_phase(phase, radius=settings.spatial_smooth)
    if not settings.zeroth_order:
        # phi(t) - phi(0): the eddy current only, leaving the water's own
        # zero-order phase in place. ⚠️ Off by default: removing phi(0) leaves
        # the residual water MIS-PHASED, and its dispersive wing then has to be
        # absorbed by the baseline spline, which broadens and mis-phases the
        # region fit. Water inversion is a SIGN, not an arbitrary phase (RH), so
        # the right correction is full ECC plus a discrete flip -- see
        # recon/phase.py -- not a partial ECC.
        phase = phase - phase[..., :1]
    return fid * np.exp(-1j * phase)
