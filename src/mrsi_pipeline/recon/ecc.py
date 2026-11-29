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

# The array-level ECC -- the water low-pass, the phase model, extrapolation --
# moved to mrs-core 0.1.0 (shared with bruker-mrs and cpb-mrs). Re-exported here
# so every existing import keeps working; the MRSI grid gating below stays.
from mrs_core.ecc import (  # noqa: F401
    DEFAULT_LOWPASS_HZ,
    DEFAULT_REFERENCE,
    DEFAULT_WATER_FLOOR,
    PHASE_MODEL_TAUS_MS,
    TAPER_START,
    TAPER_STOP,
    Extrapolation,
    ReferenceKind,
    ecc_phase,
    phase_from_water,
    phase_model,
    water_hold_index,
    water_reference,
)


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
    #: Degree of the spatial polynomial for the ``"poly"`` / ``"poly_eddy"``
    #: references (:func:`spatiotemporal_phase`). Ignored otherwise.
    poly_order: int = 4
    #: Centre the water low-pass on each voxel's OWN water frequency instead of
    #: the carrier (RH, 2026-11-28). SAGE does this: on testcsi56 s16 its ECC
    #: phase follows a -48 Hz off-resonance water (the ~4.3 ppm out-of-band
    #: water) at +48 Hz, while the carrier-centred +/-40 Hz filter sees only
    #: part of it (+32 Hz) and leaves the water mis-corrected and broad. Matched
    #: against SAGE's coil-14 exports over the first 10 ms (water-weighted
    #: wrapped rms): box 0.66 -> 0.14 rad, top-centre 1.18 -> 0.02-0.07 rad.
    #: See :func:`water_frequency`.
    water_centred: bool = False
    #: Half-width (Hz) around the carrier searched for the water peak. 80 Hz
    #: (0.63 ppm) reaches the -48 Hz water while staying clear of Cr CH2
    #: (3.92 ppm, -93 Hz) and Cho (-185 Hz).
    water_search_hz: float = 80.0


def water_frequency(fid: np.ndarray, sw: float, search_hz: float = 80.0,
                    n_points: int = 512, pad: int = 8192) -> np.ndarray:
    """Each voxel's residual-water frequency (Hz from the carrier), ``fid.shape[:-1]``.

    The magnitude peak of the first ``n_points`` (100 ms at 5 kHz, where water
    dominates) zero-padded to ``pad``, within ``+/- search_hz``. A voxel with no
    water returns wherever its noise peaks -- harmless, since its ECC phase is
    noise either way.
    """
    head = np.asarray(fid)[..., :n_points]
    spec = np.abs(np.fft.fft(head, n=pad, axis=-1))
    freq = np.fft.fftfreq(pad, 1.0 / sw)
    keep = np.abs(freq) <= search_hz
    return freq[keep][np.argmax(spec[..., keep], axis=-1)]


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


#: Spatio-temporal references (Coello et al., MRM 2020;84:11-24, here fitted to
#: each sub-voxel's OWN residual water rather than a separate reference scan).
#: ``"poly"`` smooths the whole time-varying phase in space, B0 frequency
#: included; ``"poly_eddy"`` smooths only the eddy terms and leaves every voxel
#: its own frequency. See :func:`spatiotemporal_phase`.
POLY_REFERENCES = ("poly", "poly_eddy")
DEFAULT_POLY_ORDER = 4


def phase_model_coefficients(water: np.ndarray, sw: float, *,
                             floor: float = DEFAULT_WATER_FLOOR,
                             taus_ms: tuple[float, ...] = PHASE_MODEL_TAUS_MS):
    """The per-voxel fit of :func:`mrs_core.ecc.phase_model`, as coefficients.

    Returns ``(coef, weight, basis, end)``: ``coef`` ``(n_voxels, 2 + K)`` on the
    basis ``[1, t, exp(-t/tau_k)]``; ``weight`` each voxel's water energy over
    its reliable stretch (the fit's own weights, summed); ``basis`` ``(t, 2 + K)``;
    ``end`` each voxel's last fitted sample.
    ``basis @ coef[i]`` reproduces ``phase_model`` for voxel ``i`` exactly
    (linear extrapolation). Kept here rather than in mrs-core, which is shared.
    """
    flat = np.asarray(water).reshape(-1, np.asarray(water).shape[-1])
    n = flat.shape[-1]
    t = np.arange(n) / sw
    basis = np.column_stack(
        [np.ones(n), t] + [np.exp(-t / (tau / 1000.0)) for tau in taus_ms])
    phase = np.unwrap(np.angle(flat), axis=-1)
    magnitude = np.abs(flat)
    coef = np.zeros((flat.shape[0], basis.shape[1]))
    weight = np.zeros(flat.shape[0])
    ends = np.zeros(flat.shape[0], dtype=int)
    min_points = basis.shape[1] + 4
    for i in range(flat.shape[0]):
        m = magnitude[i]
        peak = m.max()
        if not peak > 0:
            continue
        start = int(np.argmax(m))
        below = np.flatnonzero(m[start:] < floor * peak)
        end = start + (int(below[0]) if below.size else n - start)
        end = int(np.clip(end, min_points, n))
        w = m[:end] ** 2
        a = basis[:end] * w[:, None]
        gram = a.T @ basis[:end]
        gram += 1e-12 * np.trace(gram) * np.eye(gram.shape[0])
        coef[i] = np.linalg.solve(gram, a.T @ phase[i, :end])
        weight[i] = float(w.sum())
        ends[i] = end
    return coef, weight, basis, ends


def spatiotemporal_phase(volume: np.ndarray, sw: float, *, order: int = DEFAULT_POLY_ORDER,
                         smooth_frequency: bool = True,
                         lowpass_hz: float = DEFAULT_LOWPASS_HZ,
                         floor: float = DEFAULT_WATER_FLOOR,
                         max_distance: int = 3) -> np.ndarray:
    """A water phase smooth in time AND space, shaped like ``volume`` (rows, cols, t).

    Coello-style (MRM 2020;84:11): the spatio-temporal phase is a low-order
    polynomial in space. Here it is fitted to each sub-voxel's own residual
    water, so no reference scan is needed.

    1. Per voxel, the smooth reference's model on the tapered water
       (:func:`phase_model_coefficients`): ``a0 + a1 t + sum b_k exp(-t/tau_k)``.
    2. Split it into the voxel's own zero-order phase ``phi(0) = a0 + sum b_k``
       -- **never smoothed**: it carries the water's sign (positive, inverted,
       nulled) -- and the time-varying part ``a1 t + sum b_k (exp(-t/tau_k) - 1)``,
       which starts at 0 everywhere and so cannot wrap between voxels.
    3. Fit each time-varying coefficient map with a weighted 2-D polynomial of
       degree ``order`` over the voxels that have water (weights: each voxel's
       water energy). ``smooth_frequency=False`` (``"poly_eddy"``) leaves ``a1``
       per voxel and smooths only the ``b_k``.

    Evaluation is linear in the coefficients, so this equals fitting the
    polynomial to the voxels' modelled trajectories at every t with fixed
    weights. Voxels further than ``max_distance`` from any voxel with water keep
    their own model, as in :func:`_polynomial_phase`: a polynomial must not
    invent the background.
    """
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"spatiotemporal_phase needs (rows, cols, t); got {volume.shape}")
    rows, cols, n = volume.shape
    water = water_reference(volume, sw, lowpass_hz, shape="taper")
    coef, weight, basis, ends = phase_model_coefficients(water, sw, floor=floor)
    own = coef @ basis.T                                    # (voxels, t): the smooth reference

    peak = np.abs(water).max(axis=-1)
    pool = _band_masks(peak).ravel() & (weight > 0)
    terms = (order + 1) * (order + 2) // 2
    if pool.sum() < 2 * terms:
        return own.reshape(volume.shape)

    ii, jj = np.mgrid[0:rows, 0:cols]
    pi_, pj_ = ii.ravel()[pool], jj.ravel()[pool]
    # Centred and scaled to the pool's extent (conditioning, and so ``order``
    # means the same smoothness whatever the grid size).
    ci, cj = (pi_.min() + pi_.max()) / 2, (pj_.min() + pj_.max()) / 2
    si, sj = max((pi_.max() - pi_.min()) / 2, 1), max((pj_.max() - pj_.min()) / 2, 1)
    u, v = ((ii - ci) / si).ravel(), ((jj - cj) / sj).ravel()
    A = np.stack([u ** a * v ** b for a in range(order + 1) for b in range(order + 1 - a)],
                 axis=1)

    # The time-varying basis: t and exp(-t/tau_k) - 1 (zero at t = 0).
    t = basis[:, 1]
    tv_basis = basis[:, 1:].copy()
    tv_basis[:, 1:] -= 1.0
    if not smooth_frequency:
        # 🐛 FIXED 2026-10-11 (every real session broadened 2-5x). Over a short
        # reliable stretch the frequency a1 and the slow exponentials (30, 100
        # ms) are nearly collinear: each voxel's a1 partly compensates its OWN
        # b_k. Keeping a1 while smoothing the b_k broke that compensation. The
        # frequency kept is now the voxel's mean slope over the pool's common
        # window -- a1 plus the exponentials' linear part, which is well
        # determined -- and only the exponentials' CURVATURE (orthogonal to t
        # over that window) is smoothed. Unsmoothed, the phase is identical.
        window = int(np.median(ends[pool]))
        tw = t[:window]
        beta = (tv_basis[:window, 1:] * tw[:, None]).sum(axis=0) / (tw @ tw)
        coef = coef.copy()
        coef[:, 1] = coef[:, 1] + coef[:, 2:] @ beta
        tv_basis[:, 1:] -= beta[None, :] * t[:, None]
    k0 = 1 if smooth_frequency else 2                      # a1 and the b_k, or the b_k only
    sw_ = np.sqrt(weight[pool] / weight[pool].max())[:, None]
    fit, *_ = np.linalg.lstsq(A[pool] * sw_, coef[pool, k0:] * sw_, rcond=None)

    from scipy.ndimage import distance_transform_cdt
    reach = (distance_transform_cdt(~pool.reshape(rows, cols), metric="taxicab")
             <= max_distance).ravel()

    new = coef.copy()
    new[reach, k0:] = (A @ fit)[reach]
    # phi(t) = own phi(0) + the (smoothed) time-varying part. phi(0) = a0 + sum b_k
    # from the ORIGINAL coefficients (the b_k are unchanged by the re-basing).
    phi0 = coef[:, 0] + coef[:, 2:].sum(axis=1)
    phase = phi0[:, None] + new[:, 1:] @ tv_basis.T
    phase[~reach] = own[~reach]
    return phase.reshape(volume.shape)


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
    if settings.water_centred and settings.reference in POLY_REFERENCES:
        raise ValueError(f"water-centred ECC applies to the brick/taper/smooth references, "
                         f"not {settings.reference!r}")
    if settings.water_centred:
        # Demodulate to each voxel's own water, take the reference there, and
        # put the frequency back: the linear term then carries the water's
        # off-resonance through the extrapolated tail as well.
        t = np.arange(np.shape(fid)[-1]) / sw
        ramp = 2 * np.pi * water_frequency(fid, sw, settings.water_search_hz)[..., None] * t
        phase = ecc_phase(fid * np.exp(-1j * ramp), sw,
                          lowpass_hz=settings.lowpass_hz,
                          extrapolation=settings.extrapolation,
                          floor=settings.floor,
                          reference=settings.reference) + ramp
    elif settings.reference in POLY_REFERENCES:
        if settings.extrapolation != "linear":
            raise ValueError(f"the {settings.reference!r} reference continues its fitted "
                             f"frequency (linear extrapolation); got "
                             f"{settings.extrapolation!r}")
        if np.ndim(fid) == 3:
            phase = spatiotemporal_phase(
                fid, sw, order=settings.poly_order,
                smooth_frequency=settings.reference == "poly",
                lowpass_hz=settings.lowpass_hz, floor=settings.floor)
        else:
            # A single voxel or a flat list has no space to be smooth in.
            phase = ecc_phase(fid, sw, lowpass_hz=settings.lowpass_hz,
                              extrapolation="linear", floor=settings.floor,
                              reference="smooth")
    else:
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
