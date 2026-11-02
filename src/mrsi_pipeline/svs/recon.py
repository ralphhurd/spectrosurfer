"""Single-voxel reconstruction: combine, per-frame ECC, pure water subtraction.

Five steps, following Hurd et al., *Utility of Residual Water in Proton MR
Spectroscopy* (ISMRM 2213)::

    per coil:   de-cycle and average the water frames -> W_c
    combine:    weight and phase from W_c, applied to every frame  (keeping frames)
    frequency:  align each frame's residual water onto the median offset
    ECC:        per frame, from THAT FRAME's own residual water
    average:    the corrected frames
    PWS:        subtract a scaled pure-water signal built as W - S

**Why the water reference changes the combination.** The MRSI path derives each
channel's phase and weight from the metabolite signal's own first point, because
that is all it has. Here the unsuppressed reference is ~40x larger and carries
the same channel phase and sensitivity, so it estimates both far better — and it
is not contaminated by the metabolites being combined.

The weighting is deliberately the **same estimator** as MRSI's — amplitude
squared, i.e. ``sum(w^2 * s) / sum(w^2)`` — so an SVS-versus-MRSI comparison is
not confounded by a different combiner. Only the *source* of ``w`` changes.

**ECC is applied per frame, from each frame's own residual water.** The protocol
leaves 1-5 % of the water signal *by design*, so every suppressed average
carries a strong internal reference — and correcting each average separately
also removes the frame-to-frame phase drift that would otherwise broaden the
line on averaging. This is why the frames are kept through coil combination
rather than averaged per channel first.

**Pure water subtraction (PWS), Figure 1 of the abstract.** After ECC::

    pure = W - S            water reference minus suppressed spectrum
    S'   = S - beta * pure  scaled, to leave a chosen residual

The subtraction ``W - S`` is the point: both carry the *same* metabolite signal,
so the metabolites cancel and what remains is **water only**. Subtracting that
removes the water resonance *and the baseline artifacts that scale with it* —
which a metabolite-blind filter such as HLSVD cannot do, because it has no way
to know which baseline structure belongs to water.

⚠️ **The default target is ZERO, because this output is for the fit.** Residual
water carries voxel temperature and deoxy-Hb line shape, so it is left in the
*acquisition* by design — but those are measured on
:attr:`SVSResult.fid_before_pws`, which is retained. What LCModel is handed has
no use for the residual beyond loading its spline. Pass ``--target-residual`` to
keep some (the abstract's worked example takes 6.5 % to 1 %).

**Per-average frequency alignment is available but OFF by default**
(:func:`align_frequency`). It is the residual-water phase/frequency correction
of Webb et al. 1994 and it was expected to help. ⚠️ **It did not.** Measured
drift on both example acquisitions is small — ~1.5 Hz scatter, 0.05 ppm
peak-to-peak — and switching it on made LCModel's reported linewidth *worse* on
both voxels (0.067 to 0.086 ppm, and 0.186 to 0.201). Frame-to-frame frequency
is not what limits these acquisitions, and correcting an estimate that is mostly
noise adds jitter rather than removing it. Turn it on only for data whose drift
has been measured and is large.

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

from ..recon.ecc import (DEFAULT_LOWPASS_HZ, Extrapolation, ecc_phase,
                        phase_from_water, water_reference)

# Per-shot alignment, PWS and the water-line QC moved to mrs-core 0.1.0 (shared
# with bruker-mrs and cpb-mrs); re-exported so existing imports keep working.
from mrs_core.align import (  # noqa: F401
    _FREQ_FIT_POINTS, align_frames, align_frequency, average_frames, coherence,
    frame_frequencies)
from mrs_core.qc import WATER_BAND_PPM, lineshape_ratio, water_fwhm_ppm  # noqa: F401
from mrs_core.water import (  # noqa: F401
    DEFAULT_TARGET_RESIDUAL, WATER_LSQ_BAND_HZ, pure_water_subtraction,
    residual_fraction)
from .pfile import SVSLayout, read_coil_frames, read_svs_layout, split_frames

#: Above this, treat pure water subtraction as unreliable for the voxel.
#:
#: 🔑 **This asks whether the residual is a valid eddy-current proxy** — the role
#: RH identifies as the enduring one for residual water, PWS being artifact
#: suppression rather than perfect removal and needed less as gradients improve.
#: ECC assumes the residual shares the metabolites' field environment; a residual
#: whose linewidth differs from the bulk water is reporting a *different field*
#: and cannot describe their phase. It is also the assumption PWS rests on
#: (``pure = W - S`` scaled), but that is the secondary use.
#:
#: Measured on the example study: the clean voxel gives **1.00** (residual FWHM
#: 0.1528 ppm against reference 0.1528) and the caudate voxel **2.06** (0.3534
#: against 0.1719), corroborated in the time domain by a half-decay that falls
#: 39.4 -> 20.0 ms. The residual there is *broader*, i.e. suppression stripped
#: the narrow long-T2 component — CSF — while the reference kept it. ⚠️ CSF is
#: actively harmful here rather than merely diluting: different compartment,
#: different susceptibility, and long-T2 so *over*-weighted in a phase estimate.
#:
#: ⚠️ Prefer this to the CSF fraction in ``compose.py``. CSF fraction is a proxy
#: and a demonstrably poor one: the MRSI region over the same caudate is 36 % CSF
#: and fits all five metabolites. This measures the failure itself.
PWS_LINESHAPE_WARN = 1.25


@dataclass
class SVSResult:
    """The combined FID, plus what it took to get there."""

    fid: np.ndarray  # (points,) complex, ECC applied, water subtracted
    water: np.ndarray  # (points,) complex, combined unsuppressed reference
    n_coils: int
    n_water: int
    n_average: int
    spectral_width: float
    hzppm: float
    ecc_applied: bool
    #: Whether each channel's phase trajectory was removed before combining.
    #: Recorded because it changes every number here and nothing else in the
    #: output would reveal which setting produced a given file.
    ecc_per_coil: bool = False
    #: The corrected spectrum **before** PWS, i.e. still carrying its residual
    #: water. This is what the temperature (water-NAA shift) and deoxy-Hb
    #: (line shape) measurements need, and it is why the fit can have the water
    #: removed completely without losing anything.
    fid_before_pws: np.ndarray | None = None
    #: Residual water FWHM ÷ unsuppressed water FWHM, on the pre-PWS spectrum.
    #: 1.0 means PWS's assumption holds; see :data:`PWS_LINESHAPE_WARN`.
    lineshape_ratio: float = float("nan")
    #: Residual water before PWS, as a fraction of the unsuppressed reference.
    #: The protocol aims for 1-5 % by design; well outside that is worth knowing.
    residual_before: float = float("nan")
    #: And after. ``None`` when PWS was not applied.
    residual_after: float | None = None

    @property
    def points(self) -> int:
        return int(self.fid.shape[-1])


def combine_with_water(pairs: Iterable[tuple[np.ndarray, np.ndarray]],
                       *, ecc_per_coil: bool = False,
                       ) -> tuple[np.ndarray, np.ndarray, int]:
    """Combine channels using water for phase and weight, **keeping the frames**.

    ``pairs`` yields ``(water_frames, metabolite_frames)`` per coil, each
    ``(n_frames, points)``. Streaming, so a 32-channel file never has to be
    resident at once. Returns ``(metabolite_frames, water_frames, n_coils)``,
    both still per-frame.

    ⚠️ Frames are **not** averaged here. Per-frame ECC has to happen after the
    channels are combined (a single frame in one channel is too noisy to phase
    on) but before averaging (that is the drift it corrects), so this is the one
    point in the pipeline where both axes must still be open.

    ``ecc_per_coil`` removes each channel's whole phase TRAJECTORY before the
    sum, rather than only its value at t=0. 🔑 **The zeroth order is all this
    otherwise aligns**, so per-channel time-dependent phase survives into the
    sum and the channels interfere at later t -- the same fault the MRSI combine
    had, where correcting it narrows the summed NAA from 43.9 to 29.3 Hz with
    per-voxel linewidth unmoved, i.e. the channels are made to AGREE. SAGE
    applies ECC inside the combination for this reason.

    The phase comes from the channel's **acquired unsuppressed water**, which a
    single-voxel acquisition collects explicitly. That is a far better reference
    than the residual water the MRSI path must use: ~40x larger, and not
    contaminated by the metabolites it is correcting. ⚠️ Hence
    :func:`phase_from_water` and **not** :func:`ecc_phase` -- the latter
    low-passes to isolate residual water out of a suppressed FID, and an
    acquired reference must not be low-passed a second time.

    ⚠️ It **replaces** the t=0 alignment rather than composing with it. The
    trajectory contains ``phi(0)``, so rotating by ``angle(w[0])`` as well would
    correct the zeroth order twice. The weight is untouched either way.
    """
    total = water_total = None
    weight_sum = 0.0
    n_coils = 0

    for water_frames, metab_frames in pairs:
        water_frames = np.asarray(water_frames)
        metab_frames = np.asarray(metab_frames)
        if water_frames.shape[-1] != metab_frames.shape[-1]:
            raise ValueError(
                f"water {water_frames.shape} and metabolite {metab_frames.shape} "
                f"differ in length; they must come from the same acquisition"
            )
        # De-cycle the reference before using it: see align_frames.
        w = average_frames(water_frames)
        weight = float(np.abs(w[0])) ** 2
        if ecc_per_coil:
            # Phase-only, so every channel's magnitude is untouched.
            correction = np.exp(-1j * phase_from_water(w))
            metab_frames = metab_frames * correction
            water_frames = water_frames * correction
            # phi(0) is already gone with the rest of the trajectory; rotating
            # by angle(w[0]) here as well would remove it twice.
            rotation = weight
        else:
            rotation = np.exp(-1j * np.angle(w[0])) * weight

        if total is None:
            total = np.zeros_like(metab_frames, dtype=np.complex128)
            water_total = np.zeros_like(water_frames, dtype=np.complex128)
        total += metab_frames * rotation
        water_total += align_frames(water_frames) * rotation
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


def ecc_each_frame(frames: np.ndarray, sw: float, *,
                   extrapolation: Extrapolation = "linear",
                   lowpass_hz: float = DEFAULT_LOWPASS_HZ) -> np.ndarray:
    """Correct every frame from **its own** residual water.

    Klose internal referencing, applied per average rather than once to the
    mean. Two things fall out of doing it this way: the eddy-current phase is
    removed (the point), and the frame-to-frame phase drift is removed with it,
    because each frame ends up referenced to its own water. That makes the
    subsequent average coherent without a separate alignment step.

    This is only possible because the protocol leaves residual water **by
    design**. On a fully suppressed acquisition each frame's water is at the
    metabolite level and this would be fitting phase to noise.
    """
    frames = np.atleast_2d(np.asarray(frames))
    phase = ecc_phase(frames, sw, extrapolation=extrapolation, lowpass_hz=lowpass_hz)
    return frames * np.exp(-1j * phase)


def no_csde_water_frames(water_frames: np.ndarray, *, min_ratio: float = 1.04) -> np.ndarray:
    """Keep only the on-water (no chemical-shift-displacement) water frames.

    A single-voxel water reference is acquired with the transmit alternating
    between the water line (4.7 ppm) and the metabolite centre (~2.5 ppm). In the
    metabolite-centred frames the water is ~2 ppm off resonance, so chemical-shift
    displacement moves its excited volume partly out of the prescribed voxel and
    the water signal is smaller (measured ~7-16% on GE sLASER, an interleaved
    2-small-2-large pattern). Those frames under-measure the in-voxel water, so
    the on-resonance (larger-amplitude) frames are the accurate water reference
    for scaling.

    Frames split at the median t=0 amplitude; the larger half is returned, but
    only when the halves differ by more than ``min_ratio`` (a real CSDE split).
    Otherwise every frame is kept -- so the selection is inert on acquisitions
    without the alternating transmit (a uniform water reference, or too few
    frames), leaving those reconstructions byte-identical.
    """
    frames = np.asarray(water_frames)
    if frames.shape[0] < 4:
        return frames
    amp = np.abs(frames[:, 0])
    order = np.argsort(amp)
    half = frames.shape[0] // 2
    low, high = amp[order[:half]], amp[order[half:]]
    if high.mean() <= min_ratio * low.mean():
        return frames                       # no clear CSDE split -> keep all
    return frames[order[half:]]             # the on-water (larger) frames


def reconstruct(
    pairs: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    spectral_width: float,
    hzppm: float,
    n_water: int = 0,
    n_average: int = 0,
    ecc: bool = True,
    ecc_per_frame: bool = False,
    align_freq: bool = False,
    pws: bool = True,
    water_no_csde: bool = True,
    target_residual: float = DEFAULT_TARGET_RESIDUAL,
    extrapolation: Extrapolation = "linear",
    lowpass_hz: float = DEFAULT_LOWPASS_HZ,
) -> SVSResult:
    """Combine, ECC coherently against the acquired water, average, subtract water.

    🔑 **ECC is referenced to the acquired UNSUPPRESSED water, and the SAME phase
    is applied to both the metabolite and the water frames** (inside the combine).
    That coherence is what lets pure water subtraction cancel the mechanical
    gradient sidebands: those sidebands scale with water and sit in the reference
    too, so ``metab - beta*water`` removes them -- but only while the two are on a
    common phase. The legacy ``ecc_per_frame`` path phased each SUPPRESSED frame
    to *its own* residual water instead, a different correction per frame that
    de-cohered the sidebands (PWS then could not cancel them) and, on a strongly
    suppressed train, fit phase to noise and amplified them. Kept only to
    reproduce pre-fix numbers.

    Order is not interchangeable: ECC must precede both the average and the
    subtraction (it is what puts the two signals' water on a common phase,
    without which ``W - S`` does not cancel the metabolites).
    """
    # Reference-based coherent ECC happens in the combine (ecc_per_coil=True):
    # phase both signals by each channel's acquired unsuppressed water. The
    # legacy path leaves the combine at t=0 alignment and does per-frame ECC below.
    metab_frames, water_frames, n_coils = combine_with_water(
        pairs, ecc_per_coil=(ecc and not ecc_per_frame))

    # Frequency first, then phase: a per-frame phase estimate is made on the
    # water, so removing the frequency spread beforehand is what lets the two
    # corrections compose instead of fighting.
    if align_freq:
        metab_frames = align_frequency(metab_frames, spectral_width, lowpass_hz)
        water_frames = align_frequency(water_frames, spectral_width, lowpass_hz)

    ecc_applied = False
    if ecc:
        if ecc_per_frame:
            metab_frames = ecc_each_frame(metab_frames, spectral_width,
                                          extrapolation=extrapolation,
                                          lowpass_hz=lowpass_hz)
            water_frames = ecc_each_frame(water_frames, spectral_width,
                                          extrapolation=extrapolation,
                                          lowpass_hz=lowpass_hz)
        # else: the reference-based coherent ECC was applied in the combine.
        ecc_applied = True

    metab = metab_frames.mean(axis=0)
    # The water reference averages only the on-water frames when the transmit
    # alternated (CSDE-displaced frames under-measure the voxel water); inert
    # when there is no such split. The metabolite average keeps every frame.
    water = (no_csde_water_frames(water_frames) if water_no_csde else water_frames).mean(axis=0)

    shape = lineshape_ratio(metab, water, spectral_width, hzppm)
    before = residual_fraction(metab, water, spectral_width, lowpass_hz)
    before_pws = metab
    after = None
    if pws:
        if not ecc_applied:
            raise ValueError(
                "pure water subtraction requires ECC: without it the reference "
                "and the suppressed spectrum are on different water phases, so "
                "their difference does not cancel the metabolites"
            )
        metab, before, after = pure_water_subtraction(
            metab, water, spectral_width,
            target_residual=target_residual, lowpass_hz=lowpass_hz,
        )

    return SVSResult(
        fid=metab, water=water, fid_before_pws=before_pws,
        lineshape_ratio=shape, n_coils=n_coils,
        n_water=n_water, n_average=n_average,
        spectral_width=spectral_width, hzppm=hzppm, ecc_applied=ecc_applied,
        ecc_per_coil=(ecc and not ecc_per_frame),
        residual_before=before, residual_after=after,
    )


def iter_coil_pairs(path: str | Path, layout: SVSLayout, exclude_coils=()
                    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(water, metabolite)`` frames per coil, one coil resident at a time."""
    drop = {int(c) for c in exclude_coils}
    for coil in range(layout.n_coils):
        if coil in drop:
            continue
        yield split_frames(read_coil_frames(path, coil, layout), layout)


def reconstruct_spf(path: str | Path, *, ecc: bool = True) -> SVSResult:
    """Reconstruct a SIAM / SPF acquisition: ECC per encode, then average.

    The PRESS box is smaller than one acquired voxel (see
    :func:`~mrsi_pipeline.svs.pfile.is_spf`), so there is nothing to resolve
    spatially and **no spatial FFT is taken**. Each encode is a repeat of the
    same small volume; averaging them is the whole reconstruction.

    ⚠️⚠️ **THE ORDER IS NOT INTERCHANGEABLE, and the obvious argument for it is
    wrong.** A sub-voxel source ought to give flat k-space, which would make a
    plain average coherent. Measured on ``P81408.7`` it does not: magnitude
    varies **0.41 to 1.00** across the 64 encodes and the phase spreads
    **247 degrees**. Averaging first and correcting after gives NAA S/N **3** --
    the encodes cancel. Correcting each encode FIRST rotates its own residual
    water to zero phase, which incidentally aligns them, and gives S/N **76**.

    🔑 **No Fermi and no zerofill.** Apodisation weights the encodes unevenly,
    which for a source this small is discarding signal rather than shaping a
    point-spread function. Measured against the MRSI path at the isocenter
    voxel: this route gives S/N 76, the same path with Fermi off gives 77 -- the
    same answer by a simpler road -- and with Fermi on, 72.

    There is **no unsuppressed water reference** in these files: the 64 frames
    are all encodes. So ECC comes from residual water, exactly as MRSI does, and
    PWS cannot be applied. ``water`` is empty and the PWS-derived diagnostics
    (``lineshape_ratio``, ``residual_after``) stay NaN/None -- absent, not zero.
    """
    from ..recon.ecc import ecc_phase
    from ..recon.pfile_data import iter_coil_kspace, read_layout

    path = Path(path)
    layout = read_layout(path)
    total = None
    weight_sum = 0.0
    n_coils = 0
    n_encodes = 0
    for _, kspace in iter_coil_kspace(path, layout):
        if ecc:
            kspace = kspace * np.exp(-1j * ecc_phase(kspace, layout.spectral_width))
        fid = kspace.mean(axis=(0, 1))
        n_encodes = kspace.shape[0] * kspace.shape[1]
        # Same combination as the single-voxel path: align each channel's t=0
        # and weight by its own |s|^2.
        w = float(np.abs(fid[0]))
        contribution = fid * np.exp(-1j * np.angle(fid[0])) * w ** 2
        total = contribution if total is None else total + contribution
        weight_sum += w ** 2
        n_coils += 1
    if total is None or weight_sum == 0:
        raise ValueError(f"{path.name}: no usable coil data")
    return SVSResult(
        fid=(total / weight_sum).astype(np.complex128),
        water=np.zeros(0, dtype=np.complex128),
        n_coils=n_coils,
        n_water=0,
        n_average=n_encodes,
        spectral_width=layout.spectral_width,
        hzppm=SVSLayout.hzppm,
        ecc_applied=ecc,
        ecc_per_coil=ecc,
    )


def reconstruct_preaveraged(path: str | Path, *, ecc: bool = True,
                            layout: SVSLayout | None = None,
                            exclude_coils=()) -> SVSResult:
    """Reconstruct a single voxel the scanner has already averaged (``slaser_cni``).

    The file holds ``rh_nframes`` frames per coil, each the on-scanner sum of
    ``rhi_nex`` suppressed averages, and **no unsuppressed water reference** (see
    :func:`~mrsi_pipeline.svs.pfile.read_svs_layout`). So it is reconstructed like
    SPF: ECC per frame from its own residual water -- as MRSI does -- then the
    frames averaged and the coils combined by t=0 alignment and |s|^2 weights.
    Without a reference there is no PWS, no lineshape ratio and no water scaling:
    ``water`` is empty and those diagnostics stay NaN/None, and the voxel reports
    ratios to tCr only (as a Siemens voxel without an exported reference does).
    """
    path = Path(path)
    layout = layout or read_svs_layout(path)
    if not layout.pre_averaged:
        raise ValueError(f"{path.name}: not an on-scanner averaged single voxel")
    drop = {int(c) for c in exclude_coils}
    coils = (read_coil_frames(path, c, layout) for c in range(layout.n_coils) if c not in drop)
    try:
        fid, n_coils = combine_without_reference(coils, layout.spectral_width, ecc=ecc)
    except ValueError as e:
        raise ValueError(f"{path.name}: {e}") from None
    return SVSResult(
        fid=fid, water=np.zeros(0, dtype=np.complex128),
        n_coils=n_coils, n_water=0, n_average=layout.n_average,
        spectral_width=layout.spectral_width, hzppm=layout.hzppm,
        ecc_applied=ecc, ecc_per_coil=ecc,
    )


def combine_without_reference(coil_frames: Iterable[np.ndarray], spectral_width: float, *,
                              ecc: bool = True) -> tuple[np.ndarray, int]:
    """Combine channels that have no unsuppressed water reference.

    Per channel: ECC each frame from its own residual water (as MRSI does), average
    the frames, then align at t=0 and weight by ``|s(0)|^2``. ``coil_frames`` yields
    ``(n_frames, points)`` per channel (one frame is fine). Returns ``(fid, n_used)``;
    channels with zero signal at t=0 are skipped. Shared by on-scanner averaged GE
    voxels and NIfTI-MRS imports without a reference (svs/nifti.py).
    """
    total, weight_sum, n = None, 0.0, 0
    for frames in coil_frames:
        frames = np.atleast_2d(np.asarray(frames))
        if ecc:
            frames = frames * np.exp(-1j * ecc_phase(frames, spectral_width))
        fid = frames.mean(axis=0)
        w = float(np.abs(fid[0]))
        if w == 0:
            continue
        contribution = fid * np.exp(-1j * np.angle(fid[0])) * w ** 2
        total = contribution if total is None else total + contribution
        weight_sum += w ** 2
        n += 1
    if total is None or weight_sum == 0:
        raise ValueError("no usable coil data")
    return (total / weight_sum).astype(np.complex128), n


def reconstruct_pfile(path: str | Path, *, exclude_coils=(), **kwargs) -> SVSResult:
    """Reconstruct a single-voxel P-file straight from disk.

    ``exclude_coils`` (0-based) leaves those receive channels out of the combination,
    as ``recon.recon.reconstruct`` does for MRSI (RH, 2026-10-24)."""
    path = Path(path)
    layout = read_svs_layout(path)
    drop = sorted({int(c) for c in exclude_coils})
    bad = [c for c in drop if not 0 <= c < layout.n_coils]
    if bad:
        raise ValueError(f"exclude_coils {bad} outside 0..{layout.n_coils - 1}")
    if len(drop) >= layout.n_coils:
        raise ValueError("exclude_coils leaves no channel to combine")
    if layout.pre_averaged:
        return reconstruct_preaveraged(path, ecc=kwargs.get("ecc", True), layout=layout,
                                       exclude_coils=drop)
    return reconstruct(
        iter_coil_pairs(path, layout, drop),
        spectral_width=layout.spectral_width, hzppm=layout.hzppm,
        n_water=layout.n_water, n_average=layout.n_average, **kwargs,
    )
