"""Noise prewhitening for coil combination.

The existing combination weights each channel by ``|s|²`` with its zero-order
phase removed — the right *form* for a matched filter, but it assumes the
channels have equal and uncorrelated noise. On a dense array neither holds:
neighbouring elements couple, so their noise is correlated, and combining as
though it were not leaves SNR on the table.

The optimal (Roemer) weights are ``Ψ⁻¹ s``, where ``Ψ`` is the inter-channel
noise covariance and ``s`` the per-voxel sensitivity::

    combined = (sᴴ Ψ⁻¹ x) / (sᴴ Ψ⁻¹ s)

This is lossless in principle, unlike randomisation or apodisation — a change of
basis, not a discarding of information.

**The sensitivity estimate is what makes or breaks this.** Taking ``s`` from the
first FID point — as the existing combination does — is catastrophic here
(16.9 -> 4.6 on `testcsi53`). Estimating ``s`` from the **NAA peak** instead
recovers it and then some:

===========================  =======  ============
sensitivity from             Ψ = I    measured Ψ
===========================  =======  ============
first FID point (t=0)            3.8           4.6
NAA band sum (1.8-2.2 ppm)       7.0           8.9
**NAA peak**                    13.8          18.5
metabolite band sum              6.0           7.6
===========================  =======  ============

✅ **Explained 2026-10-09: the sensitivity was never normalised.** ``s`` taken
from the data is coil x OBJECT, and the unit-gain form above divides by
``sᴴΨ⁻¹s``, so each voxel came out divided by its own reference amplitude --
NAA peak exactly 1 in every in-box voxel of testcsi53 with the NAA-peak ``s``,
and divided by the residual water with the t=0 ``s``. Per-voxel S/N is
scale-free, so it survived; anything summed across voxels was re-weighted by
1/reference, which is what the table above measures (its SNRs are regional).
``recon._combine_prewhitened`` now scales ``s`` to unit root-sum-of-squares per
voxel, and the output is object x RSS(coil). **Every prewhitened number in this
docstring, and the 2026-10-09 coil grid's prewhitening cells, predate the fix.**
After it, per-voxel NAA S/N on testcsi53 (no Fermi) is +12 % over the
unwhitened combination. The section below is kept as the record of the search.

⚠️ **WHY t=0 fails is NOT known, and an earlier version of this docstring gave a
reason that cannot be right.** It said the t=0 point is dominated by residual
water, "whose phase tracks B0 per voxel and does not match the metabolites'".
Two things rule that out:

* **Roemer is invariant to a per-voxel phase.** Such a phase is common to every
  channel at that voxel, so ``s -> s·e^{iφ}`` leaves ``sᴴ Ψ⁻¹ s`` unchanged and
  merely rotates the output. It cannot cost magnitude SNR.
* **The existing combination uses the same point for both phase and magnitude**
  (``combine.phase_align`` and ``combine.coil_weight``, both off ``fid[..., 0]``)
  and is the 16.9 baseline it is being compared against.

So a water-derived reference is not what failed; whatever went wrong is in the
**relative inter-channel** estimate under ``Ψ⁻¹``, and it is unmeasured. ⚠️ This
correction is an argument from the code and the algebra, **not a measurement** —
the 4.6 itself is real and reproducible.

⚠️ **Isolated residual water has never been tried as ``s``.** The t=0 point is a
time-domain proxy carrying the whole spectrum, not the water resonance.
:func:`~mrsi_pipeline.recon.ecc.water_reference` already produces the isolated
resonance (40 Hz low-pass about water) and has never been passed to
:func:`sensitivity_map`. ⟹ **Do not cite the 4.6 as evidence that a water
reference fails** — it does not test one. RH closed the prewhitening question on
2026-08-09 (legacy stays), so this is recorded as a limit of the negative result,
not as work outstanding. The settling run, if it ever reopens, needs no LCModel:
pass ``water_reference``'s complex output as ``s`` and compare NAA SNR on the
centre 5x5 against the NAA-peak estimate.

Against the existing combination's 16.9, the NAA-peak Roemer estimate gives
**+9.3 % on NAA**, and the gain is not an artefact of tuning on the band being
measured — Cho +8.2 %, mI +21.7 %, Cr +3.3 %. Prewhitening itself contributes
about 30 % of that: at every sensitivity estimate, the measured ``Ψ`` beats
``Ψ = I``.

Why the peak and not a band sum: metabolites within a band carry different
phases, so summing partially cancels them and dilutes the sensitivity estimate
with off-peak noise.

**Only enable this on an unapodised path.** Measured NAA SNR on `testcsi53`:

=================  ==========  ============  ==================
filter             existing    Roemer Ψ=I    Roemer measured Ψ
=================  ==========  ============  ==================
Fermi off                16.9          13.8            **18.5**
Fermi legacy             28.8            --                22.7
Fermi corrected      **31.3**          19.4                23.5
=================  ==========  ============  ==================

Prewhitening itself always helps — measured ``Ψ`` beats ``Ψ = I`` by 34 % with
the filter off and 21 % with it on, and the channel coupling barely moves
(0.173 vs 0.179), so Fermi does not disturb the covariance. What loses is the
*Roemer estimator* against the existing ``|s|²`` weighting once the filter is on:
23.5 against 31.3. Why an apodised k-space should favour ``|s|²`` over the
theoretically optimal form is **not understood**, and it is the open question
here.

❌ **ELIMINATED: a single badly-placed coil.** RH asked whether coil 8 — which
the recon's water QC flags on every simulated study, and which has the array's
highest peripheral sensitivity (|s| outside PRESS over inside 0.931 against a
0.328 median, rank 1 of 32) — was starving the covariance and so the weights.
It is not, on three counts:

* **Its noise band is clean.** Coil 8 ranks **29th of 32** for out-of-PRESS
  power in the 10-24 ppm band Ψ is estimated from. The water artefact lives at
  4-5.4 ppm and never reaches it. (The noisiest there are 27, 21, 20, 17.)
* **Excluding it changes nothing** — legacy 43.73 -> 43.70, prewhitened
  35.88 -> 35.63. Both slightly *worse*: a little real signal lost, nothing
  gained.
* **It does not discriminate.** Dropping it moves both combinations by the same
  negligible amount, so it cannot explain a deficit that only prewhitening has.

⚠️ And the fix that mechanism implied is worse than the disease: estimating Ψ
from **in-PRESS voxels only** gives 22.23 against 35.88. The PRESS mask is 16 of
256 acquired voxels, so a 32x32 covariance from it is badly under-determined —
**starving the estimator costs far more than any contamination it removes.**
Do not narrow the noise region to chase artefacts.

A hybrid — water magnitude with the NAA phase — is far worse than either (5.7 /
7.8), so residual water amplitude is not a usable sensitivity proxy on its own.
It plausibly tracks water-suppression efficiency per voxel rather than coil
sensitivity; that cancels in a relative across-channel weighting but not when
used directly.

**Best measured configuration overall remains Fermi corrected with the existing
combination (31.3).** Prewhitening's +9 % applies only to the unapodised path,
which starts from a much lower base.

**Where Ψ comes from.** Not the extra frame: that is all zeros in these P-files
(verified), so it is padding rather than a noise reference. Instead the far
off-resonance spectral region, which carries no metabolite signal and — because
noise is white in *t* — has the same covariance as the FID would.

**Why two passes.** Whitening mixes channels, so it cannot be folded into a
single streaming accumulation. But the work factorises: ``Ψ`` and ``s`` are both
small, so pass one collects them, and pass two streams the channels again
applying a per-voxel scalar weight. Peak memory stays at one channel either way
(``docs/recon-plan.md`` §3.10).
"""

#: 🔑 **WHY PREWHITENING GAINS LESS FROM POST-ZF ECC — measured 2026-08-09 on
#: testcsi53, centre 5x5, noise band -10 to -14.5 ppm.**
#:
#: ==============  =====  ==========  ============  ===========
#: combination     ECC    sd spread   N_eff plain   N_eff norm
#: ==============  =====  ==========  ============  ===========
#: legacy          no        10.4 %        4.1          3.4
#: legacy          yes       10.2 %      **10.2**     **8.6**
#: prewhitened     no        26.9 %        6.3          5.1
#: prewhitened     yes       26.9 %        8.3          6.6
#: ==============  =====  ==========  ============  ===========
#:
#: ECC gain: legacy **x2.48** (x2.51 normalised), prewhitened **x1.32** (x1.28).
#: The gains survive per-voxel normalisation, so this is **real, not the
#: pooled-variance estimator artefact** that produced a spurious phantom N_eff
#: gap elsewhere.
#:
#: 🔑 **Prewhitening does not fail to gain from ECC — it PRE-EMPTS it.** It
#: starts at N_eff 6.3 where legacy starts at 4.1, having already removed part
#: of the inter-voxel correlation (adjacent corr 0.812 -> 0.552 before ECC ever
#: runs). But it stops short and leaves less headroom: ECC then reaches only
#: 0.503 where from the legacy start it reaches 0.430. **The two are not
#: additive** — prewhitening substitutes for ECC, less effectively.
#:
#: ⟹ **legacy + post-ZF ECC reaches N_eff 10.2; prewhitened + ECC only 8.3.**
#: With the documented S/N cost on top, the shipped choice (prewhitening OFF,
#: post-ZF ECC ON) is right for a reason that had never been measured.
#:
#: ⚠️ **Sensitivity weighting alone does NOT explain the heterogeneity.**
#: Per-coil noise is homogeneous (0.7-4.3 % across the 5x5) though sensitivity
#: varies 26-32 %, and weighting predicts only **2.2 %** spread after legacy
#: combination against **14.3 %** measured. The gap is **inter-channel noise
#: CORRELATION** — what this module exists to remove. Consistently, prewhitening
#: then yields the MOST heterogeneous noise (26.9 %), because Roemer weights
#: amplify low-sensitivity voxels to equalise SNR: it trades noise uniformity
#: for SNR uniformity.
#:
#: 📄 **LCModel fits of all four, 9x9 sum n=81 ungated** (PDFs in
#: `GUI_out/testcsi53_regions/prewhiten/`):
#:
#: ==============  =====  =====  ======  ======  ======  ======  ======
#: combination     ECC    S/N    FWHM    NAA     Glu     MYO     GPC
#: ==============  =====  =====  ======  ======  ======  ======  ======
#: legacy          no       23   0.048   1.138   0.703   0.689   0.189
#: legacy          yes      33   0.048   1.108   0.763   0.696   0.193
#: prewhitened     no       24   0.057   1.151   0.762   0.672   0.195
#: prewhitened     yes      25   0.048   1.117   0.785   0.642   0.184
#: ==============  =====  =====  ======  ======  ======  ======  ======
#:
#: 🔑 **The S/N story survives into the actual fits: legacy+ECC reaches 33,
#: prewhitened+ECC only 25** — and prewhitened WITHOUT ECC (24) is no better
#: than legacy without (23), so prewhitening buys nothing here that ECC does not
#: buy more of. ⚠️ Prewhitened no-ECC also fits BROADER (0.057 vs 0.048).
#: ⚠️ Glu moves 0.703 -> 0.785 across the four (12 %), so the choice is not
#: metabolite-neutral; MYO moves the other way (0.689 -> 0.642).
#:
#: 🐛 **THE PREWHITENED no-ECC FIT HAS A RISING BASELINE AT 4.2-4.3 ppm** (RH
#: spotted it in the panel). Real, and NOT what it looks like.
#:
#: ❌ **Not the water tail.** The obvious story — prewhitening aligns on NAA
#: (``DEFAULT_SENSITIVITY_BAND`` 1.8-2.2) while the legacy ``phase_align`` aligns
#: on the FIRST FID POINT, which is water-dominated, so water should add
#: incoherently and bleed in — **is refuted by measurement**. On the 9x9 sum,
#: relative to the NAA peak: water/NAA **16.59 legacy vs 15.84 prewhitened**, and
#: edge 4.15-4.3/NAA **1.167 vs 1.137**. Prewhitened has LESS water and LESS
#: edge signal.
#:
#: ✅ **It is the LINEWIDTH.** Prewhitened no-ECC fits at **FWHM 0.057** against
#: legacy's 0.048, and ECC restores it to 0.048. The rising baseline is the
#: spline following a broader, less coherent summed line. Corroborated by the
#: Cre/PCr split swinging to **PCr 0.227 / Cre 0.773** (legacy 0.553 / 0.447) —
#: the known signature of a poorly conditioned fit, not of a baseline contaminant.
#:
#: ⟹ **Likely per-voxel coherence in the SUM**: the legacy first-point alignment
#: is water-dominated and so tracks each voxel's B0 offset, where NAA-based
#: alignment is weaker and noisier, so 81 voxels add less coherently. Consistent
#: with a water-derived correction (post-ZF ECC) fixing precisely this.
#: ⚠️ **UNTESTED, AND NOT BEING TESTED.** The measurement that would settle it —
#: per-voxel frequency and phase spread after each alignment — was specified and
#: then DROPPED when RH closed the prewhitening question on 2026-08-09 ("stay
#: with legacy"). It is a plausible story with nothing behind it; treat it as a
#: loose end in the record, not as a finding.
#:
#: ⚠️ Scope: one P-file, one implementation. And N_eff is a VARIANCE ratio, so
#: x2.48 here is not comparable to the x1.4 amplitude S/N figures elsewhere.


from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Signal-free band used to estimate the covariance (ppm).
DEFAULT_NOISE_BAND = (10.0, 24.0)

#: Water reference (ppm) — the carrier.
WATER_PPM = 4.7

#: Loading added to the covariance diagonal before inversion, as a fraction of
#: its mean. Ψ is well conditioned here (32x32 from ~10^5 samples), but a
#: near-singular estimate would otherwise amplify one channel without limit.
DEFAULT_REGULARISATION = 1e-3


def ppm_axis(n: int, sw: float, hzppm: float) -> np.ndarray:
    freqs = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / sw))
    return WATER_PPM - freqs / hzppm


def noise_samples(
    image: np.ndarray,
    sw: float,
    hzppm: float,
    band: tuple[float, float] = DEFAULT_NOISE_BAND,
) -> np.ndarray:
    """Signal-free spectral samples from one channel's ``(nx, ny, t)`` volume.

    Returned flat: every voxel contributes the whole off-resonance band.
    """
    spectrum = np.fft.fftshift(np.fft.fft(image, axis=-1), axes=-1)
    ppm = ppm_axis(spectrum.shape[-1], sw, hzppm)
    lo, hi = min(band), max(band)
    mask = (ppm >= lo) & (ppm <= hi)
    if not mask.any():
        raise ValueError(f"noise band {band} ppm is outside the sampled range")
    return spectrum[..., mask].reshape(-1)


@dataclass
class NoiseStats:
    """Inter-channel noise covariance and what it implies for combination."""

    covariance: np.ndarray  # (n_coils, n_coils), Hermitian
    n_samples: int

    @property
    def n_coils(self) -> int:
        return self.covariance.shape[0]

    @property
    def correlation(self) -> np.ndarray:
        """Covariance normalised to unit diagonal — the couplings themselves."""
        d = np.sqrt(np.abs(np.diag(self.covariance)))
        d = np.where(d > 0, d, 1.0)
        return self.covariance / np.outer(d, d)

    @property
    def mean_off_diagonal(self) -> float:
        """Mean |correlation| between distinct channels; 0 means nothing to gain."""
        c = np.abs(self.correlation)
        off = ~np.eye(self.n_coils, dtype=bool)
        return float(c[off].mean())

    @property
    def condition_number(self) -> float:
        return float(np.linalg.cond(self.covariance))

    def inverse(self, regularisation: float = DEFAULT_REGULARISATION) -> np.ndarray:
        """``Ψ⁻¹``, with a small diagonal loading for numerical safety."""
        psi = self.covariance
        loaded = psi + np.eye(self.n_coils) * regularisation * np.trace(psi).real / self.n_coils
        return np.linalg.inv(loaded)


def covariance_from_samples(samples: np.ndarray) -> NoiseStats:
    """``Ψ`` from a ``(n_coils, n_samples)`` matrix of noise samples."""
    if samples.ndim != 2:
        raise ValueError(f"expected (n_coils, n_samples); got {samples.shape}")
    n_coils, n_samples = samples.shape
    if n_samples < n_coils:
        raise ValueError(
            f"{n_samples} samples cannot determine a {n_coils}x{n_coils} covariance"
        )
    centred = samples - samples.mean(axis=1, keepdims=True)
    psi = (centred @ centred.conj().T) / n_samples
    return NoiseStats(covariance=psi, n_samples=n_samples)


def roemer_weights(
    sensitivity: np.ndarray,
    stats: NoiseStats,
    regularisation: float = DEFAULT_REGULARISATION,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-voxel combination weights and their normaliser.

    ``sensitivity`` is ``(n_coils, nx, ny)`` complex. Returns ``(weights, norm)``
    where ``weights = Ψ⁻¹ s`` and ``norm = sᴴ Ψ⁻¹ s``, so the combined signal is
    ``Σ conj(weights) · x / norm``.
    """
    n_coils = sensitivity.shape[0]
    if n_coils != stats.n_coils:
        raise ValueError(
            f"{n_coils} sensitivity maps but Ψ is {stats.n_coils}x{stats.n_coils}"
        )
    inverse = stats.inverse(regularisation)
    flat = sensitivity.reshape(n_coils, -1)
    weights = inverse @ flat  # Ψ⁻¹ s, per voxel
    norm = np.einsum("cv,cv->v", flat.conj(), weights).real
    norm = np.where(norm > 0, norm, 1.0)
    return weights.reshape(sensitivity.shape), norm.reshape(sensitivity.shape[1:])


#: Band the sensitivity is estimated from (ppm). NAA is the strongest, most
#: reliably present resonance, so it gives the cleanest per-voxel estimate.
DEFAULT_SENSITIVITY_BAND = (1.8, 2.2)


def sensitivity_map(
    images: np.ndarray,
    sw: float,
    hzppm: float,
    band: tuple[float, float] = DEFAULT_SENSITIVITY_BAND,
) -> np.ndarray:
    """Per-channel, per-voxel complex sensitivity from a metabolite peak.

    ``images`` is ``(n_coils, nx, ny, t)``. Returns ``(n_coils, nx, ny)``.

    The peak position is chosen per voxel from the **channel-averaged**
    magnitude, so every channel is sampled at the same frequency and their
    relative phases stay meaningful. Picking a peak per channel would let each
    one land on its own noise maximum in a weak voxel.
    """
    spectra = np.fft.fftshift(np.fft.fft(images, axis=-1), axes=-1)
    ppm = ppm_axis(spectra.shape[-1], sw, hzppm)
    lo, hi = min(band), max(band)
    mask = (ppm > lo) & (ppm < hi)
    if not mask.any():
        raise ValueError(f"sensitivity band {band} ppm is outside the spectrum")

    within = spectra[..., mask]
    peak = np.abs(within).mean(axis=0).argmax(axis=-1)
    return np.take_along_axis(within, peak[None, :, :, None], axis=-1)[..., 0]
