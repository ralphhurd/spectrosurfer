"""Build synthetic k-space from a ground truth and push it through the recon.

The chain, matching what the scanner and the pipeline actually do:

1. a **spectrum per metabolite** from the truth, at the requested linewidth;
2. each one placed in space by **its own selected volume**, so chemical shift
   displacement is present rather than assumed away (:mod:`.selection`);
3. the non-metabolite composite added, plus residual water if ECC is under test;
4. forward-transformed to **k-space on the acquired matrix**;
5. **noise per phase encode, each with its own seed** — where noise physically
   enters, so the recon's spatial correlation emerges instead of being imposed;
6. through :func:`~mrsi_pipeline.recon.recon.combine_coils` and
   :func:`~mrsi_pipeline.recon.recon.apply_spatial_path` — the **real** recon,
   not a copy of it.

Step 6 is the point of the whole module. A simulation that reimplemented Fermi,
the FFT conventions, ECC and the zero-fill would be measuring the
reimplementation; the bias study needs the code that processes real studies.
Feeding a single synthetic channel through ``combine_coils`` also runs
``phase_align`` exactly as on real data.

**Noise level is set once and held.** Every recon condition sees identical
k-space, so a difference between conditions is the processing and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..recon.ecc import ECCSettings
from ..recon.fermi import apply_fermi
from ..recon.recon import apply_spatial_path, combine_coils
from ..recon.spatial import image_to_acquired_kspace, kspace_to_image
from .lineshape import (METABOLITE_T2_HZ, gaussian_weights,
                        incremental_gaussian)
from .selection import metabolite_profiles
from .truth import GroundTruth

if TYPE_CHECKING:  # pragma: no cover
    from .basis import BasisSet

#: The resonance each metabolite is **localised** by — its dominant peak, since
#: that is what the selection pulse sees. Only used for chemical shift
#: displacement; a metabolite absent from this table simply does not move.
LOCALISATION_PPM = {
    "Ala": 1.47, "ASC": 3.73, "ASP": 2.65, "Cre": 3.03, "Crn": 3.04,
    "GABA": 3.01, "Glc": 3.43, "Gln": 2.44, "Glu": 2.35, "Gly": 3.55,
    "GPC": 3.21, "GSH": 2.93, "GSSG": 3.00, "Lac": 1.31, "MYO": 3.56,
    "NAA": 2.01, "NAAG": 2.04, "Pch": 3.21, "PCr": 3.03, "PE": 3.98,
    "SCY": 3.34, "Suc": 2.39, "Tau": 3.42,
    # 2-hydroxyglutarate (slaser_30ms_37c_2HG.basis): H4 multiplet, its largest line
    "2HG": 2.25,
}

#: Where residual water sits. The ``.COORD`` stops at 0.1 ppm so it carries
#: none, and without water the eddy-current correction has nothing to act on — a
#: phantom missing it would show ECC as inert by construction.
WATER_PPM = 4.7

#: Water's own Lorentzian FWHM (Hz), from its T2. RH: water is *slightly*
#: broader than the metabolites because its T2 is shorter -- "little more T2
#: exponential". Slightly is the operative word: **1.6x**, not the 3.2x a
#: textbook 80 ms T2 would give.
#:
#: Measured on testcsi53 rather than assumed. For each sub-voxel the metabolite
#: FWHM gives the shared T2\* Gaussian; the water envelope's 1/e time gives
#: water's total width; solving the Voigt for the remainder leaves water's own
#: Lorentzian at a median **2.0 Hz (T2 = 159 ms, IQR 1.4-2.7)** against the
#: metabolites' 1.25 Hz (255 ms).
#:
#: This matters because it sets how much of the FID ECC actually *measures*
#: rather than extrapolates. On the real data the water is usable to 2% of peak
#: for a median of 139 ms -- **17% of the 819 ms readout** -- and that fraction
#: tracks linewidth strongly, rho(FWHM, water 1/e) = **-0.91**:
#:
#: ==================  =============  ============
#: metabolite FWHM     water 1/e      usable to 2%
#: ==================  =============  ============
#: < 0.030 ppm (n=7)          86 ms        390 ms
#: 0.030-0.045 (n=28)         64 ms        182 ms
#: 0.045-0.060 (n=23)         44 ms        133 ms
#: > 0.060 (n=23)             40 ms         92 ms
#: ==================  =============  ============
#:
#: So **ECC should work markedly better on AC/DC-quality data**: at 0.03 ppm and
#: below the water constrains ~390 ms of the readout instead of ~92 ms, a 4x
#: increase in the fraction that is measured rather than extrapolated.
WATER_T2_HZ = 2.0

#: Least residual water that ECC can be trusted on — the lower edge of the
#: measured acceptable window.
#:
#: ⚠️ **13.6, not 8, and it is the SAME PHYSICAL WATER.** Until 2026-08-08 the
#: denominator included the composite, which contributed ~41 % of it; excluding
#: it (RH's call, so that backgrounds are comparable) divides every ratio by
#: 0.590, so the old 8-60x window is the new **13.6-102x** window. The measured
#: levels behind it are unchanged — only the label is. Same for testcsi53's
#: "11-26x, median 16x", which becomes 19-44x, median 27x.
#:
#: 🔑 **This is what the change fixed.** With the composite in the denominator a
#: smaller background bought less actual water at the same nominal ratio — and
#: water is ECC's only input. Measured at a fixed nominal 16, BEFORE the change:
#:
#: ================  ==============  ==============
#: background        absolute water  ECC S/N gain
#: ================  ==============  ==============
#: measured                   1.000  x1.41
#: analytic                   1.001  x1.41
#: 25 Hz Gauss, peak-matched  0.725  x1.09
#: 25 Hz Gauss @ MM09 height  0.593  x1.00
#: ================  ==============  ==============
#:
#: Forcing the Gaussian phantom to the measured one's *absolute* water restored
#: the gain in full (x1.00 -> x1.43), proving it a calibration artefact rather
#: than a property of the background. ✅ **Fixed at source**: the denominator is
#: metabolites alone, so all four backgrounds now sit at identical absolute
#: water and are directly comparable.
#:
#: 🔑 **WHAT POST-ZF ECC ACTUALLY DOES — it is a NOISE effect, not a signal one.**
#: RH: *"we never suggested a signal gain for post ecc. we suggested that
#: altering noise between adjacent voxels drew averaging of noise closer to
#: root 2, leaving signal to average the same with or without ecc. the ecc
#: before has no effect, only after zf which preserves correlated noise."*
#: Measured directly, 12 realisations, noise field isolated as
#: ``noisy recon - noiseless recon`` over the 9x9 block:
#:
#: ==============  ===========  =========  ==========  =======
#: condition       voxel sigma  adj corr   sum/sqrt(N)  N_eff
#: ==============  ===========  =========  ==========  =======
#: no ECC             9.216e5      0.576       1.827      24.3
#: ECC BEFORE ZF      9.183e5      0.642       2.067      19.0
#: **post-ZF ECC**    9.185e5    **0.239**   **1.651**  **29.7**
#: ==============  ===========  =========  ==========  =======
#:
#: * **Per-voxel noise is unchanged** — phase-only, as designed.
#: * **Adjacent-voxel correlation more than halves** (0.576 -> 0.239; diagonal
#:   0.367 -> 0.106), because the zero-fill interpolates and a per-voxel phase
#:   breaks the correlation it creates.
#: * **N_eff rises 24.3 -> 29.7**, i.e. the sum averages closer to sqrt(N).
#: * **ECC before the zero-fill buys nothing** — correlation rises and N_eff
#:   falls. Confirms it is the zero-fill that makes the noise correlated.
#:
#: ⟹ The reported LCModel "S/N gain" decomposes as ~x1.11 from decorrelation
#: times ~x1.06 residual peak coherence = **~x1.17**, against a reported x1.33;
#: the rest is LCModel's own residual window. **Do not quote it as a signal
#: gain, and do not attribute it to fit quality** — RH: "we really dont see a
#: lot of fit quality difference, but do see a reduced variation of the
#: residual even outside of the spectral region of interest".
#:
#: ✅ **Both halves of that reproduce, and the second needs the right statistic.**
#: LCModel residual on the 9x9 sum above 0.9 ppm, 8 realisations:
#:
#: ==============================  ========  ============
#: measure                         no ECC    post-ZF ECC
#: ==============================  ========  ============
#: overall sd                       4.261e4  4.118e4 (-3.4 %)
#: **spread of local sd, 12 bins**  **0.161**  **0.125 (-22 %)**
#: worst bin (local sd / mean)        1.51     1.25
#: realisation-to-realisation CV      3.2 %    3.4 %
#: ==============================  ========  ============
#:
#: 🔑 **The residual's LEVEL barely moves; its VARIATION along the band drops
#: 22 %**, and the excess is concentrated at the low end (~0.9-1.2 ppm), 1.51x
#: the mean without ECC against 1.25x with. An sd or a CV cannot see this —
#: measure the local sd in windows and look at its spread. The 3.4 % drop in
#: overall residual matches the 2.7 % drop in *injected noise* over the same
#: band, so there is no separate fit-quality term, exactly as RH said.
#:
#: ECC estimates its phase from a low-pass window at the carrier. If the water
#: there does not dominate, the estimate comes from the composite's 4.3 ppm edge
#: instead and a spurious phase goes onto the whole FID. It is phase-only
#: (``fid * exp(-1j*phi)``, unit modulus to 3.6e-7 against SAGE) so it cannot
#: amplify noise; what collapses is the *peak*, smeared by a time-varying phase
#: error. Measured at 0.03 ppm, worst metabolite error over NAA/Glu/MYO/GPC:
#:
#: (x below is the OLD convention, i.e. divide by 0.590 for the new one)
#:
#: === ========== ============= =========
#: x   worst      worst + ECC   S/N + ECC
#: === ========== ============= =========
#: 0.3       1.2%        100.0%        36
#: 1         1.2%         23.8%       107
#: 3         1.2%          6.8%       388
#: 8         1.2%          1.2%       826
#: 16        1.2%          1.2%      1249
#: 30        1.2%          1.2%      1550
#: 60        1.4%          1.4%      1769
#: 150       2.4%          2.1%      1872
#: 1000      3.1%          3.3%      1905
#: === ========== ============= =========
#:
#: **The window is ~8x to ~60x in the old convention = 13.6x to 102x in this
#: one.** Below it the ECC phase estimate degrades; above it the *fit* degrades
#: whether or not ECC runs, as the water tail reaches into the fitted range (it
#: is NAA that moves, +2.1% at 150x and +3.3% at 1000x, old convention).
#:
#: **testcsi53 measures 11-26x old = 19-44x new, median 16x old = 27x new**
#: across its 81 sub-voxels, i.e. the middle of the window — the "residual water
#: by design" is well chosen, and it is what :data:`ARM1_WATER_RATIO` is set to.
#: ECC's phase estimate keeps improving with more water at no cost to the fit,
#: so 34-85x (new) is the sweet spot if it is ever a free parameter.
MIN_WATER_RATIO_FOR_ECC = 13.6


#: Eddy-current transient, measured on testcsi53 rather than assumed.
#:
#: Taken from ``ecc_phase`` on the real study with its linear-in-t part (the
#: static B0 offset, handled separately by ``b0_offsets``) removed. What is left
#: is the genuine transient, and the striking thing is that it is **mostly
#: spatial**: the part common to every voxel peaks at 0.31 rad, while a typical
#: voxel reaches 0.96 rad (55 deg) and the voxel-to-voxel spread is 0.61 rad.
#:
#: Spread against time, over the window where water is reliable:
#:
#: ====== ============ ==========
#: t      common       spread
#: ====== ============ ==========
#: 2 ms   +0.071 rad   0.648 rad
#: 10 ms  +0.026 rad   0.509 rad
#: 20 ms  +0.004 rad   0.353 rad
#: 50 ms  -0.051 rad   0.203 rad
#: ====== ============ ==========
#:
#: 0.648 -> 0.203 rad over 48 ms is a 40 ms decay, which is what ``EDDY_TAU_S``
#: encodes. **This is the half of ECC's job the phantom was missing** -- a phase
#: error that distorts every lineshape and dephases any sum, and the thing ECC
#: exists to remove.
EDDY_SPREAD_RAD = 0.65
EDDY_COMMON_RAD = 0.07
EDDY_TAU_S = 0.040

#: ❌ **WITHDRAWN 2026-08-09 — do not use, and do not re-derive them this way.**
#: ``ECC_CALIBRATED_EDDY_SCALE = 3.0`` / ``ECC_CALIBRATED_B0_SD_HZ = 5.0`` were
#: fitted on 2026-08-08 to make the phantom reproduce the measured ECC gain.
#: **They were fitted against the inverted Fermi filter** (see
#: ``Phantom.reconstruct``), which was destroying 98 % of the signal, so they
#: were compensating for a bug rather than describing the scanner.
#:
#: Re-derived after the fix, holding B0 at the phase map's own 2.21 Hz: **the
#: eddy term is not the lever.** Across its whole range the post-ZF ECC gain on
#: the centre 5x5 moves only 1.475 (eddy 0) to 1.386 (eddy x1), i.e. by 0.09 and
#: in the *wrong* direction, against a target of **1.55**. A whole-table fit
#: picks eddy = 0, which is physically wrong -- the transient is measured -- and
#: beats the measured value by only 0.055 rms.
#:
#: 🔑 **The residual is the Fermi x ECC INTERACTION, not the eddy phase.**
#: Relative S/N with ECC: real **1.36 / 1.46 / 1.63** for none / 9010 / 7510
#: against the phantom's **1.38 / 1.37 / 1.49**. The real gain GROWS with the
#: filter -- apodisation blurs neighbouring voxels together, giving ECC more
#: correlation to break -- and the phantom barely shows it. So what is missing
#: is the phantom's **noise correlation under apodisation**: noise is added per
#: phase encode with independent seeds and flat variance across k, which is
#: unlikely to match real k-space noise after coil combination.
#:
#: ⟹ **Leave EDDY_SPREAD_RAD at its measured 0.65.**
#:
#: ✅ **MEASURED ON THE REAL DATA (2026-08-09), and the mechanism is confirmed.**
#: Adjacent-voxel noise correlation read from a signal-free band, centre 5x5,
#: no noiseless reference needed:
#:
#: ======  =====  ==========  ======  ==========  ======
#: Fermi   ECC    real corr   N_eff   phantom     N_eff
#: ======  =====  ==========  ======  ==========  ======
#: none    no        0.649      8.0     0.641       6.9
#: none    yes       0.301     14.3     0.197      12.8
#: 9010    no        0.701      6.5     0.685       5.7
#: 9010    yes       0.266     13.3     0.218      12.4
#: 7510    no        0.756      4.9     0.744       4.1
#: 7510    yes       0.285     12.0     0.265       8.4
#: ======  =====  ==========  ======  ==========  ======
#:
#: 🔑 **Fermi RAISES the correlation (0.649 -> 0.756), and ECC resets it to a
#: floor of ~0.28 whatever the filter.** So the more the filter degrades N_eff
#: (8.0 -> 4.9), the more ECC recovers -- which is exactly why the S/N gain grows
#: with Fermi, and it is RH's account confirmed on the P-file. Per-voxel noise is
#: unchanged throughout, as phase-only requires.
#:
#: 🔑 **Why the SAGE table used the 5x5.** At 9x9 the decorrelation is incomplete
#: and gets WORSE with the filter -- the ECC floor runs 0.344 / 0.374 / 0.434
#: instead of a flat ~0.28 -- because the eddy phase varies across that distance.
#: The 5x5 is the block over which ECC actually works.
#:
#: ✅ **RESOLVED 2026-08-09: THERE IS NO N_eff GAP. It was the estimator.**
#: The phantom appeared to under-produce N_eff by 16-41 % at every block and both
#: ECC conditions, and that drove a long hunt. It does not. N_eff was computed
#: with a **pooled variance**, which is invalid when comparing a
#: **heteroscedastic** field (real, per-voxel sd spread 10-13 %) against a
#: **homogeneous** one (the phantom, 4.8 % = estimator noise). Normalising each
#: voxel to unit variance first — leaving only the correlation structure, which
#: is what N_eff is meant to describe:
#:
#: =======  =====  =============  ==================
#: block    ECC    plain ratio    normalised ratio
#: =======  =====  =============  ==================
#: 5x5      no         0.83            **0.99**
#: 9x9      no         0.71            **1.02**
#: 11x11    no         0.59            **0.96**
#: 5x5      yes        0.71              0.83
#: 9x9      yes        0.80              1.16
#: 11x11    yes        0.72              1.21
#: =======  =====  =============  ==================
#:
#: 🔑 **Without ECC the phantom matches the real noise correlation to within
#: 1-4 %.** With ECC the ratios scatter about 1 with no systematic direction.
#: **The phantom's noise model is right.**
#:
#: ⚠️ The tell was visible all along: real data had **higher** adjacent
#: correlation (0.792 vs 0.743, no ECC) AND **higher** N_eff (5.0 vs 4.1). For a
#: homogeneous field that is impossible — more correlation must mean fewer
#: independent samples. **When two summary statistics contradict each other,
#: suspect the estimator before the physics.**
#:
#: ⚠️ Still true, still unexplained, but now decoupled from any phantom defect:
#: the real field IS heteroscedastic, its noise sd tracks NAA (rho +0.568), and
#: there is **no clean noise-only band** — apparent level falls monotonically
#: with distance from the spectrum (rho -0.943), 1.37x beside the water down to
#: 0.86x far out.
#:
#: ❌ **Six explanations eliminated BY MEASUREMENT — do not re-propose these:**
#: (1) eddy amplitude — sweeping it moves the ECC gain by 0.09, wrong direction;
#: (2) B0 spatial structure — smoothing the field made it worse;
#: (3) the object's k-space content — ``oversample=4`` changes the table by
#: <0.002; (4) the PRESS transition band — same; (5) nearest-neighbour noise
#: correlation — the phantom matches the real value to within 0.015 at every
#: Fermi setting, INCLUDING the negative lobe at lag 3 and the recovery at
#: lag 5; (6) **local water amplitude** — across a 7.5x range of residual water,
#: ECC's decorrelation is flat (rho +0.025, p 0.79), and it does not vary with
#: distance from centre either (rho -0.110, p 0.23).
#:
#: ❌ **(7) The k-space noise model is RIGHT — measured on the P-file, per coil,
#: before combination.** Real noise is white, flat and uncorrelated between
#: encodes, and a phantom-style synthetic is indistinguishable:
#:
#: ==================  ==========  ============  =========  =========
#: source              sd spread   var vs |k|    dkx = 1    dky = 1
#: ==================  ==========  ============  =========  =========
#: real, coil 0            1.6 %   0.996-1.002    -0.000     +0.003
#: real, coil 1            2.0 %   0.991-1.002    -0.008     +0.006
#: real, coil 2            2.1 %   0.998-1.000    -0.007     +0.005
#: phantom-style           1.7 %   0.997-1.001    -0.000     -0.001
#: ==================  ==========  ============  =========  =========
#:
#: ✅ **(8) COIL COMBINATION — IT IS THE CAUSE OF THE HETEROSCEDASTICITY.**
#: ⚠️ This was briefly recorded as "ruled out by RH: a coil-17-only recon behaved
#: like the combination" — **taken on recollection and never measured. That was
#: wrong.** Measured on the 32-coil P-file, analysed 9x9, band -10 to -14.5:
#:
#: ================================  =========  =========  =============
#: recon                             sd spread  min/max    rho(NAA, sd)
#: ================================  =========  =========  =============
#: coil 17 only (no combination)        3.7 %     0.84        +0.219
#: coil 3 only                          4.2 %     0.81        +0.190
#: coil 25 only                         3.9 %     0.82        +0.212
#: **legacy combination, 32 coils**  **14.3 %**   0.54      **+0.807**
#: **prewhitened combination**       **31.7 %**   0.24        +0.168
#: ================================  =========  =========  =============
#:
#: 🔑 **A single coil is HOMOGENEOUS — 3.7-4.2 %, indistinguishable from the
#: phantom's 4.8 % (estimator noise). Combination creates both the
#: heteroscedasticity AND the NAA correlation** (+0.21 single coil -> +0.81
#: combined). Roemer weights each coil by its sensitivity, so combined noise
#: carries the sensitivity map; sensitivity tracks signal because both follow
#: proximity to the coils — which is why the noise appeared to follow NAA while
#: following neither tissue class nor radius.
#:
#: ⚠️ **Prewhitening roughly DOUBLES the spread (31.7 %) while breaking the NAA
#: correlation (+0.168).** It redistributes the heterogeneity rather than
#: removing it. Worth knowing before prewhitening is ever reconsidered.
#:
#: ⟹ **To reproduce real noise structure the phantom would need multiple coils
#: with sensitivity profiles**, not one synthetic channel. Not needed for the
#: N_eff comparison — that gap turned out to be an estimator artefact (above) —
#: but it is what the phantom is missing if per-voxel noise realism ever matters.
#:
#: 📌 **Method note: a recollection is evidence, not a measurement.** This test
#: took four minutes and should have been run the first time.
#:
#: ❌ **(9) The non-metabolite background — irrelevant.** Stripping the composite,
#: then the metabolites too, changes nothing: full 4.1 -> 8.4, no background
#: 4.1 -> 8.2, water only 4.1 -> 8.2. The shortfall survives in a phantom
#: containing nothing but water and noise.
#:
#: ⚠️ **(10) SIGNAL-PROPORTIONAL NOISE — OPEN, not refuted.** Retracted on
#: 2026-08-09 and the retraction PARTLY WITHDRAWN the same day: the ``r = +0.000,
#: p = 1.0`` it rested on was ``scipy.stats.linregress`` **OVERFLOWING** on
#: values of order 1e13, returning the identical null for every window. Redone on
#: normalised values the relationship is real but weak:
#:
#: ===============  ==========  ========  ==============
#: signal window    pearson r   p         significant?
#: ===============  ==========  ========  ==============
#: whole readout      +0.286     0.0098        yes
#: first 200 ms       +0.284     0.010         yes
#: first 50 ms        +0.237     0.033         yes
#: first 20 ms        +0.157     0.16          no
#: ===============  ==========  ========  ==============
#:
#: ⚠️ **Lesson: an r of exactly +0.000 repeated across six windows is a bug, not
#: a null.** Normalise before regressing, and check for overflow warnings.
#:
#: What still argues against a SIMPLE proportional model, and is rank-based so
#: immune to that bug: **NAA predicts the far-band variance far better than
#: total early-FID power** (spearman +0.568 vs +0.205) although the two correlate
#: at +0.790 — backwards if noise scaled with signal, since the FID is
#: water-dominated; and **noise does not follow the signal's spatial pattern** —
#: NAA tracks distance from centre at rho -0.809, noise at -0.066.
#:
#: ❌ **FID TRUNCATION as the source — REFUTED.** The envelope plateaus at
#: **0.0067 of |FID[0]| by 25 % of the readout**, so the signal is gone by
#: ~200 ms and there is nothing at 819 ms to truncate; that plateau IS the noise
#: floor. The NAA correlation also survives heavy apodisation (+0.568 -> +0.409
#: at 40 ms), so the correlated energy sits in the EARLY FID, not the tail.
#:
#: ❌ **(11) PHYSIOLOGICAL noise via tissue class — tested, absent.** Grey and
#: white differ strongly in perfusion and pulsatility, so physiological excess
#: should track the grey fraction. Over a well-spread range (0.108 to 1.000,
#: 37.5 % sd/mean) it does not: rho **-0.067 (p 0.55)**, grey/white sd ratio
#: 0.969. ECC does not change the per-voxel level (1.004) or its spread
#: (13.2 % -> 13.3 %) either.
#:
#: 🐛 **(12) THE MEASUREMENT ITSELF IS CONTAMINATED — there is NO clean
#: noise-only band in this data.** Apparent noise level vs distance from the
#: signal region:
#:
#: ==============  ========  =========  ==========  =============
#: band (ppm)      distance  mean sd    vs 14-24    rho(NAA, sd)
#: ==============  ========  =========  ==========  =============
#: 5.5 to 8            1.2   4.704e6      1.371        +0.820
#: 8 to 14             3.7   3.887e6      1.133        +0.609
#: 14 to 24            9.7   3.430e6      1.000        +0.528
#: -1 to -5            1.6   3.834e6      1.118        +0.534
#: -5 to -10           5.6   3.755e6      1.095        +0.522
#: -10 to -14.5       10.6   2.941e6      0.857        +0.568
#: ==============  ========  =========  ==========  =============
#:
#: **rho(distance, level) = -0.943** — the apparent noise falls monotonically
#: with distance from the spectrum, which is signal-derived energy (sidebands /
#: leakage), not thermal noise.
#:
#: ⚠️⚠️ **EVERY real-data noise measurement in this session used a contaminated
#: band** (the -6 to -14 window is ~1.10x inflated), while the phantom has no
#: such contamination at all. So the real side of every noise comparison is
#: biased upward and the phantom side is not, and **the real-vs-phantom N_eff
#: gap is partly an artefact of the measurement.** Re-measure with the
#: least-contaminated band (-10 to -14.5) before treating that gap as physical.
#:
#: ⚠️ Not the whole story: the NAA correlation does not fall cleanly with
#: distance (rho -0.486; the farthest band is +0.568, above 14-24's +0.528), and
#: coherent contamination should LOWER N_eff whereas the real N_eff was HIGHER
#: than the phantom's. Direction unexplained.
#:
#: 🔑 **TWO SEPARATE CONTAMINANTS, separated by partial correlation** (water and
#: NAA co-vary at +0.849, so raw correlations cannot tell them apart). RH:
#: *"sideband should also be a function of water intensity"* — confirmed, and
#: localised exactly where it should be:
#:
#: ==============  ========  ==============  ==============
#: band (ppm)      distance  partial W|NAA   partial NAA|W
#: ==============  ========  ==============  ==============
#: **5.5 to 8**       1.2       **+0.426**       +0.402
#: 8 to 14            3.7         -0.279         +0.556
#: 14 to 24           9.7         -0.223         +0.469
#: -1 to -5           1.6         -0.199         +0.457
#: -5 to -10          5.6         -0.327         +0.537
#: -10 to -14.5      10.6         -0.150         +0.445
#: ==============  ========  ==============  ==============
#:
#: * **Adjacent to water (5.5-8 ppm) water contributes independently (+0.426)** —
#:   the water sideband, in the one band that is 37 % elevated.
#: * **Everywhere else water's partial goes NEGATIVE** while NAA's stays strongly
#:   positive: water sidebands do not explain the broadband floor.
#:
#: ⚠️ **Untested hypothesis for the NAA-linked floor: FID TRUNCATION.** The
#: readout is cut at 819 ms and truncation wings fall as 1/df — slow, which would
#: explain why the NAA correlation barely decays with distance while the level
#: does. Water is short-lived so contributes little truncation energy but plenty
#: of localised sideband. Test by comparing matched-distance bands under
#: different apodisation.
#: some voxels is another. Identify what before modelling it.


def smooth_field(grid: tuple[int, int], fov_mm: tuple[float, float], *,
                 between_voxel_sd_hz: float, acquired: tuple[int, int],
                 correlation_mm: float = 12.0, gradient_hz_per_cm: float = 0.0,
                 seed: int = 0) -> np.ndarray:
    """A continuous B0 field (Hz) on the object grid, with intravoxel variation.

    A Gaussian random field of the given correlation length, plus an optional
    linear gradient along the first axis. It is scaled so the SD of its
    ACQUIRED-voxel means is ``between_voxel_sd_hz``, which makes it directly
    comparable to a piecewise-constant field drawn at that SD (2.21 Hz measured
    on testcsi53). The part inside each acquired voxel is what only an
    overdiscrete correction can reach.
    """
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    mm = (fov_mm[0] / grid[0], fov_mm[1] / grid[1])
    field = gaussian_filter(rng.normal(size=grid),
                            (correlation_mm / mm[0], correlation_mm / mm[1]), mode="wrap")
    if gradient_hz_per_cm:
        x = (np.arange(grid[0]) - grid[0] / 2) * mm[0] / 10.0
        field = field + gradient_hz_per_cm * x[:, None]
    f = grid[0] // acquired[0], grid[1] // acquired[1]
    means = field.reshape(acquired[0], f[0], acquired[1], f[1]).mean(axis=(1, 3))
    field = (field - means.mean()) * (between_voxel_sd_hz / means.std())
    return field


def eddy_transient(matrix: tuple[int, int], points: int, dwell: float, *,
                   spread_rad: float = EDDY_SPREAD_RAD,
                   common_rad: float = EDDY_COMMON_RAD,
                   tau_s: float = EDDY_TAU_S,
                   seed: int = 0) -> np.ndarray:
    """A realistic per-voxel eddy-current phase, shaped ``(nx, ny, points)``.

    One decaying exponential per voxel with a Gaussian spread of amplitudes,
    plus the small part common to the whole slab. Scale ``spread_rad`` to 0 for
    a control arm, or above 1 to ask what a worse gradient chain would cost.
    """
    t = np.arange(points) * dwell
    decay = np.exp(-t / tau_s)
    amplitudes = np.random.default_rng(seed).normal(0.0, spread_rad, size=matrix)
    return (amplitudes[:, :, None] + common_rad) * decay[None, None, :]


@dataclass
class Phantom:
    """A simulated acquisition: k-space plus the truth that produced it."""

    kspace: np.ndarray                       # (nx, ny, points), complex
    truth: dict[str, float]                  # metabolite -> true amplitude
    dwell: float
    hzppm: float
    noise_sigma: float = 0.0
    meta: dict = field(default_factory=dict)

    def reconstruct(self, size: int, *, fermi: bool = True,
                    fermi_cutoff: float | None = None,
                    fermi_kt: float | None = None,
                    fermi_legacy: bool = False,
                    ecc: ECCSettings | None = None,
                    ecc_zf: ECCSettings | None = None,
                    spatial: str = "fermi", overdiscrete=None,
                    field_hz: np.ndarray | None = None) -> np.ndarray:
        """Run the **real** recon path. Returns the zero-filled volume.

        Every step is the pipeline's own function — ``apply_fermi``,
        ``kspace_to_image``, ``combine_coils``, ``apply_spatial_path``. Nothing
        here reimplements a transform, because a simulation that did would be
        measuring the reimplementation.
        """
        if ecc is not None or ecc_zf is not None:
            ratio = self.meta.get("water_ratio", 0.0)
            if ratio < MIN_WATER_RATIO_FOR_ECC:
                # Not "a bit noisy" — the phase is then estimated from whatever
                # else sits near the carrier and applied to the whole FID.
                raise ValueError(
                    f"this phantom's residual water is {ratio:.2g}x the tallest "
                    f"metabolite peak; ECC needs at least "
                    f"{MIN_WATER_RATIO_FOR_ECC:g}x or it estimates its phase "
                    f"from the composite's 4.3 ppm edge and applies it to "
                    f"everything (measured: 3x -> 6.8% worst error, 1x -> 24%, "
                    f"0.3x -> 100%; real data runs 11-26x). "
                    f"Raise water_amplitude. The .COORD stops at 0.1 ppm and "
                    f"carries no water at all, so it must be supplied here."
                )
        kspace = self.kspace
        if spatial == "kirchner":
            fermi = False        # the target SRF replaces the Fermi window
        if fermi:
            # 🐛 FIXED 2026-08-09, and the workaround REMOVED 2026-08-25.
            # `fermi_axis` returns a window centred on the k-space origin (max
            # at index n/2), which is where the scanner puts DC. This used to
            # shift into that convention, filter, and shift back, because
            # `image_to_acquired_kspace` emitted DC at (0, 0); applying the
            # window directly multiplied the phantom's DC by **0.004** and
            # passed its corners at 1.0, a HIGH-PASS costing 98 % of the signal.
            #
            # 🔑 `image_to_acquired_kspace` now emits DC at n/2 natively -- the
            # scanner's convention -- because `kspace_to_image` gained the
            # pre-FFT origin shift it was missing, and the two stayed exact
            # inverses (round-trip pinned to 1e-16). So the shift/unshift pair
            # became a double negative that reintroduced the high-pass: it took
            # the centre signal to **0.111**. Filter directly.
            kspace = apply_fermi(kspace, cutoff=fermi_cutoff,
                                 legacy=fermi_legacy,
                                 **({} if fermi_kt is None else {"kt": fermi_kt}))
        image = kspace_to_image(kspace)
        combined = combine_coils(iter([image]), what="phantom")
        if spatial == "kirchner":
            from ..recon.recon import apply_spatial_path_overdiscrete
            volume, _pre, _info = apply_spatial_path_overdiscrete(
                combined, 1.0 / self.dwell, size,
                fov_mm=float(self.meta.get("fov_mm", (160.0,))[0]),
                settings=overdiscrete, field_hz=field_hz, ecc=ecc, ecc_zf=ecc_zf)
            return volume
        return apply_spatial_path(combined, 1.0 / self.dwell, size,
                                  ecc=ecc, ecc_zf=ecc_zf)


#: Width of the raised-cosine roll-off applied at each end of the fitted range
#: before the spectrum is transformed, in ppm.
#:
#: The ``.COORD`` stops at the fit limits, where the curve is still at the
#: baseline level — **13 % of the peak on the low-field edge here**, not zero.
#: Simply zeroing beyond it is a step of that size, and because the Hilbert
#: transform is non-local the resulting dispersion is wrong *everywhere*, not
#: only near the edge. Metabolite signal at those edges is only 1.8 % and 0.8 %
#: of peak, so the taper costs almost nothing where it is applied.
#:
#: ⚠️ **It is nevertheless OFF, and this comment used to read as though it were
#: on.** RH spotted the consequence directly: every simulated panel carries a
#: visible noise spike at both ends of the spectrum. Measured on the noiseless
#: null (deterministic, so these are exact), residual excursion at the outermost
#: points in units of the mid-band sd, and the null's own error:
#:
#: ===== ======== ======= ======= ======= ======== ==========
#: taper edge/sd  Glu     Gln     NAA     MYO      sum|bias|
#: ===== ======== ======= ======= ======= ======== ==========
#:  0.00   19.1   +5.2 %  +42.4 % +0.9 %  -2.1 %    0.351
#:  0.06    7.0   +8.6 %  +37.1 % +2.5 %  +0.1 %    0.337
#:  0.12    5.3   +2.5 %  +17.8 % +2.4 %  -6.5 %    0.483
#: ===== ======== ======= ======= ======= ======== ==========
#:
#: 0.06 cuts the artefact ~3x and does not degrade the null; 0.12 starts to cost
#: real metabolites (GPC -14.9 %).
#:
#: ✅ **BACK TO 0.0 (2026-08-08), and it should stay there.** It was briefly
#: 0.06 while the band-edge step was being chased, and the arms were re-run on
#: that — but the taper is a workaround applied *inside* the fitted window, and
#: it costs **GPC ~6 points in every S/N bin**. The step is now removed at its
#: source by :func:`~mrsi_pipeline.sim.truth.analytic_composite`, which is what
#: to use instead (``--analytic-composite``). Anything quoted from the brief
#: 0.06 interval is not comparable to anything else.
DEFAULT_TAPER_PPM = 0.0

#: Sub-voxels per acquired voxel along each axis when building the OBJECT.
#:
#: 1 builds the object directly on the acquired grid, which is what the phantom
#: did until 2026-08-09 — and which makes the object band-limited to the sampled
#: encodes **by construction**. A real object is not: it has structure finer
#: than a voxel and k-space energy past the last phase encode, and the
#: acquisition truncates it. That truncation is where Gibbs ringing comes from,
#: and it is why a soft PRESS edge matters at all (RH: *"The press box lies at
#: 50 % max in the GE system… The PSF for a rectangle deviates from a
#: rectangle, especially where Fermi effect is greatest"*).
#:
#: With ``oversample > 1`` the object is built on ``matrix * oversample``, the
#: forward transform runs there, and k-space is then **cropped to the sampled
#: encodes** — the truncation the scanner performs. 4 puts a 5 mm sub-voxel
#: structure on a 10 mm acquired voxel at 2.5 mm resolution.
DEFAULT_OVERSAMPLE = 1

#: Kept as a separate name so the illustration cannot silently drift from the
#: arms. Also 0.0 now — the illustration gets its clean band edges from the
#: analytic composite, not from a taper.
ILLUSTRATION_TAPER_PPM = 0.0


def _taper(values: np.ndarray, ppm: np.ndarray, width_ppm: float) -> np.ndarray:
    """Raised-cosine roll-off to zero at both ends of the ppm range."""
    if width_ppm <= 0:
        return values
    lo, hi = min(ppm[0], ppm[-1]), max(ppm[0], ppm[-1])
    window = np.ones_like(values, dtype=float)
    rising = (ppm - lo) / width_ppm
    falling = (hi - ppm) / width_ppm
    for ramp in (rising, falling):
        edge = ramp < 1.0
        window[edge] *= 0.5 * (1.0 - np.cos(np.pi * np.clip(ramp[edge], 0.0, 1.0)))
    return values * window


def _analytic_fid(spectrum_real: np.ndarray, ppm: np.ndarray, *, points: int,
                  dwell: float, hzppm: float,
                  taper_ppm: float = DEFAULT_TAPER_PPM) -> np.ndarray:
    """A real absorption spectrum on a ppm axis -> a complex FID on the data grid.

    The ``.COORD`` curves are the **real, absorption-mode** line. Its dispersion
    partner is the Hilbert transform of it — Kramers-Kronig — and making the
    spectrum analytic in frequency is exactly the statement that the FID is
    one-sided in time, i.e. a physical FID starting at t=0. Inverse-transforming
    the bare real curve instead gives a two-sided signal: half the energy lands
    at negative time, which is not something an acquisition can produce.

    The curves cover only the fitted range, so they are interpolated into a
    full-bandwidth spectrum and left empty elsewhere. That is where the water
    goes, added separately.
    """
    tapered = _taper(np.asarray(spectrum_real, dtype=float), ppm, taper_ppm)
    freqs = np.fft.fftshift(np.fft.fftfreq(points, dwell))
    offset_hz = (WATER_PPM - ppm) * hzppm          # ppm axis -> offset from carrier
    order = np.argsort(offset_hz)
    resampled = np.interp(freqs, offset_hz[order], tapered[order],
                          left=0.0, right=0.0)

    # Build the analytic signal in *our* transform convention rather than
    # borrowing one: after ``ifft`` index 0 is t=0, 1..N/2-1 are positive times
    # and N/2.. are negative. Zeroing the negative half and doubling the
    # positive one is the analytic construction, and it is what makes the FID
    # causal. scipy's ``hilbert`` assumes the opposite sign and puts 99.8 % of
    # the energy at negative time here — verified, not guessed.
    fid = np.fft.ifft(np.fft.ifftshift(resampled))
    fid[1:points // 2] *= 2.0
    fid[points // 2:] = 0.0
    return fid


def truth_fids(
    truth: GroundTruth,
    *,
    points: int,
    dwell: float,
    hzppm: float,
    scale: dict[str, float] | None = None,
    target_ppm: float | None = None,
    taper_ppm: float = DEFAULT_TAPER_PPM,
    basis: "BasisSet | None" = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-metabolite FIDs and the composite FID, on the acquisition grid.

    ``target_ppm`` applies extra apodisation to reach that total Voigt width.
    It can only **broaden**: the curves already carry the study's own linewidth,
    so a target below it is refused rather than silently ignored.

    **The Gaussian goes on the composite too, the Lorentzian does not.** RH:
    *"MMs and Lips are chemical shift dispersions and T2. T2\\* is the constant
    between metabolites and MMs and Lips."* The swept Gaussian stands for T2\\*
    — a property of the shim, common to everything in the voxel — so broadening
    the metabolites while leaving the non-metabolite background at the study's
    width would simulate a condition no scanner can produce. The 1.25 Hz
    Lorentzian is metabolite T2 and stays metabolite-only; the composite's own
    intrinsic width is already in the curve it came from.

    ``basis`` switches the metabolites to the basis set's own lineshapes instead
    of the ``.COORD``'s. See :func:`basis_metabolite_fids` — it is the only way
    to reach the narrow arm, since the ``.COORD`` curves carry the study's own
    linewidth and apodisation cannot take it back off.
    """
    scale = scale or {}
    composite = _analytic_fid(truth.composite, truth.ppm, points=points,
                              dwell=dwell, hzppm=hzppm, taper_ppm=taper_ppm)

    if basis is not None:
        metabolites = basis_metabolite_fids(
            basis, truth, points=points, dwell=dwell, hzppm=hzppm,
            scale=scale, target_ppm=target_ppm)
        composite = composite * _composite_scale(
            truth, metabolites, scale=scale, points=points, dwell=dwell,
            hzppm=hzppm, taper_ppm=taper_ppm)
        return metabolites, composite

    per_metabolite: dict[str, np.ndarray] = {}
    for name, amplitude in truth.amplitudes.items():
        factor = scale.get(name, 1.0)
        curve = factor * amplitude * truth.unit_curves[name]
        per_metabolite[name] = _analytic_fid(curve, truth.ppm, points=points,
                                             dwell=dwell, hzppm=hzppm,
                                             taper_ppm=taper_ppm)

    if target_ppm is not None:
        gaussian_hz = incremental_gaussian(truth.linewidth_ppm(), target_ppm,
                                           hzppm=hzppm,
                                           lorentzian_hz=METABOLITE_T2_HZ)
        # One weighting, applied to everything: T2* is a property of the voxel,
        # not of what is in it.
        weights = gaussian_weights(points, dwell, gaussian_hz=gaussian_hz)
        for name in per_metabolite:
            per_metabolite[name] = per_metabolite[name] * weights
        composite = composite * weights
    return per_metabolite, composite


def _composite_scale(truth: GroundTruth, metabolites: dict[str, np.ndarray], *,
                     scale: dict[str, float], points: int, dwell: float,
                     hzppm: float, taper_ppm: float) -> float:
    """Put the ``.COORD`` composite into the basis' amplitude convention.

    The two sources are not commensurate. On the ``.COORD`` route the
    metabolites and the composite come from the same file, so their ratio is
    whatever LCModel fitted — **34.6 % of peak here**, against the file's own
    35.4 %. On the basis route the metabolites carry the basis' arbitrary
    scaling instead, and the composite silently drops to **2.0 %**: a phantom
    with no macromolecular background, spline baseline or model mismatch for
    LCModel to solve, which is not the thing the study is about.

    Matched on the **integrated** metabolite signal rather than on peak height,
    since the two routes sit at different linewidths and only the integral is
    invariant to that. ``fid[0]`` is exactly that integral, and apodisation
    leaves it untouched.
    """
    total = np.zeros(len(truth.ppm), dtype=float)
    for name, amplitude in truth.amplitudes.items():
        total = total + scale.get(name, 1.0) * amplitude * truth.unit_curves[name]
    reference = _analytic_fid(total, truth.ppm, points=points, dwell=dwell,
                              hzppm=hzppm, taper_ppm=taper_ppm)
    built = sum(metabolites.values())
    if not np.abs(reference[0]):
        return 1.0
    return float(np.abs(built[0]) / np.abs(reference[0]))


def basis_metabolite_fids(
    basis: "BasisSet",
    truth: GroundTruth,
    *,
    points: int,
    dwell: float,
    hzppm: float,
    scale: dict[str, float] | None = None,
    target_ppm: float | None = None,
) -> dict[str, np.ndarray]:
    r"""Metabolite FIDs from the ``.basis``, at any linewidth down to the grid's.

    **The narrow arm of the sweep — AC/DC's target condition — needs this.** The
    ``.COORD`` curves carry the study's own linewidth (0.0565 ppm on the 9x9
    sum) and apodisation only broadens, so 0.02 and 0.03 ppm are unreachable
    from them. Selecting the sharpest sub-voxels does not get there either: it
    bottoms out near 0.036 ppm and costs the composition, since sharp voxels are
    a different part of the slab. The basis carries only its intrinsic
    lineshape, so the whole 0.02-0.09 range comes from **one** truth with the
    well-determined whole-grid composition.

    Amplitudes are the truth's own, and they come back: fitted at 0.02 ppm the
    input ratios return NAA -0.5 %, Glu +4.5 %, MYO -1.9 %, GPC -4.9 %. So the
    basis' ``CONC``/``TRAMP`` scaling is consistent with LCModel's reported
    concentrations and needs no per-metabolite calibration.

    The composite comes back from :func:`truth_fids` **rescaled** into this
    convention — see :func:`_composite_scale`, without which the phantom has
    almost no non-metabolite background at all.

    **The composite is not narrowed with them**, because MM/Lip shapes exist
    only in the ``.COORD``. RH: their width is chemical-shift dispersion plus
    T2, with T2\* a shared increment on top — and measured off the ``.COORD``
    those components run 12.7-33.6 Hz, so removing a 6.53 Hz T2\* Gaussian
    would change them by only -2 % (at 30 Hz) to -5 % (at 20 Hz). A bounded
    approximation, and the only one in this route.
    """
    scale = scale or {}
    fids = basis.resample(dwell=dwell, points=points)
    missing = [m for m in truth.amplitudes if m not in fids]
    if missing:
        raise ValueError(
            f"the truth names metabolites absent from the basis: {missing}. "
            f"MM and Lip components are LCModel NSIMUL terms and are only ever "
            f"in the composite, never here."
        )

    weights = None
    if target_ppm is not None:
        floor = basis.linewidth_ppm(dwell=dwell, points=points, hzppm=hzppm)
        gaussian_hz = incremental_gaussian(floor, target_ppm, hzppm=hzppm,
                                           lorentzian_hz=METABOLITE_T2_HZ)
        weights = gaussian_weights(points, dwell, gaussian_hz=gaussian_hz)

    out: dict[str, np.ndarray] = {}
    for name, amplitude in truth.amplitudes.items():
        fid = scale.get(name, 1.0) * amplitude * fids[name]
        out[name] = fid if weights is None else fid * weights
    return out


def water_fid(points: int, dwell: float, *, amplitude: float,
              lorentzian_hz: float = WATER_T2_HZ,
              gaussian_hz: float = 0.0,
              offset_hz: float = 0.0) -> np.ndarray:
    r"""Residual water at the carrier, so ECC has something to correct.

    A Voigt like everything else in the voxel: its own T2 Lorentzian, plus the
    **shared** T2\* Gaussian passed in by :func:`build_phantom`. Water ends up
    slightly broader than the metabolites, which is what a shorter T2 means.
    """
    t = np.arange(points) * dwell
    envelope = np.exp(-np.pi * lorentzian_hz * t)
    if gaussian_hz:
        envelope = envelope * np.exp(
            -((np.pi * gaussian_hz * t) ** 2) / (4.0 * np.log(2.0)))
    return amplitude * np.exp(2j * np.pi * offset_hz * t) * envelope


def shared_gaussian_hz(truth: GroundTruth, *, target_ppm: float | None,
                       hzppm: float, points: int, dwell: float,
                       basis: "BasisSet | None" = None) -> float:
    r"""The T2\* increment this phantom applies — to metabolites, background and
    water alike, since T2\* is a property of the voxel rather than its contents.
    """
    if target_ppm is None:
        return 0.0
    floor = (basis.linewidth_ppm(dwell=dwell, points=points, hzppm=hzppm)
             if basis is not None else truth.linewidth_ppm())
    return incremental_gaussian(floor, target_ppm, hzppm=hzppm,
                                lorentzian_hz=METABOLITE_T2_HZ)


def object_to_kspace(image: np.ndarray, *, matrix: tuple[int, int], factor: int,
                     points: int, dwell: float,
                     extra_gaussian_hz: np.ndarray | None = None,
                     eddy_phase: np.ndarray | None = None,
                     b0_offsets: np.ndarray | None = None,
                     coil_sensitivity: np.ndarray | None = None,
                     coil_offsets_hz: np.ndarray | None = None) -> np.ndarray:
    """The object (fine grid) -> sampled k-space: field effects, then the encodes.

    Factored out of :func:`build_phantom` so a second water pool (the CSF pool
    of ``sim/multicoil.py``) passes through the identical field and sampling.

    ``coil_sensitivity`` ``(n_coils, *grid)`` multiplies the object per channel
    BEFORE the encodes are cropped, so each coil sees its own weighting inside
    an acquired voxel; the result is then ``(n_coils, nx, ny, points)``.
    ``coil_offsets_hz`` (same shape) adds a per-coil frequency on top: real
    channels disagree by up to ~0.25 Hz beyond what sensitivity weighting
    explains (sim/multicoil.py, measured on four cortical scans).
    """
    grid = (matrix[0] * factor, matrix[1] * factor)

    def _upsample(a):
        """An acquired-grid field replicated onto the fine grid."""
        a = np.asarray(a)
        return np.repeat(np.repeat(a, factor, axis=0), factor, axis=1)

    if extra_gaussian_hz is not None:
        widths = np.asarray(extra_gaussian_hz, dtype=float)
        if widths.shape == tuple(matrix) and factor > 1:
            widths = _upsample(widths)
        elif widths.shape != tuple(matrix):
            raise ValueError(
                f"extra_gaussian_hz must be shaped {tuple(matrix)}; "
                f"got {widths.shape}")
        t = np.arange(points) * dwell
        image = image * np.exp(
            -((np.pi * widths[:, :, None] * t[None, None, :]) ** 2)
            / (4.0 * np.log(2.0)))

    if eddy_phase is not None:
        # The transient ECC exists to remove. Unlike a B0 offset this is not a
        # linear ramp, so it distorts the lineshape rather than just shifting it.
        phase = np.asarray(eddy_phase, dtype=float)
        if phase.ndim == 1:
            phase = np.broadcast_to(phase, (*matrix, points))
        if phase.shape != (*matrix, points):
            raise ValueError(
                f"eddy_phase must be shaped {(*matrix, points)} or ({points},); "
                f"got {phase.shape}")
        # Given per ACQUIRED voxel; replicate across its sub-voxels. The eddy
        # field is smooth on this scale, so a constant within a voxel is the
        # right first approximation.
        if factor > 1:
            phase = _upsample(phase)
        image = image * np.exp(1j * phase)

    if b0_offsets is not None:
        # A static offset is a phase ramp in time. This is what makes voxels
        # add incoherently, and what ECC's phase estimate removes.
        offsets = np.asarray(b0_offsets, dtype=float)
        # Either per ACQUIRED voxel (replicated, piecewise constant) or already
        # on the object's fine grid -- a continuous field with real intravoxel
        # variation, which is what an overdiscrete B0 correction exists for
        # (see :func:`smooth_field`).
        if offsets.shape == tuple(grid) and factor > 1:
            pass
        elif offsets.shape != tuple(matrix):
            raise ValueError(
                f"b0_offsets must be shaped {tuple(matrix)} or {tuple(grid)}; "
                f"got {offsets.shape}")
        elif factor > 1:
            offsets = _upsample(offsets)
        t = np.arange(points) * dwell
        image = image * np.exp(2j * np.pi * offsets[:, :, None] * t[None, None, :])

    def _crop(kspace):
        if factor == 1:
            return kspace
        # Keep only the encodes the scanner samples. Everything outside is the
        # object's real out-of-band content, and discarding it is exactly the
        # truncation the acquisition performs -- which is where Gibbs ringing
        # comes from, and what a soft selection edge reduces.
        # 🔑 `image_to_acquired_kspace` emits DC at n/2 (the scanner's
        # convention), so k-space is ALREADY centred and the crop is a plain
        # centre slice. It used to fftshift in and ifftshift out, which since
        # 2026-08-25 would move DC to the corner and crop the wrong encodes.
        cx, cy = grid[0] // 2, grid[1] // 2
        hx, hy = matrix[0] // 2, matrix[1] // 2
        return kspace[cx - hx:cx - hx + matrix[0], cy - hy:cy - hy + matrix[1]]

    if coil_sensitivity is None:
        return _crop(image_to_acquired_kspace(image))
    sens = np.asarray(coil_sensitivity)
    if sens.shape[1:] != tuple(grid):
        raise ValueError(f"coil_sensitivity must be shaped (n_coils, {grid[0]}, {grid[1]}); "
                         f"got {sens.shape}")
    if coil_offsets_hz is None:
        return np.stack([_crop(image_to_acquired_kspace(image * c[:, :, None])) for c in sens])
    t = np.arange(points) * dwell
    return np.stack([_crop(image_to_acquired_kspace(
        image * c[:, :, None] * np.exp(2j * np.pi * df[:, :, None] * t[None, None, :])))
        for c, df in zip(sens, np.asarray(coil_offsets_hz))])


def build_phantom(
    truth: GroundTruth,
    *,
    matrix: tuple[int, int],
    fov_mm: tuple[float, float],
    box_mm: tuple[float, float],
    points: int,
    dwell: float,
    hzppm: float,
    metabolite_ppm: dict[str, float],
    scale: dict[str, float] | None = None,
    target_ppm: float | None = None,
    noise_sigma: float = 0.0,
    seed: int = 0,
    water_amplitude: float = 0.0,
    displacement: bool = True,
    basis: "BasisSet | None" = None,
    b0_offsets: np.ndarray | None = None,
    eddy_phase: np.ndarray | None = None,
    extra_gaussian_hz: np.ndarray | None = None,
    composition: dict[str, np.ndarray] | None = None,
    taper_ppm: float = DEFAULT_TAPER_PPM,
    oversample: int = DEFAULT_OVERSAMPLE,
    transition_mm: float = 0.0,
    coil_sensitivity: np.ndarray | None = None,
    tissue_fraction: np.ndarray | None = None,
    coil_offsets_hz: np.ndarray | None = None,
) -> Phantom:
    r"""Assemble one simulated acquisition.

    ``metabolite_ppm`` gives the resonance each metabolite is *localised* by —
    its dominant peak, since that is what the selection pulse sees. Anything
    absent gets no displacement.

    ``basis`` builds the metabolites from the basis set rather than the truth's
    ``.COORD`` curves, which is what the 0.02-0.03 ppm arm requires — see
    :func:`basis_metabolite_fids`.

    ``composition`` makes the phantom **heterogeneous**: a per-voxel multiplier
    on each metabolite's truth amplitude, shaped like ``matrix``. Two things can
    only be tested with it, and both are silently null without it:

    * **Chemical shift displacement.** Each metabolite is refocused from a
      slightly displaced volume, but if every voxel holds the same spectrum it is
      displaced into identical content and the effect is **exactly zero by
      construction**. Only a composition gradient turns displacement into bias.
    * **Averaging over a real ROI.** A uniform phantom isolates the SNR mechanism
      (arm 1) but removes both Jensen's gap and the competing cost -- summing
      voxels of differing composition gives the fit one lineshape that matches no
      single voxel. That cost grows with heterogeneity and the per-voxel path
      does not pay it.

    ``extra_gaussian_hz`` broadens each voxel by its own additional Gaussian --
    **spatially varying T2\***, which is what arm 3 needs and what a single
    ``target_ppm`` cannot express. It is the *within*-voxel field spread; the
    *between*-voxel spread is ``b0_offsets``. Different statistics doing
    different jobs: the first broadens a line, the second dephases a sum.

    ``b0_offsets`` is a per-voxel frequency offset in Hz, shaped like ``matrix``
    — the residual the high-order shims leave. **Without it the phantom cannot
    evaluate ECC at all.** Every voxel would carry identical phase, so a sum over
    voxels is already perfectly coherent and the correction has nothing to align;
    ECC could then only ever show its cost. With it, a sum dephases exactly as
    real data does, and ECC recovers the loss — which is where its measured gain
    comes from (5x5 average SNR 1.00 -> 1.41 in the SAGE comparison, against
    ~1.0 per voxel). testcsi53's measured between-sub-voxel SD is 2.21 Hz,
    peak-to-peak 12.0.
    """
    fids, composite = truth_fids(truth, points=points, dwell=dwell, hzppm=hzppm,
                                 scale=scale, target_ppm=target_ppm,
                                 basis=basis, taper_ppm=taper_ppm)

    # The OBJECT lives on a finer grid than the acquisition; k-space is cropped
    # to the sampled encodes afterwards. See :data:`DEFAULT_OVERSAMPLE`.
    factor = max(1, int(oversample))
    grid = (matrix[0] * factor, matrix[1] * factor)

    def _upsample(a):
        """An acquired-grid field replicated onto the fine grid."""
        a = np.asarray(a)
        return np.repeat(np.repeat(a, factor, axis=0), factor, axis=1)

    profiles = metabolite_profiles(
        {k: v for k, v in metabolite_ppm.items() if k in fids} if displacement
        else {}, grid, fov_mm, box_mm, hzppm=hzppm,
        transition_mm=transition_mm)
    from .selection import selection_profile
    flat = selection_profile(grid, fov_mm, box_mm, transition_mm=transition_mm)
    if tissue_fraction is not None:
        # The non-CSF share of each point (sim/multicoil.py's CSF pool fills the
        # rest): scales metabolites, background and tissue water alike.
        tf = np.asarray(tissue_fraction, dtype=float)
        if tf.shape == tuple(matrix) and factor > 1:
            tf = _upsample(tf)
        elif tf.shape != tuple(grid):
            raise ValueError(f"tissue_fraction must be shaped {tuple(matrix)} or "
                             f"{tuple(grid)}; got {tf.shape}")
        flat = flat * tf
        profiles = {k: v * tf for k, v in profiles.items()}

    image = np.zeros((*grid, points), dtype=np.complex128)
    for name, fid in fids.items():
        profile = profiles.get(name, flat)
        if composition is not None and name in composition:
            weights = np.asarray(composition[name], dtype=float)
            if weights.shape != tuple(matrix):
                raise ValueError(
                    f"composition['{name}'] must be shaped {tuple(matrix)}; "
                    f"got {weights.shape}")
            weights = _upsample(weights)
            # Scaling the *profile* rather than the FID keeps the displacement
            # and the composition independent, which is the whole point: the
            # metabolite is displaced across its own concentration gradient.
            profile = profile * weights
        image += profile[:, :, None] * fid[None, None, :]
    # The composite and the water are not localised per metabolite: the MMs are
    # broad and their displacement is not resolvable, and water is at the
    # carrier so it does not move at all.
    image += flat[:, :, None] * composite[None, None, :]
    water_ratio = 0.0
    if water_amplitude:
        water = water_fid(points, dwell, amplitude=water_amplitude,
                          gaussian_hz=shared_gaussian_hz(
                              truth, target_ppm=target_ppm, hzppm=hzppm,
                              points=points, dwell=dwell, basis=basis))
        # Measured before the spatial transform, where every voxel inside the
        # box holds the same spectrum, so this is the ratio ECC will see.
        #
        # ⚠️ **METABOLITES ONLY — the composite is deliberately excluded**
        # (changed 2026-08-08). It used to be ``sum(fids.values()) + composite``,
        # which made the denominator depend on the background: a smaller
        # background bought less ACTUAL water at the same nominal ratio, and
        # water is ECC's only input. Measured at a fixed nominal 16, that alone
        # took post-ZF ECC's S/N gain from x1.41 (measured composite) to x1.00
        # (25 Hz Gaussian at MM09 height) — an artefact of the calibration, not
        # a property of the background. With metabolites alone the denominator
        # is identical for every background, so backgrounds are comparable.
        metabolite_peak = np.abs(np.fft.fft(sum(fids.values()))).max()
        water_ratio = float(np.abs(np.fft.fft(water)).max()
                            / max(metabolite_peak, 1e-30))
        image += flat[:, :, None] * water[None, None, :]

    kspace = object_to_kspace(image, matrix=matrix, factor=factor, points=points,
                              dwell=dwell, extra_gaussian_hz=extra_gaussian_hz,
                              eddy_phase=eddy_phase, b0_offsets=b0_offsets,
                              coil_sensitivity=coil_sensitivity,
                              coil_offsets_hz=coil_offsets_hz)
    if noise_sigma:
        if kspace.ndim != 3:
            raise ValueError("noise_sigma is single-coil; sim/multicoil.py draws "
                             "multi-coil noise itself")
        kspace = kspace + _phase_encode_noise(kspace.shape, noise_sigma, seed)

    return Phantom(
        kspace=kspace,
        truth=truth.scaled_amplitudes(scale),
        dwell=dwell, hzppm=hzppm, noise_sigma=noise_sigma,
        meta={"target_ppm": target_ppm, "seed": seed, "fov_mm": tuple(fov_mm),
              "oversample": factor,
              "displacement": displacement, "water_amplitude": water_amplitude,
              # What ECC actually cares about — see MIN_WATER_RATIO_FOR_ECC.
              "water_ratio": water_ratio,
              # Which lineshape source produced the metabolites. A 0.02 ppm arm
              # can only be the basis route, and mixing the two within a sweep
              # would compare different constructions as if they were conditions.
              "metabolite_source": "basis" if basis is not None else "coord",
              # Zero here means ECC has nothing to align and is inert by
              # construction — a result about the phantom, not the pipeline.
              "b0_sd_hz": 0.0 if b0_offsets is None else float(
                  np.std(np.asarray(b0_offsets, dtype=float))),
              # Zero here means ECC has nothing to *gain*, only its cost to pay.
              "eddy_peak_rad": 0.0 if eddy_phase is None else float(
                  np.abs(np.asarray(eddy_phase, dtype=float)).max()),
              # Spread of the per-voxel T2* broadening. Zero is the flat-field
              # control: arm 3 must find no bias-vs-position trend there.
              "extra_gaussian_sd_hz": 0.0 if extra_gaussian_hz is None else
              float(np.std(np.asarray(extra_gaussian_hz, dtype=float))),
              # Zero means displacement and averaging are null by construction.
              "heterogeneity": 0.0 if not composition else float(max(
                  np.std(np.asarray(v, dtype=float)) for v in composition.values()))},
    )


def _phase_encode_noise(shape: tuple[int, int, int], sigma: float,
                        seed: int) -> np.ndarray:
    """Complex noise, **one independent seed per phase encode**.

    RH's specification, and where noise physically enters. Drawing it in k-space
    rather than in the image lets the recon's own spatial correlation emerge —
    Fermi weighting and the zero-fill interpolation both shape it, and that
    shaping is exactly what §2.2 and `recon/neff.py` are about. Per-encode seeds
    make a given phantom reproducible encode by encode, so two conditions can be
    compared on identical noise.
    """
    nx, ny, nt = shape
    noise = np.empty(shape, dtype=np.complex128)
    for kx in range(nx):
        for ky in range(ny):
            rng = np.random.default_rng((seed, kx, ky))
            noise[kx, ky] = (rng.normal(0.0, sigma, nt)
                             + 1j * rng.normal(0.0, sigma, nt))
    return noise
