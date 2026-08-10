# The §3.11 bias study: what it establishes

A standalone summary of the forward-model study and the recon decisions it
supports. Numbers here are measured; `docs/recon-plan.md` §3.11 carries the
detail and the caveats, and every result is reproducible with `mrsi-bias`.

> ## State at pause — 2026-08-09
>
> `main` at `c6f6023`, 444 tests green, pushed. **This document and
> `docs/recon-plan.md` §3.11 are the record**; scratch runs are not kept, so
> anything re-opened needs a re-run.
>
> ### 🐛 Everything below was re-run: the phantom's Fermi filter was inverted
> `fermi_axis` returns a window centred on the k-space origin — where the
> scanner puts DC — but the phantom's forward transform emits DC at (0, 0). The
> window was therefore applied **as a high-pass**, multiplying the phantom's DC
> by 0.004 and passing its corners at 1.0. On the centre 5×5 with nothing else
> switched on, NAA came out at **1.8 %** of its unfiltered value. Fixed
> (`42268ca`), with a regression test that pins the *direction*.
>
> ⚠️ **Every `fermi=True` phantom number in this study predates that fix and has
> been replaced.** The noiseless null tests are unaffected — they ran
> `fermi=False`. Real-data results are unaffected throughout: the bug was in the
> phantom's own path, never in the recon.
>
> **Three calibrations turned out to have been fitted to compensate for it**, and
> a fitted constant that "works" is evidence about the fit, not the scanner:
> `ARM1_SIGMAS` (×16 — the old ladder landed at median S/N 100, missing the
> S/N 3-15 regime the study exists to probe), the pair's linewidth and B0
> (0.060 → 0.050 and 3.55 → 2.21 Hz), and the ECC calibration constants
> (withdrawn).
>
> **Settled and safe to use:** the Fermi 75/40 default and the formula error
> behind it (§2); ECC's mechanism, now measured directly on the P-file (§3);
> average-then-fit at the SNR these studies run (§4); the gate recommendations
> except the S/N floor (§5); arm 3's null (§6); `DKNTMN` 0.02 (§7); the
> truncated-truth analysis and `analytic_composite` (§8).
>
> **Corrected — do not quote the old values:**
> 1. **Arm 3's ×4 hint is withdrawn** (§6): ρ +0.22 (p 0.58) against a published
>    +0.47. And ×2 now *overshoots* in vivo (FWHM 0.076 vs 0.048), so the null
>    passes at a condition harsher than reality. `DEFAULT_MAP_SCALES` is stale.
> 2. **The S/N-floor gate flipped sign** (§5): +2.6 % where it was −6.1 % and
>    described as helping. ⚠️ n=1 per cell — reproduce before acting on it.
> 3. **"ECC-derived S/N counts, with no consistent direction"** (§3): the first
>    half holds, the second does not — ECC now sits consistently 0.6-3.6 points
>    higher at matched achieved S/N.
>
> **Method limits that bound everything here:**
> * ⚠️ **`replicates=8`, the default in every arm, is inadequate below S/N ~10.**
>   The fitted Glu is right-skewed there (bounded at zero, unbounded above), and
>   n=8 subset means span **78 %** at a single titration point. **Prefer
>   medians** — the median slope's error bar is 8× tighter. Any low-S/N number
>   taken from 8 replicates is provisional.
> * ⚠️ **There is no clean noise-only band in this data.** Apparent noise level
>   falls monotonically with distance from the spectrum (ρ = −0.943), from 1.37×
>   beside the water to 0.86× far out. Water sidebands account for the band next
>   to water; a separate NAA-linked component accounts for the rest.
> * ⚠️ **Absolute Glx is not reportable** and has been dropped as a default
>   endpoint: it fails the noiseless null by tens of percent with *zero* noise.
>
> **Still open:** the §6b shim diagonal (background share moves along the sweep);
> the ~1.2× `resample_map` linewidth shortfall; the iron-T2\* arm (§6c, awaiting
> an independent measurement, second-order).

One framing point before anything else. **The truth is defined, not inherited.**
The in vivo fit supplies plausible numbers for a ground truth; it is not a
reference the phantom is trying to agree with. So every bias below **is** an
absolute measurement against a known input, and the study can be run across a
range of baseline settings to measure absolute error — which §7 does. What the
phantom cannot do is validate the in vivo numbers themselves. The 38 % swing in
Glu/tCr between `DKNTMN` 0.02 and 0.25 on real data is not a limitation of the
method; it says the in vivo numbers we started from are themselves a biased
measurement, which is exactly why the phantom is needed.

---

## 1. The simulated phantom

Synthetic k-space pushed through the **real** recon — `apply_fermi`,
`kspace_to_image`, `combine_coils`, `apply_spatial_path` — as a single synthetic
channel, so `phase_align` runs exactly as on real data. Nothing is
reimplemented, because a simulation that reproduced the recon would be measuring
the reproduction.

| ingredient | source |
|---|---|
| metabolite amplitudes | LCModel's fit to the summed 9×9 analysed grid (`mrsi-truth`) |
| metabolite lineshapes | the `.basis`, so any linewidth from 0.0187 ppm up is reachable |
| non-metabolite composite | the `.COORD`'s baseline + MM + Lip curves, **35 % of peak** |
| linewidth | 1.25 Hz Lorentzian (metabolite T2) ⊗ a swept Gaussian (T2\*) |
| residual water | 2.0 Hz Lorentzian (T2 = 159 ms, measured) at **27×** the tallest metabolite |
| B0 dispersion | per-voxel offsets, SD **2.21 Hz** — the phase map's own figure |
| eddy currents | measured transient, 0.96 rad in a typical voxel, τ = 40 ms |
| chemical shift displacement | per-metabolite selected volumes at 12 kHz refocusing |
| noise | per phase encode, own seed, added in k-space |

**The `.COORD` was the unlock.** It carries one curve per component *including*
the MMs and lipids, which are LCModel `NSIMUL` terms present in no basis file.
So the non-metabolite background needs no reconstruction.

> ⚠️ **"Truth is exact by construction" was too strong, and §8 shows why.** The
> `.COORD` stops at the fit limits, where the baseline is still 11-15 % of peak,
> so rebuilding from it and zeroing beyond is a step that rings. The noiseless
> null is clean for the well-conditioned metabolites (NAA +0.9 %, MYO −2.1 %,
> GPC +0.6 %) but **has never passed for Gln (+42 %)**. Glx therefore carries a
> construction floor that no amount of SNR removes — which is why it has been
> dropped as a reported endpoint.

> ⚠️ Two entries above changed with the 2026-08-09 recalibration: water is
> **27×** because its denominator now excludes the composite (the same physical
> water — see `ARM1_WATER_RATIO`), and B0 is **2.21 Hz** because 3.55 floors the
> summed linewidth at 0.067 ppm against a real 0.048. The 3.55-over-2.21 choice
> had been made on the pre-fix phantom.

**What the phantom caught in itself**, each now a regression test:

- **`image_to_kspace` is not the inverse of `kspace_to_image`.** The forward
  transform relocated the object (a point at (6,6) returned at (7,0)). **A
  uniform phantom structurally cannot detect this**, so an earlier "recon is
  +0.00 % transparent" null test was true but vacuous. The rule needs care,
  though: a uniform phantom **can** test spatial *coherence* — post-ZF ECC's
  benefit is exactly a spatial-averaging claim, and the 5×5 sum tests it — but
  not spatial *registration or structure*, which is what slipped through here.
- **A noiseless null test is the spline overfitting, not a null test.** It
  invented a residual (Glu +5.4 %, Gln +42.6 %) that vanishes at the SNR the
  truth was fitted at. Always run replicates at a stated S/N — but **8 is not
  enough below S/N ~10**: the fitted Glu is right-skewed there and n=8 subset
  means span 78 % at one titration point. Prefer medians.
- 🐛 **The phantom's Fermi filter was applied in the wrong k-space centring**,
  acting as a high-pass that destroyed 98 % of the signal. See the state box.
  **A uniform phantom hides this too** — the filter attenuates every voxel
  equally, so nothing looks displaced or distorted; only comparing the *level*
  against no-filter reveals it.
- **The composite silently fell to 2 % of peak instead of 35 %** on the basis
  route, because the two sources are not commensurate. With no background there
  is nothing for the fit to trade against and **no bias appears at all** — the
  whole study depends on getting this right.
- **ECC needs both its inputs simulated** or it is inert by construction.

---

## 2. The MATLAB Fermi formula error, and the 75/40 default

> ⚠️ **The shipped default is 75/40, not 70/40.** 70/40 is where N_eff happened
> to peak on `testcsi25` (71.5), but that study runs S/N 3-5 and tail-derived
> N_eff is noisy there. 75/40 sits in the middle of the measured basin and is
> what `DEFAULT_DIAMETER_PCT` / `DEFAULT_TRANSITION_PCT` set.

**Two separate errors, and only one of them was the lab's.**

**The label was wrong.** The MATLAB's fixed parameters are
`fermi_cutoff = matrix_size/4`, `kt = 2`, and **`cutoff` is a radius**. In
SAGE's diameter convention that is a **50 % diameter, 54.9 % transition** filter
at a 16 matrix — soft and wide. Everything up to now called it "25 % diameter",
mistaking the radius for a diameter and making it look far more aggressive than
the lab ever specified. The N_eff numbers recorded for that arm were always the
correct form; only the name was wrong.

**The transition percentage is not matrix-independent.** `kt = 2` is a fixed
number of *samples*, so as a percentage it goes as 1/N: **54.9 % at a 16 matrix,
62.8 % at 14**. The MATLAB never applied one filter — it applied one that drifts
with matrix size.

**The as-written form is itself an exact Fermi**, which is why it went unnoticed:

    legacy, as written        correct Fermi, shifted cutoff
    1/(1 + e^(f-c)/kt)   ==   1/(1 + e^((f-(c + ln kt))/1))     to 1.1e-16

**Note where `kt` sits.** On the left it divides the *exponential*; in the
correct Fermi it divides the *exponent*, `1/(1 + e^((f-c)/kt))`. That one
difference is the whole bug, and the identity says the slip is a scale of 1 with
the cutoff shifted out by `ln kt` — **58.7 % diameter, 27.5 % transition**.
The legacy filter is therefore **wider and twice as sharp** as intended, which
is what costs signal at the grid edge. `--fermi-legacy` reproduces it
byte-exactly for comparison with old results; it is not a comparison arm.

(An earlier draft of this document printed the left side in the *correct* form,
which makes the identity false — those two differ by 0.22 at the transition.)

**Why 75/40**, on `testcsi53` (PSF in units of the acquired voxel):

| geometry | PSF FWHM | sidelobe | energy > 1 voxel | Cre+PCr %SD | pass < 7 | S/N | N_eff |
|---|---|---|---|---|---|---|---|
| none (boxcar) | 1.20 | 22.0 % | 9.6 % | 8.0 | 28 % | 6 | 49.8 |
| 90/10 (old default) | 1.33 | 20.4 % | 6.3 % | 7.0 | 37 % | 6 | 47.2 |
| **75/40** | 1.48 | 9.6 % | **2.1 %** | 6.0 | 58 % | 8 | 40.3 |
| MATLAB 50/54.9 | 1.64 | 3.6 % | 3.4 % | 5.0 | 73 % | 10 | 46.9 |

- **90/10 was dominated on both studies.** A 10 % transition is nearly a boxcar:
  it paid 11 % of PSF width and bought almost nothing in sidelobes (20.4 % vs
  22.0 % unfiltered). On `testcsi25` it is *worse than no filter* on N_eff.
- **75/40 sits at the minimum of distant contamination.** Energy beyond ±1
  acquired voxel bottoms out near 2 % across a broad basin (diameter 72-80,
  transition 40-60) **and rises again** for the MATLAB's heavier filter, whose
  main lobe is itself wider than a voxel. Heavier apodisation is not
  monotonically cleaner.
- The right mental model: apodisation converts **distant** leakage (skull lipid
  reaching mid-brain) into **local** blur, which the tissue-fraction weighting
  partly absorbs since a neighbour is usually the same structure.

⚠️ **The phantom cannot refine this further.** A block or stripe phantom would
measure the filter's spatial cost directly, but the PRESS box is 45 × 50 mm on
10 mm voxels — **4.5 × 5.0 independent samples**. An MTF needs several cycles
inside the object; 4.5 holds one to two, and recovered contrast comes out
erratic across periods *even with no noise*. The analytic PSF metrics above need
no object and remain the right instrument.

---

## 3. Post-ZF ECC, and its use alongside LCModel

**The SNR case is solid and the phantom reproduces it.** Given both of ECC's
inputs — per-voxel static offsets and the measured transient — the 5×5 summed
NAA peak gains **1.38-1.52×** against the **1.41×** measured on the SAGE export,
and the gain is on the *sum* rather than the voxel in every arm, which is the
real data's signature. At zero B0 dispersion both are 1.00: ECC is inert by
construction when there is nothing to align, which is why an earlier "ECC is
inert" reading said nothing at all.

**Its use with LCModel is now justified rather than assumed.** The reference
control ships `ECCDON=.TRUE.` while specifying no `FILH2O` water reference, so
it was either inert or an unaudited second correction on top of the recon's.
**Measured: it is inert.** Refitting the same spectra with `ECCDON` true and
false gives identical S/N, knot count and every concentration to all reported
digits. There is no double correction, and the recon's ECC is the only one
operating.

⚠️ **Everything previously reported about ECC and bias was measured on an
eddy-free phantom and is withdrawn.** That condition is ECC with nothing to
correct — all of its cost, none of its benefit — and it is not a control, it is
a different experiment. Re-run with both inputs present (B0 dispersion 3.55 Hz
and the measured transient), full arm 1, 7 linewidths × 5 noise levels × 8
realisations:

| estimator | S/N gain from ECC | summed bias change |
|---|---|---|
| single voxel | ×1.05 | **+1 %** |
| **5×5 sum** | **×1.34** | **+3 %** |

*(That table is the **pre-Fermi-fix** phantom record — the phantom's filter was
inverted when it was measured. Read it alongside the P-file measurement below,
which does not depend on the phantom at all.)*

**ECC is bias-neutral and delivers its SNR gain.**

> 🔑 **Superseded by a direct measurement on the P-file (2026-08-09), which is
> better evidence than the phantom.** ECC's benefit is a **noise** effect, not a
> signal one. Adjacent-voxel noise correlation, centre 5×5, read from a
> signal-free band:
>
> | Fermi | ECC | adjacent corr | effective independent voxels |
> |---|---|---|---|
> | none | no | 0.649 | 8.0 |
> | none | yes | 0.301 | 14.3 |
> | 7510 | no | **0.756** | **4.9** |
> | 7510 | yes | **0.285** | **12.0** |
>
> **The Fermi filter raises the correlation; ECC resets it to a floor of ~0.28
> whatever the filter.** So the more the filter degrades the effective count,
> the more ECC recovers — which is why the gain grows with Fermi. Per-voxel
> noise is unchanged throughout, as a phase-only correction requires, and the
> **signal is flat**: on a SAGE table of the same study the NAA peak height runs
> 7400/7200/7400/7400/7600/7600 across all six conditions while noise falls
> 23-34 %. Our recon reproduces that table (7510+ECC 1.63 against SAGE's 1.62).
>
> ⚠️ **Use the centre 5×5.** At 9×9 the decorrelation is incomplete and worsens
> with the filter (floor 0.344 / 0.374 / 0.434), because the eddy phase varies
> over that distance. The 5×5 is the block over which ECC actually works.
>
> ⚠️ **"ECC-derived S/N counts, with no consistent direction" — half retracted.**
> Binned by *achieved* S/N the two conditions nearly coincide, so S/N bought by
> ECC is worth about as much as S/N bought by lower noise. But ECC now sits
> **consistently 0.6-3.6 points higher** in every bin (3 of 7 beyond 2 SE), so
> the "no consistent direction" half is false. Small against a 60-point dynamic
> range, but do not restate it.

**The `DKNTMN` table is likewise overturned**, and the knot confound turns out
not to need a stiff spline to remove. Same 5×5 sums, refitted:

| `DKNTMN` | knots no | knots ECC | bias no | bias ECC | ECC effect | alphaB no | alphaB ECC |
|---|---|---|---|---|---|---|---|
| **0.02** | 46.0 | 53.0 | **0.693** | **0.666** | **−4 %** | 0.0055 | 0.0016 |
| 0.10 | 45.0 | 45.0 | 0.808 | 0.881 | +9 % | 0.0115 | 0.0072 |
| 0.15 | 31.0 | 31.0 | 0.873 | 0.925 | +6 % | 0.0398 | 0.0307 |
| 0.25 | 20.0 | 20.0 | 0.859 | 0.905 | +5 % | 0.1852 | 0.1390 |

- **At the shipped 0.02, ECC is −4 %** — slightly better, not +39 % worse.
- **The knots match exactly from `DKNTMN` 0.10 upward** (45/45, 31/31, 20/20),
  so the branch difference disappears at moderate stiffness. The earlier claim
  that only 0.25 could match them was an artefact of the eddy-free phantom.
- **At matched knots ECC is +5 to +9 % *worse*, not 10 % better.** Both of the
  earlier matched-knot readings were wrong, in opposite directions.
- **`DKNTMN` 0.02 remains the best absolute setting** (0.666-0.693 against
  0.808-0.925), consistent with §7.

🔑 **`alphaB` is the mechanism, as RH proposed, and it shows both effects at
once.** It is **lower with ECC at every stiffness** (0.0055 → 0.0016 at 0.02, a
factor of 3.4), which is what a real SNR gain does to a regularisation constant.
And it **rises 34× from `DKNTMN` 0.02 to 0.25** (0.0055 → 0.1852) — the
regularisation blowing up as the spline is stiffened, which is what makes the
stiff settings both more biased and more SNR-sensitive. The knot count is the
visible symptom; alphaB is the variable doing the work.

**Forward-looking:** ECC's usable water window tracks the shim,
ρ(FWHM, water 1/e) = **−0.91**. Water is usable to 390 ms below 0.030 ppm
against 92 ms above 0.060 — 17 % of the readout today, ~48 % at AC/DC-quality
linewidth. **ECC should work markedly better on AC/DC data**, which is a
prediction the project can test.

---

## 4. Average-then-fit is superior in our SNR realm

Measured against each estimator's **own** truth — fit-then-average estimates the
mean of ratios, average-then-fit the ratio of means, and they are the same
quantity only where the denominator is uniform. Glu, centre 5×5:

| heterogeneity | per-voxel S/N 24 / 9 / 4 | fit-then-average | average-then-fit |
|---|---|---|---|
| uniform | | +6.4 / +16.5 / +33.5 % | **+2.2 / +7.5 / +15.4 %** |
| ×1 (real GM/WM) | | +2.1 / +10.7 / +25.8 % | **−0.5 / +3.6 / +10.9 %** |
| ×2 | | −0.8 / +6.8 / +20.6 % | −2.7 / **+0.5 / +7.1 %** |

**At the SNR these studies run — 3-8 per voxel — average-then-fit wins at every
heterogeneity level tested, roughly halving the bias.** The competing cost is
real (summing voxels of differing composition gives the fit one lineshape that
matches no single voxel) but only overtakes the SNR benefit at per-voxel S/N
~25, which is out of regime.

🔑 **But not for a reason special to the estimator.** Binned by *achieved* S/N
the two lie on the same bias-vs-SNR curve (Glu +12.6 % vs +12.9 % at S/N 22;
+8.9 vs +10.6 at 33). The advantage is entirely **averaging moves you along that
curve**.

> 🔧 **The curve itself, post-Fermi-fix (arm 1, Glu, binned by achieved S/N).**
> This is the single most useful number in the study — everything else is a way
> of moving along it:
>
> | achieved S/N | 2-7 | 7-12 | 12-20 | 20-33 | 33-51 | 51-80 | 80-300 |
> |---|---|---|---|---|---|---|---|
> | Glu bias, Fermi | +60.0 % | +31.3 % | +18.9 % | +9.8 % | +5.6 % | +4.0 % | +0.9 % |
> | Glu bias, Fermi + ECC | +63.7 % | +34.9 % | +22.6 % | +11.1 % | +7.5 % | +5.6 % | +1.4 % |
> | **all conditions** | **+61.8 %** | **+33.2 %** | **+20.5 %** | **+10.5 %** | **+6.5 %** | **+4.8 %** | **+1.1 %** |
>
> **Bias is monotone in S/N and roughly halves per doubling** — +62 % at S/N 2-7
> down to +1 % above 80. The conclusion "bias is reduced at higher S/N, and S/N
> bought by ECC counts the same as S/N bought any other way" **survives the fix**:
> at matched achieved S/N the two conditions sit within 0.5-2 points of each
> other, against a 60-point range across the ladder. See §3 for the one part of
> that claim that did not survive — ECC's residual offset has a consistent sign. That makes it actionable rather than mysterious: any other route to
higher SNR buys the same reduction, and fit-then-average structurally cannot,
because averaging *after* the fit removes variance and not bias.

**The related result for study design** is the titration slope, and it is the
one with most bearing on the pilot's power. The Glu response is **linear** —
curvature ≤ 0.09 over the physiological range — **but the slope compresses at
low SNR**, and only for fit-then-average. Medians of 40 replicates, bootstrapped
95 % CIs, identical k-space per point:

| single-voxel S/N | fit-then-average | avg-then-fit, no ECC | avg-then-fit, +ECC |
|---|---|---|---|
| 2 | **0.858** [0.643, 1.065] | 0.963 | 0.963 |
| 4 | **0.934** [0.827, 1.040] | 0.986 | 0.981 |
| 10 | 0.954 [0.901, 1.042] | 0.979 | 0.989 |
| 22 | 0.978 [0.955, 1.003] | 0.979 | 0.969 |

**A true 10 % difference reads as 8.6 % for fit-then-average at S/N 2, against
9.6 % for either averaged estimator.** The intercept rises to compensate, so the
*value* stays roughly right while the *differences* shrink — the worse failure
for a comparative study, since an offset cancels in a group comparison and a
slope does not.

⚠️ **Three caveats, and they matter for how hard this can be pushed.** The CIs
overlap 1.0 at S/N 2 and 4, so the compression is carried by the **ordering
across four independent noise levels**, not by any single point. **ECC and
no-ECC are indistinguishable on slope** — ECC's benefit here is only its S/N
gain, so do not attribute a slope effect to it. And the effect is **milder than
the pre-fix record** (published 0.750 at S/N 7; now ~0.95 at S/N 10).

⚠️ **A published arm-2 run reported the slope moving the other way (1.149,
inflation).** It was sampling: at S/N 2 the fitted Glu is right-skewed, and that
run's 8 seeds land on the **maximum** of the n=8 subset means at every scale.
Over 40 replicates the slope is 0.903 ± 0.103 on means and **0.828 ± 0.012 on
medians**. Compression is right; use medians.

**Crosstalk is clean except Gln** (NAA −0.014, MYO +0.009, GPC +0.003 tCr/tCr),
which runs **−0.024 at S/N 110 worsening to −0.091 at S/N 3**. Glu+Gln tracks
Glu at ~1.00, so **Glx absorbs Glu↔Gln redistribution**.

⚠️ **But that does NOT make Glx the safer readout, and an earlier version of
this document said it did.** Redistribution is not the dominant error. Measured
on the 5×5 sum across a noise ladder:

| S/N | Glu slope | Glx slope | Glu bias | Gln bias | Glx bias |
|---|---|---|---|---|---|
| ≤12 | 0.840 | 0.803 | **+18.7 %** | +109.3 % | **+33.4 %** |
| 12-25 | 0.854 | 0.817 | +7.4 % | +100.9 % | +22.6 % |
| 25-45 | 0.898 | 0.872 | +6.0 % | +80.7 % | +18.2 % |
| 45-80 | 0.945 | 0.945 | +6.4 % | +51.3 % | +13.7 % |
| 80+ | 0.941 | 0.900 | −1.5 % | +5.1 % | −0.4 % |

**Glu is better than Glx on both slope and bias at every SNR.** The mechanism is
that the two errors **have the same sign and therefore add**: at the lowest bin
Glu's absolute error is 0.143 tCr and Gln's is 0.164, and Glx carries 0.305 —
their sum. Gln is unusable below S/N ~80, and Glx inherits that.

**So report Glu, not Glx**, unless the specific worry is Glu↔Gln
redistribution rather than accuracy.

---

## 5. Gates: which to drop, which to keep

On a uniform phantom every voxel has the same truth, so **gated minus ungated is
the gate alone** — a separation real data cannot make, since there the kept and
dropped voxels genuinely differ.

| gate | S/N 3 | S/N 6 | S/N 18 | verdict |
|---|---|---|---|---|
| metabolite %SD ≤ 30 | **+6.3 %** | +0.8 % | +0.1 % | **drop** |
| metabolite %SD ≤ 20 | **+16.4 %** | −1.3 % | +0.0 % | **drop** |
| denominator %SD ≤ 10 | −14.2 % | −4.7 % | +0.2 % | **keep** |
| S/N floor ≥ 8 | — | −6.1 % | −1.0 % | helps |

> 🔧 **Post-Fermi-fix re-run (2026-08-09), S/N 6 column only** — the rest of the
> table has not been re-measured, so read the columns above as the pre-fix
> record and this row as current:
>
> | gate | S/N 6, pre-fix | S/N 6, post-fix |
> |---|---|---|
> | metabolite %SD ≤ 30 | +0.8 % | **+5.1 %** |
> | metabolite %SD ≤ 20 | −1.3 % | **+7.6 %** |
> | denominator %SD ≤ 10 | −4.7 % | −4.4 % |
> | S/N floor ≥ 8 | −6.1 % | **+2.6 %** |
>
> **The two verdicts that carry are unchanged and now stronger**: the metabolite
> %SD gates push bias **up** (+5 to +8 points where they previously looked
> neutral at this S/N), and the denominator gate is stable at about −4.5 %.
>
> ❌ **The S/N floor's sign flipped, −6.1 % → +2.6 %, so "helps" is withdrawn.**
> Both runs are **n = 1 per cell**: one noise realisation, one gate setting. A
> sign flip of this size between two single draws means the cell-to-cell scatter
> is comparable to the effect, and neither number is evidence about the gate. It
> is not currently known whether the S/N floor helps or hurts. Reproducing this
> with replicates is an open item — do not quote either value.

**Drop the metabolite %SD gate.** `%SD = SD/value`, so a voxel that reads high
gets a low %SD and survives — the gate selects on the quantity being measured,
and it pushes bias **up**, the same direction as the fit's own error. At S/N 3 a
20 % limit adds 16.4 points on top of an already +43 % bias while keeping 9 % of
the grid. Already off by default.

**Drop the chemical-shift-displacement (PRESS-overlap) gate.** With the box's
own extent (100 voxels: 80 at full overlap, 20 at exactly 0.50) and **SNR
matched**, fringe voxels are **not more biased** — interior +10.2 % against
fringe +5.5 % at S/N 12-25, +3.9 % against +4.0 % at 25-45. The gate would
remove voxels no worse than the ones it keeps. Displacement itself is ≤ 3 points
in the interior and ≤ 6 at the fringe, and *negative*.

> ⚠️ **A premise correction.** Displacement is *not* null on a uniform phantom —
> **the box edge is itself a gradient**, so a fringe voxel's ratio moves even
> with identical content inside. Composition contrast does **not** add to it
> (fringe effect −3.50 → −2.69 → −2.37 points as contrast goes 0 → 1 → 2). The
> mechanism is geometric, and heterogeneity is not what a gate would protect
> against.

**Keep tissue fraction and grey/white.** Both are known before any fit and are
independent of the fitted value — the property that `%SD`, S/N, measured sigma
and FWHM all fail (they correlate −0.53 to −0.91, +0.10 to +0.45, +0.31 to
+0.72 and −0.45 to −0.71 with the ratio respectively). Aggregation weights are
tissue fraction, which is why the pipeline is safe by construction.

⚠️ **The denominator %SD gate should stay, but not for the reason previously
given.** It *helps* (Glu +25.5 % → +18.0 % at S/N 6) — but it is **not
selection-free**: a voxel with a low Cre+PCr %SD has a **high** fitted
denominator, so its ratio reads low. It is independent of the *metabolite*, not
of the *ratio*. It survives on being biased opposite to the fit, which is a
property of this fit's bias direction rather than a guarantee.

**Weighting dominates gating.** Inverse-variance weighting achieves a comparable
improvement (+44.0 % → +34.1 % at S/N 3) **without discarding anything**, where
gates keep only 12-31 % of the grid at that SNR. One trap: LCModel reports
**%SD, a relative uncertainty**, so `1/%SD²` is `value²` weighting and was the
only scheme that made accuracy *worse* (+4.1 points). Use the absolute
`ratio × %SD/100`. Verified the pipeline is safe here: `weighted_se` is the
empirical SD of ratio values over √N (absolute), and `compare.py` converts the
regional CRLB explicitly before the quadrature sum.

---

## 6. Spatial phase gradient effects

**Re-run at ×2 and ×4** after the calibration problem below was found, so the
simulated blocks now bracket the observed linewidth:

| map | FWHM min | median | max | spread | knots |
|---|---|---|---|---|---|
| **in vivo** | 0.033 | **0.048** | 0.076 | 0.043 | 34 |
| ×0 (flat control) | 0.010 | 0.010 | 0.019 | 0.009 | 94 |
| **×2** | 0.038 | **0.043** | 0.067 | 0.029 | 36 |
| **×4** | 0.076 | **0.096** | 0.129 | 0.053 | 17 |

> 🔧 **Post-Fermi-fix re-run, 2026-08-09.** With the phantom's filter no longer
> destroying the signal the simulated lines come out **much broader**, and the
> scales no longer mean what the table says:
>
> | map | FWHM min | median | max | knots | rho(dispersion, bias) |
> |---|---|---|---|---|---|
> | **×2** | 0.057 | **0.076** | 0.115 | 20 | **−0.03** (p 0.93) |
> | **×4** | — | **0.158** | — | 11 | **−0.85** |
> | in vivo | 0.033 | **0.048** | 0.076 | 34 | — |
>
> ⚠️ **`DEFAULT_MAP_SCALES = (0, 2, 4)` is now stale.** ×2's median 0.076 is
> in vivo's *maximum*, and ×4 at 0.158 is more than three times in vivo. The
> in vivo-matching scale is now **below ×1**. Every arm-3 result should be read
> as a bound measured well beyond the real condition, not as a match to it.

✅ **At the in vivo-matching ×2 the disqualifying test passes.**
rho(local dispersion, summed bias) = **−0.03 (p 0.93)** and **−0.07 (p 0.86)**,
low- vs high-dispersion thirds 0.815/1.074 and 1.261/1.294 — against a
flat-field control whose own between-block spread is **0.283 and 0.723**. The
shim contrast does not rise above that noise, so the effect is bounded rather
than merely unmeasured.

❌ **THE ×4 HINT IS WITHDRAWN — 2026-08-08.** It was reported here as rho
**+0.47 (p 0.21)** with low-to-high thirds **1.393 → 1.971 (+41 %)**, and called
"the first consistent one". Re-run under the corrected `acquired_field_stats`
sampling (and taper 0.06 — two changes, so neither can be blamed alone):

| map | rho | p | low → high thirds |
|---|---|---|---|
| ×2 | **−0.37** | 0.33 | +1.3 % → −3.9 % |
| ×4 | **+0.22** | 0.58 | −7.8 % → −6.2 % |

The correlation fell to +0.22 and the thirds are flat. It was n = 9 and never
significant; it is now unsupported from two directions — and the post-fix re-run
puts it at **−0.85**, the *opposite* sign. A statistic that lands at +0.47, then
+0.22, then −0.85 across three processing revisions of the same n = 9 blocks is
measuring the processing, not the shim.

⚠️ **The ×2 arm no longer matches in vivo — it OVERSHOOTS.** Under the corrected
sampling the blocks run FWHM 0.043 / **0.057** / 0.096 against in vivo's
0.033 / **0.048** / 0.076, at 27 knots against 34, and post-fix they run
0.057 / **0.076** / 0.115 at 20 knots — a factor of 1.6 on the median. The
in vivo-matching scale is **below ×1**, so the ×2 row is a conservative bound:
the real condition is substantially milder than what was tested.

**What survives is the plain null, and that is what the AC/DC comparison needed.**
The disqualifying test passes at a scale harsher than reality. There is no
evidence the effect becomes real at twice the residual — that claim was here and
has been removed.

**This is what the AC/DC comparison needed**, with the bound stated properly: a
group difference in Glu cannot be manufactured by a difference in shim quality
**at the residual amplitudes these studies carry**.

The two field statistics do different jobs and must not be conflated: the
**within**-voxel spread (0.73-3.87 Hz, median 1.83) broadens each line —
spatially varying T2\*; the **between**-voxel spread (SD 2.27 Hz by the phase
map, 2.21 Hz by ECC's own linear term) dephases any sum over voxels. One costs
linewidth, the other coherence.

⚠️ **Two limits.** With n = 9 blocks the power is limited, so this bounds rather
than excludes — the ×4 hint in particular would need more blocks or more
replicates to settle. And the ×0/×0.5/×1/×2 amplitude sweep is **knot-confounded**
(knots 62-100 / 48-84 / 25-35) and is not separable, because scaling the map
changes linewidth which moves the knots — holding them fixed would undo the
manipulation. The result above rests on the *within*-scale block comparison,
which is unaffected. Separately, a 3×3 block is 15 mm against a 10 mm acquired
voxel — 1.5 voxels across — so the per-block readout is barely resolved.

---

## 6b. What an AC/DC shim improvement actually buys

> 🔧 **Provenance: this section has NOT been re-measured since the Fermi fix.**
> Its numbers are the pre-fix phantom, so treat the *magnitudes* as provisional.
> The structure of the argument — that a shim improvement moves linewidth, S/N
> and coherence together, and that the Glu benefit rides on S/N — is unaffected,
> because it rests on the shape of the bias-vs-S/N curve in §4, which survived
> the fix. Re-running §6b is an open item.

**A shim improvement is not a move along one axis.** Narrowing the line
concentrates the same signal energy into fewer points, so the peak rises against
unchanged noise — SNR and linewidth improve **together**, and the realisable
path is a diagonal across arm 1's grid rather than a step along either edge.
Measured at fixed k-space noise, so this is the shim acting alone:

| linewidth | S/N (fixed noise) | Glu bias |
|---|---|---|
| 0.09 ppm | 13 | **+16.5 %** |
| 0.07 | 17 | +8.8 % |
| 0.06 | 22 | +8.6 % |
| 0.05 | 31 | +6.6 % |
| 0.04 | 43 | −4.9 % |
| 0.03 | 56 | −9.0 % |
| 0.02 | 76 | −5.2 % |

**0.09 → 0.05 ppm is ×2.70 in SNR, 0.05 → 0.03 another ×2.33, and 0.09 → 0.02
is ×6.5 overall** (5.5-7.0× across noise levels). So every result in this
document that depends on SNR is also a result about shim quality:

- **Glu (§4)** — bias falls from +16.5 % to +6.6 % on a 0.09 → 0.05 improvement,
  purely from shim, and crosses zero near 0.04 ppm.

  ⚠️ **Do not read that crossing as a property of Glu.** Glu's bias is set by
  what it trades against, i.e. the non-metabolite background, and **this sweep
  changes the background fraction at the same time**: the composite is not
  narrowed with the metabolites (MM/Lip width is chemical-shift dispersion plus
  T2, not shim), so it runs **0.50 of peak at 0.09 ppm down to 0.24 at 0.02**.
  Part of the trend along the diagonal is therefore the background share
  falling, not the shim. The crossing point is specific to this composite and
  would move with a different MM/baseline; only the *direction* — narrower and
  higher-SNR reduces the positive bias — is safe to carry over.
- **Arm 2's slope compression** — the 0.75 slope at S/N 7 is a 0.09 ppm voxel's
  problem; at 0.05 the same voxel sits near S/N 31 where the slope is ~0.98.
  **A shim improvement recovers group-difference sensitivity directly.**
- **MYO (§4)** improves through the *other* mechanism, since its bias tracks
  linewidth rather than SNR. So the two dominant metabolites are helped by the
  two halves of the same change.
- **ECC (§3)** — the usable water window tracks the shim at rho = −0.91, so a
  narrower line both raises SNR *and* lengthens the interval ECC measures rather
  than extrapolates.
- **Arm 3 (§6)** — reducing the residual reduces inter-voxel dispersion as well,
  moving away from the ×4 condition where the shim-vs-bias hint appears.

⚠️ **The 90-100 knots at 0.02 ppm are an LCModel FWHM error, and they do risk
overfitting.** Comparing the *true* linewidth — measured on the noiseless NAA
line — against LCModel's report:

| target | TRUE FWHM | LCModel | under-report | knots obs | pred from TRUE | pred from LCM |
|---|---|---|---|---|---|---|
| **0.02** | 0.0205 | **0.0100** | **−51 %** | **100** | **79** | 162 |
| 0.03 | 0.0307 | 0.0190 | −38 % | 72 | 53 | 85 |
| 0.04 | 0.0402 | 0.0330 | −18 % | 49 | 40 | 49 |
| 0.05 | 0.0501 | 0.0430 | −14 % | 37 | 32 | 38 |
| 0.06 | 0.0600 | 0.0570 | −5 % | 30 | 27 | 28 |
| 0.09 | 0.0901 | 0.0760 | −16 % | 19 | 18 | 21 |

**LCModel under-reports by a median 18 %, and by 38-51 % at the narrow end**
where its reported value appears to floor near 0.010. **The knot count follows
LCModel's own estimate, not the true linewidth** — knots/pred(LCM) = 0.92
against knots/pred(TRUE) = 1.15. So at 0.02 ppm the true linewidth warrants
**79 knots, the ceiling the fit range allows**, and the spline is handed 100.

**That is not a phantom artefact — it is how LCModel sets its own knot
spacing.** But raising `DKNTMN` to guard it was tested and **does not work**,
which is worth knowing before anyone tries it. Run at true linewidths 0.0205 /
0.0307 / 0.0501 ppm, three noise levels each:

| true FWHM | true-FWHM ceiling | knots at `DKNTMN` 0.02 / 0.03 / 0.05 |
|---|---|---|
| 0.0205 | 79 | **100 / 100 / 87** |
| 0.0307 | 53 | **100 / 100 / 87** |
| 0.0501 | 32 | 67 / 67 / 67 |

- **`DKNTMN` 0.03 does not bind at all** — identical knot counts to 0.02
  everywhere. Max knots is `range/DKNTMN` = 4.2/0.03 = **140**, above the ~100
  actually used, so the setting never engages.
- **It still costs.** `alphaB` rises even where the knot count is unchanged
  (0.0137 → 0.0461 at 0.0205 ppm, S/N 22 — a factor of 3.4), and the §7
  SNR-immunity span worsens at **every** linewidth: 4.1 → 8.7 → 11.4 at
  0.0205 ppm, 13.1 → 14.6 → 17.5 at 0.0307, 3.5 → 3.8 → 7.1 at 0.0501.
- **Even 0.05, which does bind, does not reach the ceiling** (87 against 79 and
  53) and its bias is worse. Reaching 53 at 0.0307 ppm would need `DKNTMN` 0.079.

🔑 **The decisive point: the extra knots are not causing measurable harm.** At
every linewidth `DKNTMN` 0.02 — with its 100 knots — gives the **lowest** summed
bias (0.246 against 0.252 and 0.371 at the highest SNR, 0.0205 ppm). Restricting
the spline makes accuracy worse, not better.

**Because knot count is an upper bound on flexibility, not the flexibility
itself — `alphaB` is.** LCModel regularises the spline, so having 100 knots
available does not mean it uses them to overfit; the regularisation decides. That
is the same variable §3 identified behind the ECC knot shift, and it is why
every stiffening experiment in this study has come out worse.

**So: keep `DKNTMN` 0.02, including at AC/DC resolution.** The over-reported
knot count is a symptom worth monitoring, not a fault worth correcting, and the
available lever makes it worse.

**Re-run against a second background to close the "one composite" caveat.**
Summed bias, measured composite vs the creatine study's 25 Hz Gaussian:

| linewidth | background | `DKNTMN` 0.02 | 0.03 | 0.05 |
|---|---|---|---|---|
| 0.02 | measured | **0.385** | 0.435 | 0.489 |
| 0.02 | gauss @3.85 | **0.326** | 0.337 | 0.387 |
| 0.05 | measured | **0.952** | 0.983 | 1.094 |
| 0.05 | gauss @3.85 | **0.914** | 0.930 | 1.226 |

**0.02 wins in all four**, so the conclusion is not an artefact of the
composite. Two things the swap adds:

- **`alphaB` is ~10× lower on the simple background** (0.0004 against 0.0047 at
  0.02 ppm), which is the mechanism made visible: the regularisation tracks how
  hard the background is to fit, and a single Gaussian is easy. It is also why
  the knot count is identical (100) while the *effective* flexibility is not —
  the point that knots are a bound and `alphaB` is the variable.
- ⚠️ **One exception.** At the Gaussian background and 0.02 ppm the §7
  SNR-immunity span slightly favours `DKNTMN` 0.05 (0.5 against 1.7 at 0.02) —
  but all three spans are ≤ 1.7 there, so it is inside the noise, and summed
  bias still picks 0.02.

---

## 6c. Regional T2\* from iron — the risk, scaled down

RH: T2\* varies across the basal ganglia with iron, will be measured
independently, and **Glu and iron are reported to correlate**. The direction is
the worrying part — more iron → shorter T2\* → broader line → §4 says broader
means *higher* apparent Glu, i.e. **the artefact would share its sign with the
biology**. That much stands.

⚠️ **An earlier version of this section put numbers on it that were wrong in two
ways, and the corrected estimate is much smaller.**

**First, those were water T2\* values.** RH: *"the delta T2\* from water will
not impact metabolite T2\* as dramatically."* Correct, and the phantom's own
numbers show it: the within-voxel **field-map** SD of 2.22 Hz predicts a
metabolite FWHM of **0.0483 ppm against an observed 0.048** — while water T2\*
of 45 ms would imply 0.0553. **Metabolites track the field map, not water
T2\***, because water additionally samples the microscopic susceptibility
gradients around ferritin that metabolites, being intracellular and far more
slowly diffusing, largely do not. A water-T2\*-derived table therefore
over-states the metabolite effect, and the 6.7 and 14.1 point shifts previously
quoted for pallidum should be disregarded.

**Second, the slope those numbers used is contradicted by direct measurement.**
Arm 3 at ×2 spanned block dispersion **2.94-7.05 Hz**; at the §6b slope of
244 points/ppm that predicts **+18.5 points** of Glu across blocks. **Arm 3
measured rho = −0.03, p = 0.93 — nothing.** The direct experiment holds the
truth constant and is the more trustworthy of the two, so the slope is inflated,
as the background-share caveat already suspected.

**Where that leaves it.** Arm 3 *does* cover the part of iron's effect that
appears in the field map — which, by the agreement above, is the part
metabolites actually experience — and finds no trend at the observed
dispersions. What arm 3 cannot see is field structure **below the map's
resolution**, and that is precisely the component that is weaker for
metabolites than for water. So the residual risk is real but second-order, not
the several-points effect first claimed.

**Still worth running once the independent T2\* measurement exists**, because
it is cheap and it is the one confound aligned with the biology: feed the
measured **metabolite** T2\* — not water — into `extra_gaussian_hz` with **Glu
held constant everywhere**, and read off whatever apparent Glu-iron correlation
the method manufactures. The durable number to compare against is
**≲1.9 bias-points per Hz of metabolite linewidth**, itself an upper bound.

---

## 7. `DKNTMN` 0.02 is optimal against noise-dependent bias

**Confirms the single-voxel finding.** Single-voxel spectra at 0.05 ppm refitted
at six stiffnesses, so the only variable is the baseline parameterisation.
Signed total metabolite bias, `(Σ measured − Σ truth)/Σ truth`:

| `DKNTMN` | knots | S/N ≤5 | 5-9 | 9-15 | 25-45 | 45+ | **span** |
|---|---|---|---|---|---|---|---|
| **0.02** | 38 | **+5.4** | **−1.1** | **−1.8** | **−1.7** | **−1.2** | **7.2** |
| 0.05 | 38 | +20.4 | +16.6 | +13.3 | +4.0 | −0.9 | 21.3 |
| 0.10 | 38 | +26.9 | +21.6 | +14.4 | +4.9 | −0.8 | 27.7 |
| 0.15 | 31 | +27.9 | +22.6 | +15.5 | +6.5 | −0.2 | 28.1 |
| 0.25 | 20 | +28.2 | +23.4 | +17.9 | +8.9 | +1.1 | 27.1 |
| 0.50 | 11 | +24.3 | +21.2 | +17.9 | +12.1 | +7.5 | 16.8 |

**At 0.02 the total metabolite bias is essentially flat in SNR — a 7.2-point
span against 21-28 for every stiffer setting, about 4× more immune.** That
reproduces **Figure 7** of the creatine study, and it is a property of 0.02
specifically rather than of LCModel. The accuracy readout agrees independently:
Σ|bias| is lowest at 0.02 in *every* SNR bin (2.367 / 1.759 / 1.257 / 0.813 /
0.490 in tCr units, against 2.8 / 2.2 / 1.8 / 1.4 / 1.2 at 0.25) — that is
**Figure S3**.

🔑 **The mechanism runs opposite to the intuition that a flexible spline steals
signal.** Bias at stiff settings is **positive** and grows as SNR falls: a
spline that cannot follow the baseline leaves the **metabolites** to absorb it,
and how much they absorb depends on the noise. At 0.02 the spline takes the
baseline properly and the metabolites are left alone. This is consistent with
Figure S2's conclusion that high `dknmtn` values are not recommended absent a
near-ideal non-metabolite background in the basis.

**`DKNTMN` 0.02 is therefore load-bearing for every SNR-dependence result in
this study, not a formatting detail.** All the arm-1 and arm-2 curves above are
at 0.02; at any stiffer setting they would carry an extra 20-28 points of
SNR-driven total bias on top of what they report.

---

## Open questions from review, not yet answered

These came out of RH's read and each needs a measurement rather than an
argument. The scratchpad from the original runs has been cleared, so all of
them need a re-run via `mrsi-bias`.

1. **Is the narrow arm out of range?** LCModel's own knot rule is a minimum
   spacing of **2.6 × FWHM**, so over the 4.2 ppm fit range the count is capped
   near `4.2/(2.6 × FWHM)` — **80 knots at FWHM 0.0202 ppm**. The 0.02 ppm arm
   reported FWHM ~0.017 and **90-100 knots**, i.e. above that ceiling and below
   the in vivo minimum of 0.019. The rule is not violated — 4.2/(2.6×0.017) = 95
   against 90-100 observed — but **the 0.02 arm is simulating a linewidth the
   study never sees**, and should probably be dropped or relabelled. Needs: the
   phantom's per-voxel FWHM distribution against the in vivo 81 (0.019-0.096,
   median 0.048).
2. ✅ **`alphaB`, not a noisy phase — ANSWERED, RH was right.** See §3: alphaB
   falls 40× from S/N 6 to 51 and ECC lowers it; the knot shift is secondary and
   zero on the single voxel; the "+39 % worse" came from an eddy-free phantom
   and is withdrawn. §3's "residual structure the spline must follow"
   explanation was wrong.
3. ✅ **The water floor does not matter — ANSWERED.** Sweeping
   `DEFAULT_WATER_FLOOR` from 0.002 to 0.40 changes the recovered 5×5 peak by
   **0.3 %**, and 0.40 — which uses **zero** measured samples, hold = 0 ms —
   gives the same answer as 0.002, which uses 31 % of the readout. The
   correction is dominated by the **linear extrapolation**, which is well
   determined from even a short window. RH's "smooth extrapolation once water
   signal dies" is right and the threshold is not a sensitive parameter.
4. ✅ **ECC's SNR gain behaves like a real one — ANSWERED, and it survived the
   Fermi fix, with one clause corrected.** Matched on *achieved* S/N the Glu
   slopes agree within 0.03 (≤12: 0.852 vs 0.828; 12-25: 0.854 vs 0.853; 25-45:
   0.885 vs 0.912; 45-80: 0.943 vs 0.949). At fixed noise ECC buys real
   improvement — sigma 4e-3 takes S/N 30 → 39 and slope 0.885 → 0.930.
   **ECC-derived SNR counts.** Post-fix the matched-S/N agreement holds to
   0.5-2 bias points against a 60-point ladder (§4) — but "**no consistent
   direction**" was part of the original wording and is **withdrawn**: ECC sits
   higher in all seven bins. The size of the residual is what makes this a
   qualified yes, not its sign.
5. ✅ **There is no such SNR — Glu beats Glx everywhere. ANSWERED, and it
   corrects a claim in §4.** See the table below.
6. ⚠️ **No — arm 3's map scaling is mis-calibrated. ANSWERED, and it changes
   which arm to read.** Per-block LCModel FWHM:

   | source | min | median | max | spread | knots |
   |---|---|---|---|---|---|
   | **in vivo** | 0.0330 | **0.0480** | 0.0760 | 0.0430 | 34 |
   | phantom ×0 | 0.0100 | 0.0100 | 0.0140 | 0.0040 | 94 |
   | phantom ×0.5 | 0.0100 | 0.0140 | 0.0190 | 0.0090 | 100 |
   | phantom ×1.0 | 0.0190 | 0.0240 | 0.0330 | 0.0140 | 77 |
   | **phantom ×2.0** | 0.0380 | **0.0430** | 0.0570 | 0.0190 | 35 |

   **The "as acquired" ×1 arm runs at half the observed linewidth; ×2 is the
   condition that matches** (median 0.043 vs 0.048, knots 35 vs 34). The cause
   is known and was flagged in the plan's linewidth budget: `extra_gaussian_hz`
   is built from the phase map's *within-voxel* SD alone, which is
   finer-resolution and smoothed relative to true dephasing — the budget already
   predicted 5.11 Hz against an observed 6.13 Hz, and ~2× is the correction that
   closes it.

   **The disqualifying test survives**, because ×2 was run and is also null
   (rho +0.23, p 0.55; −0.07, p 0.86) — but it should be reported as resting on
   the **×2** arm, not ×1, and ×0/×0.5 should be dropped as unphysical (their
   94-100 knots are above the 2.6 × FWHM ceiling for the same reason).

   ⚠️ **Even at ×2 the block-to-block spread is under-represented** — 0.019 ppm
   against the observed 0.043 — so the test has roughly half the linewidth
   contrast the real slab offers, which weakens it further.

---

## 8. The truth is truncated, and what that costs

Found 2026-08-08 from an observation of RH's: every simulated panel carries a
visible noise spike at both ends of the spectrum.

**Cause.** The `.COORD` the ground truth is built from covers only the fitted
range, 4.30 to 0.097 ppm, and at those limits the non-metabolite baseline is
still **11-15 % of the fit peak**. Interpolating it into a full-bandwidth
spectrum and zeroing beyond is a step of that size. Because the Hilbert
transform is non-local the ringing is not confined to the edge. Measured as the
residual excursion at the outermost points, in units of the mid-band noise sd:
**simulated 4.8-19.1 against real data's 1.1-1.8.**

**There are two independent truncations**, and each contributes about half:

| metabolites | background | edge/sd |
|---|---|---|
| `.COORD` | `.COORD` composite | **19.1** |
| `.COORD` | 25 Hz Gaussian | 11.8 |
| basis | `.COORD` composite | 10.0 |
| **basis** | **25 Hz Gaussian** | **2.9** |

The basis route was already fixing the metabolite half. ⟹ **The creatine study's
25 Hz Gaussian background is the numerically cleanest construction here, not
merely an adversarial tCr test** — the `DKNTMN` results validated on it (§7) are
the least contaminated in the corpus.

**Every fix applied inside the fitted window costs ~11 points of absolute Glu.**
Noiseless null, so these are exact:

| fix | edge/sd | Glu | Gln | GPC | Cre |
|---|---|---|---|---|---|
| none | 19.1 | +5.2 % | +42.4 % | +0.6 % | −10.3 % |
| endpoint DC subtraction | 9.5 | +9.7 % | +43.1 % | +1.6 % | −10.8 % |
| in-window taper 0.06 | 7.0 | +8.6 % | +37.1 % | +1.6 % | −15.2 % |
| endpoint linear | **0.2** | **+16.6 %** | +49.1 % | +2.7 % | −9.4 % |
| out-of-band roll-off | **0.2** | **+16.6 %** | +49.1 % | +2.7 % | −9.2 % |

The last two are bit-identical — the same fix expressed two ways. The artefact
and the metabolite partition are **coupled monotonically**: the more completely
the edge is fixed, the more the metabolites move. ⚠️ Tapers narrower than about
0.03 ppm make it **worse** (0.015 gives 31.0σ against 0.0's 19.1) — a narrow
ramp is itself a sharp feature.

### ✅ The fix: `truth.analytic_composite()`

RH's proposal, and the only approach that addresses the cause. Fit the measured
composite with **10 Gaussians** — 0.64 % rms / 1.79 % max of its peak — which
**decay on their own** (2×10⁻⁵ of peak 2 ppm outside the window), so the
background is evaluated over the whole acquired band and never truncated:

| composite | edge/sd | Glu | Gln | NAA | MYO | GPC |
|---|---|---|---|---|---|---|
| measured (truncated) | 10.0 | −0.0 % | +65.0 % | −5.4 % | −11.1 % | +3.2 % |
| **analytic (full band)** | **3.0** | +1.0 % | **−26.1 %** | **+2.2 %** | **−1.5 %** | −3.0 % |

The first construction in which the well-conditioned metabolites all land inside
±3 % at once. Part of what had been attributed to Gln's conditioning was the
truncation feeding it. Two guards refuse a fit that does not match the measured
composite to 3 % of peak, or that still carries 5 % of peak 2 ppm outside.
Reach it with `--analytic-composite`.

### ✅ But the published numbers survive

**Arm 1 was re-run on the analytic composite and compared three ways.** The
expectation was that absolute bias would shift, following the null. It did not:
analytic-minus-published deltas are Glu −1.4…−2.7, NAA +0.1…+1.1, MYO −0.8…−4.7,
GPC −0.2…−2.1 points, with Σ|bias| median 0.906 → 0.861.

🔑 **The null is one linewidth, noiseless, one voxel. Arm 1 pools seven
linewidths with noise — and MYO's bias is a function of linewidth almost alone,
Glu's of S/N almost alone. Both swamp the construction offset.** So the
truncation is real, is large in a noiseless null, and is **second-order at
realistic SNR**. Nothing in §§2-7 needs restating.

One place it does help: the 0.09 ppm **knot-branch pathology**. The 5×5/voxel
bias ratio there is 0.75 untapered, **1.19 at taper 0.06** (the sum apparently
losing to the voxel — actually a bistable 19-vs-20-knot split), and **0.65** on
the analytic composite, which avoids the split. Operating linewidths 0.04-0.06
are stable across all three constructions.

⚠️ **Residual 3.0σ is not zero.** That is the basis file's own 10 kHz → 5 kHz
bandwidth cut, a third truncation, ≤1.1 % of peak on Glu and unaddressed.

---

## What this study does not establish

- **Validation of the in vivo numbers.** The phantom measures absolute bias
  against a *defined* truth, so absolute accuracy is in scope (see the framing
  note above and §7). What it cannot do is confirm that the in vivo fit those
  numbers came from was itself unbiased — the 38 % swing in real Glu/tCr between
  `DKNTMN` 0.02 and 0.25 is evidence that it was not.
- **PCr/Cre.** Out of reach and marked do-not-read: the phantom's split comes
  from a `.COORD` fit at 0.048 ppm where it is not identifiable, so it puts in an
  arbitrary split and measures that it does not come back. Ruled out by
  measurement as explanations: the MM30 prior, linewidth, and the shift priors.
  No conflict with the creatine study, which establishes the split with a
  single-voxel acquisition and its own basis.
- **A net ECC verdict on bias**, for the reasons in §3.
- **The Fermi choice beyond the PSF metrics**, for the sampling reason in §2.
- **Whether the S/N-floor gate helps or hurts** (§5). It measured −6.1 % before
  the Fermi fix and +2.6 % after, both at n = 1 per cell. Two single draws that
  disagree in sign settle nothing; it needs replicates.
- **Any low-S/N magnitude to better than a few points.** Every arm's default is
  `replicates=8`, which is inadequate below S/N ~10 (see the state box), so the
  *orderings* here are firmer than the *values*. Where a number matters, re-run
  with 40 replicates and read the median — that is what §4's titration does, and
  it is the only place in this document with a bootstrapped interval.
