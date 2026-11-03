# Single-voxel spectroscopy (`mrsi-svs`)

Single-voxel series arrive in the **same exam** as the MRSI — Flywheel delivers
them as extra `<exam>_<series>_*pfile.7` directories beside the T1, the phase map
and the MRSI P-file. They share the PSD, TE, TR and spectral width, and therefore
the basis, so they are part of this pipeline rather than a program of their own.
One study, one segmentation, one output root, one LCModel control file.

```bash
uv run mrsi-svs --data-dir ~/Desktop/MRS_data/testcsi_test --out-dir ~/out
```

Discovery is by acquisition matrix, not by naming: a P-file with `matrix == (1,1)`
is a voxel, the 16×16 one in the same folder is the MRSI and is skipped.

## What the recon does, and why

```
per coil:   de-cycle and average the water frames -> W_c
combine:    weight and phase from W_c, applied to every frame  (frames kept)
ECC:        per frame, from THAT FRAME's own residual water
average:    the corrected frames
PWS:        subtract a scaled pure-water signal built as W - S
```

**The water reference is phase-cycled**, and it is four pairs rather than one
block (RH, from the SAGE display; confirmed against the file):

| frames | what | phase at t=0 | \|t=0\| |
|---|---|---|---|
| 1–2 | metabolite phase, Tx at water | **+90°** | 4.05e6 |
| 3–4 | inversion of 1–2 | −104° | **4.93e6** |
| 5–6 | reference at Rx Tx | **+92°** | 4.00e6 |
| 7–8 | inversion of 5–6 | −104° | **4.85e6** |

The suppressed averages sit at **+94°**, so the non-inverted pairs are the ones
at metabolite phase. The inverted frames are ~22 % *larger*, so they are not
simply −1× the others — there is an additive term the ± pair exists to cancel.
⚠️ **Cancelling it explicitly was tried and changes nothing measurable here**:
`(mean(non-inverted) − mean(inverted))/2` moves the reference by under 1 % on
every coil and leaves peak-to-off-resonance at 76–77 either way. `water_groups()`
exposes the pairs for an acquisition where that term is larger.

Averaging the 8 as acquired gives coherence **0.149**. That does not merely
weaken the reference — it randomises it, and since the reference supplies every
channel's phase and weight, the *metabolite* combination collapses with it. The
first working version produced a spectrum with no NAA at all, only residual
water. `coherence()` reports this: ~0.15 means cycling, ~0.94 means drift.

**ECC is per frame, from each frame's own residual water.** The protocol leaves
1–5 % water *by design*, so every average carries a strong internal reference,
and correcting each separately removes frame-to-frame phase drift as well.

**Pure water subtraction** implements Figure 1 of *Utility of Residual Water in
Proton MR Spectroscopy* (ISMRM 2213):

```
pure = W - S            water reference minus suppressed spectrum
S'   = S - beta * pure  scaled, to leave a chosen residual
```

`W - S` is **water only**, because both signals carry the same metabolites and
they cancel in the difference. That is what removes the baseline artifacts which
*scale with the water resonance* — something a metabolite-blind filter such as
HLSVD cannot do, having no way to know which baseline belongs to water.

🔑 **The default target is ZERO, because this output is for the fit.** RH,
2026-08-14: *"PWS should be run just prior to fitting. Residual water does not
need to be retained at this point. Residual water only adds a bit of work to
LCModel's spline."*

"Residual water by design" is a statement about the **acquisition** — leave 1–5 %
so the water *exists* to be measured, since it carries voxel temperature (its
shift against NAA) and, through its line shape, deoxy-Hb. It says nothing about
what the fit should see. Both uses are served: `SVSResult.fid` has the water
removed, and **`SVSResult.fid_before_pws` retains it** for those measurements.
`--target-residual` keeps some if wanted.

Measured on the example study: 1.90 % → **0.03 %** and 2.78 % → **0.22 %** — not
exactly zero, because `residual_fraction` low-passes a reference that also holds
metabolites and so carries ~1–2 % relative leakage. The effect on the fits is
small: caudate FWHM 0.186 → 0.172, NAA 0.683 → 0.715, and the three failures
persist.

### 🔑 The lineshape ratio — is the residual a valid eddy-current proxy?

**This is what residual water is for.** RH, 2026-08-14: *"residual water as an
eddy current proxy is what remains important"* — PWS is artifact suppression
rather than perfect removal, the MRSI works fine with the residual it keeps, and
recent gradient systems need the correction less and less. The ECC role is the
one that endures.

ECC assumes the residual water **shares the metabolites' field environment**.
`SVSResult.lineshape_ratio` tests that: residual FWHM ÷ reference FWHM on the
**pre-subtraction** spectrum. A residual with a different linewidth from the bulk
water is, by construction, reporting a different field — so it cannot describe
the metabolites' phase. (It also happens to be the assumption PWS rests on, but
that is now the secondary use.)

| | reference FWHM | residual FWHM | ratio | water half-decay |
|---|---|---|---|---|
| svs8 (clean) | 0.1528 | 0.1528 | **1.00** | 44.8 → 41.6 ms |
| svs9 (caudate) | 0.1719 | **0.3534** | **2.06** | 39.4 → **20.0 ms** |

Window-independent (3.9–5.5 and 4.3–5.1 agree to the digit) and corroborated in
the time domain. **At caudate the residual is a different signal from the
reference**, at exactly the voxel whose fit fails. The residual is *broader*, so
suppression stripped the narrow long-T2 component — CSF — while the reference
kept it. The CLI warns above `PWS_LINESHAPE_WARN` (1.25).

⚠️ **Prefer this to the CSF fraction.** CSF fraction is a proxy and a poor one:
`UR3x3` is 36 % CSF and fits all five metabolites. This measures the failure.

### 🔑 The re-shimmed pair (series 11/12) — and why it is not the clean test it looks

testcsi53 carries **four** single-voxel series: 8 and 9 under the MRSI's shim,
then 11 and 12 at the same two prescriptions after re-shimming. Series 11 is the
caudate voxel with **identical composition to series 9** — caud 44 %, 12.1 % CSF.

| caudate | svs9 | svs11 |
|---|---|---|
| lineshape ratio | **2.06** | **1.11** |
| LCModel FWHM | 0.172 | **0.086** |
| GPC+Pch | fail (999 %SD) | **0.248 @ 14** |
| MYO | fail (999 %SD) | **0.659 @ 29** |
| Gln | fail (999 %SD) | 0.226 @ 75 |

**Three metabolites go from total failure to fitted at the same CSF fraction**,
which is an independent third refutation of the CSF explanation. The
`lineshape_ratio` moved 2.06 → 1.11, i.e. the metric introduced to predict this
did predict it. The centre voxel, which had nothing to fix, got marginally
*worse* (svs8 → svs12: FWHM 0.067 → 0.076).

> ⚠️ **What changed is NOT established, and an earlier version of this note said
> it was.** It claimed only 1st-order shims were re-optimised, and concluded the
> off-resonance water must therefore be local rather than remote. The data do not
> support that:
>
> * series 4 is **`GE HOSpatch FOV28`**, 128×128 at 3.29 mm;
> * series 10, acquired 52 minutes later and immediately before series 11, is
>   **`GE HOS FOV28`**, 64×64 at **6.59 mm**.
>
> A different shim *routine*, at half the resolution in every dimension. RH's
> reading: series 10 probably ran **before the HOS patch, over the single-voxel
> mask** — a shim-optimisation input, not a verification, and too coarse to be
> useful as a field map either way.
>
> ⟹ **There is no map of the field under which series 11 and 12 were acquired.**
> The svs9-vs-svs11 improvement cannot be attributed to any particular shim
> order. Pending the operator's confirmation, treat it as "re-shimmed, details
> unknown".

#### Shim is a confound in the existing comparison too

The MRSI shims over its **slab**; a single voxel shims over the **voxel**. So
SVS-vs-MRSI has never been a shim-matched comparison, and the re-shimmed pair
shows the effect is large enough to matter. Add it to the limits.

#### ⚠️ Requirements for the proposed SVS-vs-SPF run

The appeal of that experiment is that it varies **exactly one thing**. Shim will
destroy that unless it is controlled:

1. **Acquire both arms under one shim**, on one prescription, without
   re-shimming between them. If the shim is to be studied, give it its own arm
   rather than letting it ride along.
2. **Record the shim mask** — voxel or slab — for every acquisition. It differs
   between SVS and MRSI by construction.
3. **Acquire a verification field map after any re-shim**, at the `HOSpatch`
   resolution (3.29 mm), not the 6.59 mm mapping resolution. Without it the
   field the data were taken under is unknown, which is where this pair ended up.
4. Keep the **duplicates** for a noise floor, as already planned.

> ### 📋 Protocol proposal (RH, 2026-08-14)
> CHESS flip angles are chosen to include CSF, giving a relatively T1-insensitive
> residual; the sLASER default moved to VAPOR, and whether this study switched
> back is **being checked** — the header names the PSD (`PROBE-sL3` /
> `presscsi`) but no suppression method.
>
> RH's proposal is better than chasing T1-insensitivity: **null the CSF** (which
> holds only trace metabolites) and **keep the residual from GM/WM**, so the
> residual comes from the compartment the metabolites come from. At 3 T the T1
> ratio is generous — CSF ~4.3 s against GM ~1.3 and WM ~0.85.
>
> **CSF is actively harmful to the ECC proxy**, not merely diluting: it is a
> different compartment with a different susceptibility environment, and being
> long-T2 it is *over*-weighted in a phase estimate relative to the volume it
> occupies. Nulling it makes the residual report the field the metabolites
> actually experience.
>
> ⚠️ **Correction to an earlier version of this note**, which said the reference
> had to be IR-nulled as well. That was a PWS-symmetry argument, and it
> over-weighted PWS. For the ECC proxy — the role that matters — only the
> *residual* needs to be tissue-only, so **nulling the suppressed side alone is
> sufficient**. Nulling the reference too would additionally preserve `W − S`
> symmetry for artifact suppression, but that is a second-order gain and PWS is
> a nicety that better gradients keep making smaller.
>
> Unresolved: whether the broad 20 ms residual at caudate is tissue water or
> **out-of-volume** water. Either way it is a bad ECC proxy; if extra-voxel, it
> is the SPF hypothesis arriving from a third direction.

### 🔑 The mechanism that survives every test (RH, 2026-08-14)

Everything measured so far is explained by one chain, and it is an **acquisition**
mechanism, not a processing one.

1. **The focal high-order shim buys local flatness with remote excursions.**
   Inside both boxes the field is ~10 Hz (0.07 ppm). Across the brain —
   FastSurfer mask, 135 647 voxels — **30.7 % is beyond ±50 Hz, 6.6 % beyond
   ±100 Hz, 1.25 % beyond ±150 Hz**. At 150 Hz water lands at **3.5 ppm**: inside
   the metabolite band.
2. **Water shifted that far leaves the suppression stop band** (~50-150 Hz) and
   is therefore **not suppressed at all**.
3. 🔑 **It is excited where the orthogonal slices intersect in their TRANSITION
   BANDS** — RH: *"the intersection of orthogonal slices is most important in the
   transition bands where signal is poorly inverted."* Incomplete inversion
   leaves coherences that crushers and phase cycling only partly remove. Those
   regions hug the box, a few millimetres out.

   This is documented, not speculative: RH, *Artifacts in MR Spectroscopy*
   (CUP 2009), §"Slice order and spectroscopic imaging acquisition mode" and
   Fig. 3.3. The named pathways are **SE-2,3** (0–180–180, the echo from the two
   refocusing pulses intersecting), **SE-1,3** (90–0–180) and **F3** (0–0–180,
   the FID from the final pulse's plane). The chapter states the cause directly:

   > *"it is possible to have large lipid and water coherences shifted out of
   > the suppression stop band, placing a large burden on the spoiler
   > gradients … Water, shifted out of the water stop band, and lipids at
   > air–water–lipid interfaces are often the source of these hard-to-spoil
   > signals."*

   and that the consequence is precisely what we observe:

   > *"these more subtle artifacts can be more difficult to 'read' through and
   > can be confounding to quantification algorithms."*
4. **Leverage does the rest.** Water is ~5000x the metabolite concentration, so
   the 1.25 % population needs only ~0.02 % excitation efficiency to rival NAA.

#### Why this fits observations that killed everything else

* **The coil-profile test found nothing** — and that is *consistent*, not
  contradictory. Transition bands are millimetres outside the box, where array
  sensitivity is identical; the test's stated limit is that it excludes only
  *distant* sources. Measured: residual-vs-reference coherence 0.991 (svs9),
  0.979 (svs8), and the "broad-only" vector is exactly the orthogonal complement
  of the projection (√(1−0.995²) = 0.100 against 0.100 measured), i.e. noise.
* **The residual water is asymmetric at caudate and only there.** Its reference
  is symmetric (1.00) while its residual skews to **0.61** with the centroid
  50 mppm off the peak; svs8's residual is symmetric. A frequency-selected subset
  of the water is exactly what escaping-the-stop-band produces.
* **It is upstream of all processing**, which is why the simulation (within-voxel
  only) could not reproduce the failure, why `ECCDON`, the water-frame grouping
  and the residual target all changed nothing, and why **SAGE fails too**.
* **SPF removes it** — phase encoding resolves adjacent contamination into other
  sub-voxels instead of folding it in.

#### The protocol fix (RH)

**Switch HOS off for water suppression, back on for sampling.** With the shim off,
remote water returns toward the stop band and is suppressed; with it on, the local
shim is preserved for acquisition. Practical with **very low inductance AC/DC
shims**, which can switch fast enough.

#### Why svs9 fails where svs8 does not, at the same shim

I had this down as untested — the field map is one map, shared by both voxels.
The chapter answers it: **the artifact is location-dependent.**

> *"Slice order is not always sufficient and can be dependent on location and
> shim."*

The two prescriptions sit 20 mm apart, so their slab intersections — and hence
their transition-band volumes — fall on different tissue, with different local
field and different lipid proximity. Whatever slice order the sequence uses is
optimal for at most one of them. ⚠️ Still not *measured* here; but it is an
expected behaviour of the mechanism rather than a gap in it.

Two further points from the chapter worth carrying:

* **Bigger crushers are not the fix.** *"Larger crusher gradients are generally
  not the answer, as that approach can lead to other artifacts."* So this cannot
  be spoiled away.
* **Extended-FOV MRSI is the documented remedy**, and SPF is its single-voxel
  form: *"Extended field of view (FOV) MRSI can include the out-of-volume
  sources of unwanted signal and resolve and thus eliminate these artifacts.
  This strategy can also be applied to single-voxel methods, using SI
  acquisition mode (SIAM)."* The experiment we are proposing is the one the
  chapter already prescribes.

⚠️ **A measurement error worth not repeating.** The first pass at the field
statistics masked on non-zero phase, which admitted background air where phase is
random. That produced a flat distribution that looked like phase wrapping and
would have been reported as ±220 Hz excursions. Masking on the FastSurfer labels
gives a properly peaked, unwrapped distribution and much smaller numbers. **Mask
a field map on anatomy, never on the field's own values.**

### 🔑 How much does the unsuppressed reference actually buy?

Outside absolute quantitation, **very little** — measured, not assumed. Both
example voxels were reconstructed three ways, everything downstream identical,
varying only where coil phase and weight come from:

| combination driven by | svs8 mean \|diff\| | svs9 mean \|diff\| |
|---|---|---|
| residual water (no reference) | 3.2 % | 1.6 % |
| NAA band only (no water at all) | 4.7 % | 2.1 % |

All of it inside the CRLBs — NAA's own %SD is 8, and the single 13 % outlier is
Gln at ~55 % SD. This reproduces Webb et al. 1994 and the abstract's note that
the reference "may be replaced, at good SNR, by the N-acetyl signal of NAA".

Taking the uses one at a time:

| use | needs the reference? |
|---|---|
| eddy-current correction | **no** — per-frame, from each frame's own residual |
| coil combination | **no** — residual or NAA does the job (table above) |
| pure water subtraction | yes, but PWS is artifact suppression; the MRSI works without it and better gradients keep shrinking the need |
| `residual_fraction`, `lineshape_ratio` | yes, as a denominator — but diagnostic, not corrective |
| **absolute / water-scaled quantitation** | **yes, and only this** |

⟹ **This relaxes the SPF experiment.** The stated reason SPF is used less than
SVS — no unsuppressed reference — is much weaker than it sounds. SPF can drive
its own ECC and coil combination from residual water. A separate non-SPF water
reference is **optional for ratio work**, not a precondition; acquire one only if
absolute concentrations are wanted.

⚠️ What SPF would lose is `lineshape_ratio`, whose denominator is the reference.
A reference-free variant asks nearly the same question: compare the residual
water FWHM against the **metabolite** FWHM LCModel reports. Not implemented.

> ⚠️ **Frequency alignment is implemented and OFF by default.** It was expected
> to help and did not: drift is only ~1.5 Hz on both voxels, and enabling it made
> LCModel's linewidth *worse* on both (0.067 → 0.086 ppm, 0.186 → 0.201). Enable
> with `--align-frequency` only for data whose drift has been measured.

## Why SVS fails in caudate

RH's standing observation — SVS unreliable in caudate — is what motivated focal
MRSI in the first place. The example study measures it:

| | svs8 (putamen/pallidum) | svs9 (caudate) |
|---|---|---|
| top labels | put 50 %, pal 31 %, WM 18 % | caud 44 %, WM 26 %, **lat. ventricle 12 %** |
| CSF/ventricle | **0.0 %** | **12.1 %** |
| residual water | 1.90 % | **2.78 %** |
| LCModel FWHM | 0.067 ppm | **0.186 ppm** |
| core metabolites | all fitted | Gln, MYO, GPC+Pch at 999 %SD |

Caudate borders the lateral ventricle, so a 13 mm box **cannot avoid** it. ECC
and PWS both assume the water reference and the metabolites come from the *same
tissue*, and at this voxel that assumption visibly fails — turning ECC **off**
narrows the line from 0.186 to 0.115 ppm and recovers GPC+Pch at 13 %SD, which
can only happen if the water's phase does not describe the metabolites'.

> ### ⚠️ Two tempting explanations are ruled out
>
> **It is not simply CSF.** The MRSI region over the same caudate (`UR3x3`) is
> **36.3 % CSF**, three times svs9's 12.1 %, and fits all five metabolites at
> 6–30 %SD. A CSF load that wrecks a single voxel is tolerated by MRSI over the
> same anatomy.
>
> **It is not that displacement is "a bigger fraction of a small voxel".** That
> claim was here and it is **false**: fractional chemical shift displacement is
> `Δf/BW` and is independent of box size. From the header — RF bandwidths
> **8000 / 12000 Hz** (`rhi_user20/21`), water−NAA 343.8 Hz — it is **4.3 % /
> 2.9 % for both**: 0.56 mm across the 13 mm voxel, 1.9 mm across the 45 mm
> PRESS box. Larger in absolute terms for MRSI.

### 🔑 The sequence is the same one, with phase encodes

RH confirms, and the header diff shows it: the MRSI **is** the single-voxel
sequence with phase encoding added. Every RF parameter is byte-identical — flip
angles (60 / 7 / 180), bandwidths, slice thickness, prescription centre, spectral
width, points. Only four things change: acquisition matrix (16×16 vs 1×1),
averages (32 vs 196), box size (45×50 vs 13×13 mm) and the water-reference
bookkeeping.

**That is what makes the comparison interpretable.** Every RF-dependent
effect — slice profile, chemical shift displacement of the excited box,
out-of-volume leakage through imperfect profiles — is produced by the *same
pulses* in both arms. So none of them can, by itself, explain a difference
between the arms.

⟹ **The whole SVS-vs-MRSI difference reduces to how the analysed volume is
finally defined:**

| | analysed volume defined by | consequences |
|---|---|---|
| **SVS** | the frequency-selective RF box | carries the chemical shift displacement; out-of-volume signal must be *cancelled* by phase cycling |
| **MRSI** | **phase encoding** within that box | phase encoding is not frequency-selective, so the sub-voxel is displacement-**free**; out-of-volume signal is *resolved* spatially into other sub-voxels |

An interior sub-voxel's water and NAA therefore come from exactly the same
volume, and the RF box's displacement misregisters only its outer edge — both
analysed regions are interior. In SVS the box *is* the measurement.

This is also why **SPF is the right comparator**: it is the same sequence with
phase encodes, reconstructed as one voxel, so its analysed volume is
phase-encoding-defined too. SVS vs SPF at one prescription differs in **exactly
one variable** — RF-defined against phase-encoding-defined — with the pulse
sequence literally unchanged.

Whether 0.56 mm at a sharp ventricle boundary is enough to do this damage is
**not established** — it is about a third of svs9's CSF content. A
two-compartment simulation can vary CSF fraction and water/metabolite offset
independently, which the real data cannot.

The raised residual water is the fingerprint. `compose()` reports two CSF rows:
- `csf`: the total, used by the water scaling below.
- `csf_ventricular`: the labelled ventricle/CSF only.

The CLI warns when `csf_ventricular` exceeds `CSF_WARN_FRACTION` (5%). That's a
useful flag, but read it as "this voxel is at risk", not as the cause. It's keyed
on the ventricular part because that's what it was calibrated on. Sulcal CSF puts
9–13% into every cortical voxel, and on total CSF the warning would fire on all of
them.

## Sensitive point filter — why focal MRSI is the better acquisition

This is the same mechanism seen from the other side. **Sensitive point methods
exclude out-of-volume signal** (Hinshaw 1976). Prescribing sLASER with a 2D MRSI
as a *spatial filter* — 8×8, FOV 120 mm, filtered to 15×15 mm, reconstructed as a
single voxel — replaces chopped phase cycling; the approach has been described as
SIAM. Supplemental figure S2_2 of the HiSuc study shows the result across six
piglets: SV spectra carry a rolling baseline through 0.5–1.5 ppm and scatter
between subjects, SPF spectra sit flat and overlay tightly, both between subjects
and between repeats within one subject.

⚠️ **SPF is used less than SVS for one reason: it has no unsuppressed water
reference.** Without it there is no water-referenced coil combination, no
acquired-reference ECC, no PWS and no route to absolute quantification.

The geometry of *this* study would permit closing that gap: `svs8`'s PRESS centre
is **0.00 mm** from the MRSI grid centre with identical direction cosines, so its
unsuppressed water reference is co-located with the MRSI `middle3x3` region and
could in principle drive water-referenced combination, ECC and PWS on the focal
MRSI.

> ### ❌ Decided against — the MRSI recon stays as it is (RH, 2026-08-14)
>
> **Unsuppressed water will not be present in every study.** A recon path that
> depended on it would run one way where a single-voxel series happens to have
> been acquired and another way where it has not — which is the
> two-conditions-that-cannot-be-pooled problem this project has already paid for
> once, in the segmentation lists. The MRSI recon's internal residual-water ECC
> works everywhere and stays the single path.
>
> This is **not** a judgement that the idea is wrong; it is that the input cannot
> be relied on. Do not re-open it on the strength of the geometry alone.
>
> 📋 **Protocol note for future acquisitions.** The right place to fix this is at
> the scanner, not in the recon: acquire a **separate non-SPF water reference**
> intended to serve the SPF acquisition. An SPF series cannot supply its own —
> that absence is the whole limitation — so it has to be a distinct acquisition.
> If that becomes standard, revisit this with the reference as a *reliable* input
> rather than an incidental one.

Two things any future attempt still has to handle. The volumes are **not**
matched — 13×13×10 (1.69 mL) against a 15×15×10 3×3 block (2.25 mL), and the MRSI
PSF is wider than nominal (Fermi FWHM 1.47 acquired voxels) — so a co-located
reference is not a co-extensive one. And it only applies where a voxel was
prescribed: `svs9` sits 20 mm from the grid centre and is a reference for nothing.

## Siemens single-voxel DICOM (since 2026-09-29)

`mrsi-svs --data-dir <session>` also reads a **Siemens session**: one folder per
acquisition, single-voxel MRS stored as an MR Spectroscopy Storage DICOM
(`svs_se_30/svs_se_30.dcm`, SOP 1.2.840.10008.5.1.4.1.1.4.2). The reader,
`svs/siemens.py`, is shared with cpb-mrs, which imports it from here.

- **Voxels:** each repeat is its own voxel (`svs<SeriesNumber>`, e.g. svs34–svs38),
  and each group of repeats also gets a frequency/phase-registered average
  (`svsavg<first series>`). Repeats are grouped by the header's SeriesDescription.
  (Grouping by folder name failed: `svs_se_30` minus its `_<n>` suffix is `svs_se`.)
- **FID:** already coil-combined and averaged on the scanner, and **conjugated** for
  LCModel (the Siemens sign convention; unconjugated data doesn't fit).
  HZPPPM = the transmitter frequency (123.25 MHz on the Cima.X), so the 3 T GE basis
  fits with only a field correction. The residual-water HSVD applies as for GE.
- **No water reference is exported,** so there is no ECC, no PWS and no water
  scaling: `conc_mM_af` stays blank and results are ratios to tCr.
- **PRESS fitted with the sLASER basis:** coupled metabolites are biased (cpb-mrs saw
  tCr-referenced values about 20 % low). The `sequence` column says
  `Siemens PRESS (sLASER basis)`, against `GE <psd>` for GE rows.
- **Geometry:** from the VolumeLocalizationSequence, LPS→RAS. TE, TR and averages
  are read from the shared functional groups, where enhanced MRS objects keep them.
- **Figures:** the box-on-T1 panel uses the `.nii.gz` beside the session's T1. The
  T1 itself is a single Enhanced-MR DICOM that the classic series loader can't stack.
  There's no segmentation or composition (FastSurfer doesn't apply to piglets).
- **Front ends:** the desktop "Single voxels" button enables for a Siemens session.
  mrsi-web lists Siemens sessions below the data root (e.g.
  `Siemens piglet PRESS/No-Surgery`) and offers "Fit single-voxel", but not
  segmentation.
- You can point at the **session** (`No-Surgery/`) or at a **study folder above it**
  (`Siemens piglet PRESS/`); sessions are searched for up to three levels down.
  - One session found: it is used.
  - Several: the desktop app offers them in its study picker, and the CLI lists them
    and asks for one.
  - The MRS `.dcm` must sit directly in its acquisition folder. One level deeper
    would make a study folder indistinguishable from a session.
- The scan id is the session folder name, made safe (`No Surgery` → `No_Surgery`).
  `--scan-id` overrides it.

## NIfTI-MRS single voxels (since 2026-11-01)

`mrsi-svs` also fits single-voxel NIfTI-MRS: spec2nii conversions of Siemens twix or
DICOM and Philips data, or other tools' exports. Point `--data-dir` at a folder that
holds them (`svs/nifti.py`). Voxel ids are `nii_<file stem>`.

- **Water reference.** It is paired by the header's `WaterSuppressed: false`, or by
  name (`<stem>_ref`, `_w`, `_water`, `_wref`, `_h2o`, `_unsup`), or as the only
  metabolite and reference in a folder.
- **Our own processing.** Coil (`DIM_COIL`) and repeat (`DIM_DYN`) dimensions are
  combined here, not by the converter:
  - with a reference: coil weights and coherent ECC from the acquired water, then
    pure water subtraction and water-scaled mM, exactly the GE path;
  - without one: per-frame ECC from the residual water, then average and combine,
    and the voxel is reported as ratios to tCr.
  - Other higher dimensions (edit dimensions and the like) are refused.
- **The basis must match.** The default basis is GE sLASER TE 30 ms. A voxel whose
  header doesn't say sLASER at TE 30 ms (±2 ms) is refused, unless its sidecar names a
  basis (`mrsi-nifti-geometry FILE --basis …`) or `--basis` does. A missing TE or
  sequence name counts as a mismatch.
  - One run uses one basis, so voxels that resolve to different bases are fitted in
    separate runs (`--series`).
  - The full rule is in [nifti-mrs.md](nifti-mrs.md).
- **Geometry from the affine.** The box (centre, edges, size) feeds the composition
  and the water scaling. A "no position" voxel (spec2nii's 10 m default) has no
  composition.
- **Check.** An exported noiseless simulation (`io/nifti_mrs.write_svs`) fitted this
  way reproduces LCModel's original fit metabolite for metabolite (S/N and FWHM
  identical).

## Outputs

```
<scan>_svs<N>_composition.csv     region -> volume fraction, plus box mm and mL
<scan>_svs_results.csv            one row per series x metabolite; ratios + conc
<scan>_svs/                       .RAW/.H2O/.CONTROL/.tab/.csv/.PS/.png per voxel
<exam>_figures/<exam>_svs<N>_box.png, _svs<N>_seg.png
```

`<scan>_svs_results.csv` carries `ratio_af` (to Cre+PCr) plus, for water-scaled
voxels, `conc_af` and `conc_mM_af` (see below).

## Spectral-quality gate (on by default)

A fitted spectrum that is too broad or too noisy is **flagged, never blanked**: every
value (`ratio_af`, `crlb_af`, `conc_af`, `conc_mM_af`) is kept, and three columns say
what the gate found. (Until 2026-09-29 a failing fit's values were written empty;
`mrsi-refresh` and a re-run restore them.)

- `quality_class`: which thresholds applied
- `quality_pass`: whether the spectrum passed
- `quality_note`: why it failed, e.g. `FWHM 0.057 >= 0.048; S/N 19 < 25`

The same gate applies to the MRSI regional results
(`<scan>_regional_results.csv` and `<scan>_regional_results_all.csv`). The browser
marks flagged rows with ⚑ and a pale amber background.

| class | fails at | where it comes from |
|---|---|---|
| cortical | FWHM ≥ 0.048 ppm or S/N < 25 | ACC SVS vs MRSI: the two poorest spectra inflated GABA 2–3× in both methods |
| subcortical | FWHM ≥ 0.10 ppm or S/N < 8 | Lines run 0.06–0.10 ppm; the targets are Glu, NAA and mI, not GABA |

**Choosing the class.** With `auto`, the default, each voxel's class comes from its own
P-file's series description:
- "SV ACC", "PCC", "DLPFC" → cortical
- "Thalamus", "BG", "Insula", "Hippo" → subcortical
- A description with neither gets the subcortical thresholds, with a note printed.

**Options:**
- `--quality-gate cortical|subcortical` forces a class; `off` disables the gate. With
  `off`, the output is byte-identical to an ungated run.
- `--max-fwhm` / `--min-snr` override the thresholds.
- In the GUI, it's the **fitted-spectrum gate** dropdown on the Results page.

Provenance and the measured impact are documented in `io/config.py`
(`QUALITY_PRESETS`).

## Absolute quantification (water-scaled concentrations)

A single voxel with an unsuppressed water reference is quantified in millimolar
by default (`--no-water-scale` reports ratios only). The reference is the
**CSDE-free** acquired water already on `SVSResult.water`: the on-water frames of
the alternating-transmit reference, combined coherently with the metabolites (the
metabolite-centred frames are chemical-shift-displaced and under-measure the voxel
water, so they are dropped — see `no_csde_water_frames`). No re-reconstruction is
needed; the water RAW is written as `<stem>.H2O` and LCModel's `DOWS` water
scaling is turned on.

**Which CSF (since 2026-09-30: labelled only).** The water scaling's `f_csf` is
FastSurfer's **labelled** ventricle/CSF (`csf_ventricular`). The unlabelled voxels inside
its brain mask ("sulcal", 0.10.0's `mark_sulcal_csf`) count as grey matter
(`compose.scaling_fractions`). The composition file still reports `csf` (all) and
`csf_ventricular`.
- 0.10.0 had counted the sulcal part as CSF, raising cortical `conc_mM_af` 17–20 % and
  insula 27–40 %.
- The single voxels showed that was wrong (`GUI_output/svs_tcr_review/csf_rule_test.md`).
  Reported tCr tracked CSF (Spearman +0.56). Within a target, the sulcal fraction did
  not dilute the metabolite signal as metabolite-free CSF must: +0.2 ± 1.6 mM per unit
  fraction, against about −8.
- A T1-intensity gate (count only CSF-dark voxels) didn't fix it, nor did weighting
  CSF water for its T1 saturation.
- Counting labelled CSF only cut the cohort's tCr spread from 17 % to 11 % and removed
  the CSF dependence. The in-mask unlabelled voxels are not the metabolite-free CSF the
  correction assumes (meninges and vessels are dark on T1 too).
- MRSI regional `csf_frac` still reports total CSF, as information; nothing is
  corrected with it.

**Tissue-water model (Gasparovic et al., MRM 2006).** The unsuppressed water in a
voxel is a mix of GM, WM and CSF, each with its own visible-water content and
relaxation, and the metabolites live only in the parenchyma (GM+WM), not the CSF.
Per voxel, with tissue fractions `f_t` (from the composition, renormalised over
gm/wm/csf), water density `d_t` and water relaxation
`R^w_t = (1 − e^{−TR/T1^w_t})·e^{−TE/T2^w_t}`:

```
WCONC  = 55556 · Σ_t f_t d_t / (1 − f_csf)      # fully-relaxed visible water, parenchymal basis
ATTH2O = Σ_t f_t d_t R^w_t / Σ_t f_t d_t        # signal-weighted water attenuation
ATTMET = 1                                       # metabolite side corrected on the output, not here
```

LCModel then reports the apparent concentration `conc_af = (S_M/S_W)·WCONC·ATTH2O`.
For a pure-WM voxel `WCONC = 55556·0.65 ≈ 36111`, essentially LCModel's own 35880
default (which assumes ~65 % water). When no segmentation is available the voxel is
scaled as white matter and flagged.

**Per-metabolite T2 correction.** LCModel takes a single `ATTMET`, but NAA, Cr and
Cho have quite different 3T T2, so one value would bias their ratios. `ATTMET` is
left at 1 and each metabolite is divided by its own relaxation factor
`R^m = (1 − e^{−TR/T1^m})·e^{−TE/T2^m}` on the output, giving the fully-relaxed,
CSF-corrected `conc_mM_af`, written to 2 decimals. (The code applies the T2 term
only; see `metabolite_factor` for why the T1 term would double-count against the
water taken at `ATTH2O = 1`.)

**Creatine T2 (since 2026-09-30).** Cre and PCr use Deelchand et al. 2018 (MRM
79:1260), measured with LASER at 3 T, chosen because it matches our sLASER: CH3
(3.0 ppm) 195 ms and CH2 (3.9 ppm) 161 ms, combined proton-weighted:
(3·e^(−TE/195) + 2·e^(−TE/161))/5. At TE 30 that divides by 0.846 (was 0.821 with a
pooled 152 ms), so tCr mM is 3 % lower. PRESS in the same subjects gave 175/128 ms.
Other metabolites keep their pooled 3 T values. The compiled literature table is in
`GUI_output/svs_tcr_review/creatine_T2_literature.md` (local, not in git).

**Every metabolite gets a value (since 2026-09-29).** `conc_mM_source` says how:
- `literature`: its own 3T T2 from the table;
- `assumed T2`: no literature T2 (GABA, GSH, Tau, Gly, Glc, ...), so the median of
  the table's T2s (`ASSUMED_T2_MS`, 202 ms) is used. At TE 30 ms the whole
  correction is about 15 %, so a T2 wrong by half moves the value by about 7 %;
- `sum` / `sum (assumed T2)`: an LCModel sum row (`NAA+NAAG`, `Cre+PCr`, ...) is the
  sum of its parts;
- blank: macromolecule and lipid components (LCModel's simulated baseline terms, not
  metabolites in mM), and anything not water-scaled.

**Anchoring cortical MRSI on the SVS tCr (since 2026-09-29).** MRSI has no water
reference, so its regional values are ratios to tCr. `quant/anchor.py` turns them
into `conc_mM_est` = ratio × a same-session, same-TE SVS voxel's apparent tCr,
divided by the metabolite's T2 factor (same rules as above). The MRSI `acc` region
uses the ACC voxel, found by composition (≥ 25 % `acc`); every other region, and
`acc` without a quality-passing ACC voxel, uses the mean of the session's
quality-passing cortical voxels. The anchor tCr is then **carried to each region's
tissue mix** with a fixed GM/WM tCr ratio of 1.3: f(gm′) = 1 + 0.3·gm′, where
gm′ = gm/(gm+wm), and tCr(region) = tCr(voxel) × f(region)/f(voxel). The MRSI
sub-voxels give 1.29 once the receive profile is fitted out.
`anchor` / `anchor_tCr_mM` record which anchor, the ratio, and the tCr the region
used.

**The PDFs match (since 2026-09-30).** Each anchored region's LCModel fit is re-run
with `FCALIB` so its PDF's Conc. column reads the estimated **apparent** mM. That's
`conc_af_est`, the same scale as the single-voxel PDFs; `conc_mM_est` is it ÷ the
metabolite's T2 factor. The title says "Conc: est. mM (SVS tCr anchor, apparent)".
Unanchored regions stay at FCALIB 1 (arbitrary units). The re-run happens only when
the factor changes. Subcortical
scans stay blank: the subcortical single voxels are why focal MRSI exists. The SVS
boxes need not sit inside the MRSI PRESS box (most are thicker than the slab). A
GM/WM model fitted from the single voxels alone failed: their water-scaling scatter
hid the difference. Held-out tCr error with the session mean is 12.5 % RMS
untissue-corrected and 9.0 % with the 1.3 correction. The raw MRSI tCr amplitude
can't serve as an anchor, because coil receive sensitivity dominates it. See
`GUI_output/tcr_anchor_check/report.md` (local, not in git).

Constants and citations live in `src/mrsi_pipeline/quant/relaxation.py`
(water T1/T2: Stanisz 2005 / Wansapura 1999; metabolite T1/T2: Mlynárik 2001 /
Träber 2004 / Wyss 2018; water content: Gasparovic 2006). They are literature
point estimates — assumptions, not measurements from the scan — and are easy to
override there. `conc_af` is kept beside `conc_mM_af` so the correction is
auditable. TE/TR come from the P-file header (`rhi_te`/`rhi_tr`); a voxel whose
header lacks them is reported as ratios with a warning.
