# MRSI Recon Integration — Planning Document

**Status:** planning complete; LCModel built and validated locally; implementation not started
**Date:** 2026-07-28 (rev 2)
**Target repo:** `ralphhurd/mrsi-lcmodel-pipeline`

---

## 1. Purpose

Move the MRSI reconstruction into `mrsi-lcmodel-pipeline` so that a study can be
processed from raw inputs, and add a second estimator that fits tissue-weighted
anatomical-region spectra directly.

**Current inputs:** LCModel per-subvoxel CSV (externally produced), segmentation
`.txt`, P-file (interp factor only).

**Target inputs:** P-file, T1/segmentation `.txt`, phase map. The LCModel binary
and the `.basis` remain required, but become *fixed configuration* rather than
per-study inputs. What is being removed is a **derived-data** input: today the
external CSV may be stale, produced with different control parameters, or
reconned with settings nobody recorded, and the pipeline cannot detect any of it.

**Explicitly out of scope:** segmentation itself (stays external, `.txt` files
unchanged), and any change to the anatomical structure definitions.

---

## 2. Established findings

These came from analysis of SAGE exports (`P88064.7_c17`) plus simulation. They
are the empirical basis for the design decisions in §3 and should not be
re-litigated without new data.

### 2.1 SAGE ECC characterisation

Extracted `u = FID_ecc / FID_noecc` voxel-by-voxel from paired exports:

| property | measurement |
|---|---|
| Modulus | `\|u\| = 1.000000`, sd `0.000000`, max deviation `3.6e-7` — phase-only Klose/Webb, magnitude division ruled out |
| Temporal smoothness | 2nd-difference rms `1e-5` to `9e-4` rad → low-pass filter confirmed present |
| Reference source | voxel's own residual water. Matches `−arg W(t)` to **0.034 rad rms for t < 20 ms**, 0.226 at 20–80 ms, 1.18 at 80–200 ms, random beyond 200 ms |
| Grid consistency | zf even indices reproduce the acquired grid to **7.6e-6 rad** |
| Phase excursion | ±20 to ±140 rad over the FID |

Residual water falls ~75× between 20 ms and 200 ms. Past that, the applied phase
is a smooth **extrapolation** tracking nothing measurable — and that is where
almost all the excursion accumulates.

### 2.2 Noise decorrelation

Effective independent sample counts, `N_eff = (N·σ₁/σ_N)²`, 9×9 grid:

| block | measured ECC-ZF | sim no-ECC | measured ZF-ECC | sim with-ECC | manual `N/f²` |
|---|---|---|---|---|---|
| 3×3 | 2.70 | 2.70 | 7.42 | 7.90 | 2.25 |
| 5×5 | 7.64 | 7.38 | 20.83 | 19.75 | 6.25 |
| 9×9 | 21.9 | 22.2 | 57.4 | 54.8 | 20.25 |

Simulation (white k-space on the acquired 16×16 grid → zerofill 32×32 → crop
9×9 → apply the *measured* `u`) reproduces measurement within ~6% at every block
size. **The manual's `effective_voxels ÷ f²` model is validated** (22.2 vs 20.25;
slightly conservative from edge effects).

**No k-space apodization in the SAGE path** — a Hamming variant gives 4.34 at
9×9, nowhere near the measured 21.9.

### 2.3 Where the decorrelation comes from

Time-resolved, ground-truth noise, 9×9:

| window (ms) | no-ECC | with-ECC | gain |
|---|---|---|---|
| 0–50 | ~21 | ~22 | **1.03** |
| 50–100 | 20.0 | 25.0 | 1.25 |
| 100–200 | 21.6 | 38.1 | 1.77 |
| 200–400 | 20.8 | 73.2 | 3.52 |
| 400–819 | 22.5 | 83.2 | 3.70 |
| whole FID | 21.7 | 56.2 | 2.58 |

**There is no decorrelation in the signal-bearing region.** It switches on
exactly as residual water dies and the phase goes from tracking to extrapolating.
76% of the FID's noise power sits past 200 ms.

Mechanism restated: `exp(−iφ)` with 100+ rad excursion is pseudo-random
voxel-to-voxel *even though `φ` itself is smooth and band-limited*. The gain is
therefore **per-subvoxel phase randomization of a noise-dominated FID tail, at
zero linewidth cost** (unit modulus cannot change the envelope, hence cannot
change per-voxel linewidth).

*Correction:* an earlier draft asserted this SNR gain "carries through to CRLB."
That was inference, not measurement — see §2.4a. The spectrum genuinely has less
noise; whether that buys metabolite precision is a separate question, and the
information argument suggests it largely does not.

### 2.4 Deliberate randomization beats SAGE

Ground-truth noise + common signal, T2\* 50 ms (≈0.05 ppm), 9×9 sum:

| condition | N_eff | sum signal | sum noise | SNR |
|---|---|---|---|---|
| no correction | 21.1 | 2.03e4 | 17.8 | 1141 |
| measured SAGE ECC | 54.6 | 1.32e4 | 10.8 | 1218 |
| random const, t0=100 ms | 48.4 | 1.77e4 | 11.8 | 1502 |
| random const, t0=150 ms | 48.9 | 1.94e4 | 11.7 | 1658 |
| **random const, t0=200 ms** | 48.2 | 2.00e4 | 11.7 | **1709** |
| random const, t0=300 ms | 37.5 | 2.03e4 | 13.2 | 1530 |
| random per-t, t0=200 ms | 47.3 | 2.00e4 | 11.9 | 1678 |

Clear optimum at **t0 ≈ 4×T2\***. A single random constant phase per subvoxel is
sufficient; time-varying buys nothing at the right threshold.

*Caveat:* the synthetic signal is identical and phase-aligned across voxels, so
ECC has no real field variation to correct and is scored unfairly on the signal
column. The randomization comparison is fair because it acts only where signal
is gone by construction.

### 2.4a Benchmark result — and why it does not settle anything

Eight conditions were built from the 9×9 SAGE export (ECC with truncate-and-hold
at 50 ms as the common base) and fitted with local LCModel:

| | FWHM (ppm) | S/N | NAA | Cre | PCr | Glu | Gln | Glx | MYO |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.053 | 19 | 3% | 16% | 16% | 12% | 87% | 17% | 8% |
| trunc @200 ms | 0.048 | 39 | 3% | 10% | 10% | 9% | 69% | 12% | 5% |
| apod (exp, T2\* 50 ms) | 0.076 | 149 | 2% | 6% | 12% | 6% | **999%** | 6% | 2% |
| rand ×5 seeds | 0.048 | 26–28 | 3% | 12–13% | 12–13% | 10–11% | 73–80% | 14–15% | 6–7% |

Read naively, truncation dominates randomization on every metabolite at identical
FWHM. **That reading is wrong.**

**Truncation is apodization** — multiplying the FID by a window, whatever the
window's shape — and LCModel explicitly warns against spectral-domain
apodization. The mechanism: LCModel derives %SD assuming noise independent across
fitted spectral points. Truncating to 1000 of 4096 points and zero-filling back
leaves 4096 points carrying ~1000 degrees of freedom, so %SD is **understated by
roughly √(4096/1000) ≈ 2×**. Corrected, `trunc` becomes ~20% on Cre — *worse* than
base.

Randomization has the same problem, milder. It preserves the envelope and leaves
noise at every t, so the FID noise stays white in t — but the variance steps down
at t0, and time-varying variance produces frequency-domain correlation.
Approximately a quarter of the noise power correlated over ~4 points, versus all
of it for truncation, giving ~1.3× understatement.

**First-principles reason to expect exactly this.** Fisher information about
metabolite amplitudes is `Σ|s(t)|²/σ²(t)` — it comes only from where signal
exists. At T2\* 50 ms the FID past 200 ms holds ~0.03% of signal energy and 76%
of the noise. Removing or decorrelating it is information-neutral: the true CRLB
**cannot** improve. What both treatments genuinely do is lower the spectral noise
floor, which is why S/N doubles. S/N tracks precision only when noise is white.

`apod` fails in the diagnostic way and is worth keeping in any writeup: Gln
collapses to 999% and PCr goes *backwards* while Cre improves, i.e. 0.076 ppm
destroys both the Glu/Gln and PCr/Cre separations. Its 7.8× S/N is worthless.

**Consequence:** `feat/tail-randomization` is dropped (§3.4). The remaining
question is bias, not CRLB (§3.11).

### 2.4b ECC is idempotent — the reference is internal

Applying SAGE ECC to already-ECC-corrected data (ECC-ZF → ECC) gives **the same
result**. That is what self-referencing guarantees: after one pass the water is
real-positive, `arg W = 0`, nothing left to remove. An external water reference
would double the applied phase instead. This independently confirms §2.1.

**It also explains ZF-ECC vs ECC-ZF.** After ECC on the acquired grid, every
voxel's water is real; zerofill interpolation uses a real Dirichlet kernel, so
interpolated subvoxel water stays real and there is no phase to correct. In the
other order, subvoxels are interpolated from voxels at *different* water
frequencies, and the interpolant of two off-resonance signals has a beat
structure whose phase resembles neither parent. That beat is what ZF-ECC removes,
and it produces the ±100 rad excursions and the decorrelation.

The extra structure ZF-ECC corrects is therefore **interpolation-induced, not
physical**. Zerofilling cannot reveal sub-voxel field detail and this is not that.
Hence the reframing in §3.4: ECC-after-ZF is an optional *denoising* step, not
part of the physics.

### 2.4c How much does ZF-ECC understate %SD?

Effective independent spectral points ≈ `(Σσ²)²/Σσ⁴`, using the measured
time-resolved variance profile:

| | mean σ² | eff. DOF fraction | %SD understated by |
|---|---|---|---|
| ZF-ECC sum | 0.38 | 0.76 | **~1.14×** |
| truncation @200 ms | 0.24 | 0.24 | ~2.0× |

The signal half of Provencher's objection — imposed windowing confounding the
lineshape LCModel is estimating — **does not apply** to ECC at all, since the
envelope is untouched. The noise half applies mildly. So the ZF-ECC advantage is
probably mostly real but should be discounted ~15%, not dismissed the way
truncation's should.

**Why this matters practically.** Since LCModel forbids apodization, truncation
and windowing are not available options in this workflow at all. ZF-ECC is the
only route to a noise reduction of this kind that leaves the lineshape intact —
which is what makes it worth pursuing rather than a curiosity. See open question
11.

### 2.5 MATLAB recon (`recon_slaser_csi_lcmodel_snr_fwhm_piglet_siam.m`)

- **Fermi k-space filter is ON** (`use_fermi=1`, `cutoff=matrix_size/4`, `kt=2`).
  Reduces no-ECC `N_eff` at 9×9 from 22.3 → **6.05**. Decision: default OFF (§3.4).
- Likely bug: `1./(1+exp(f-cutoff)/kt)` divides by `kt` *outside* the exponential.
  Standard Fermi is `1./(1+exp((f-cutoff)/kt))`. Edge weight 0.035 as written vs
  0.119 as presumably intended.
- **No time-dependent ECC exists.** Only `find_phase0`/`phase0`, zero-order, per
  coil, during combination. Internal water registration is new code, not a port.
- Coil combination weights by `|first FID point|²` with per-coil zero-order phase.
- **Noise normalization is display-only** — verified. `csi_3d_fid` is never
  touched; line 437 returns to k-space from the un-normalized FID, and
  `csi_3d_2x_fid` (what reaches LCModel) never inherits it. Affects only the
  "Full grid before interpolation" figure and the returned `csi_3d`.
- Zerofill is a four-quadrant corner placement into a hardcoded `zeros(32,32,4096)`.
  DC placement verified correct for **both** 14 and 16 (for 14: freq 0…+6 → 1:7,
  freq −7…−1 → 26:32, which are exactly freq −7…−1 in a 32-array).
- `.out` file is flat float32, interleaved real/imag, 4096 complex — **byte-identical
  in layout to SAGE `.sdf`**.
- `printraw` (external GE binary) is used only to get header length. Will not
  exist on macOS; needs native P-file header parsing.

---

## 3. Settled decisions

### 3.1 Estimators — keep both

Retain **fit-then-average**; add **average-then-fit** alongside it.

These estimate different quantities and will differ systematically:

- fit-then-average = **mean of ratios**, `Σwᵢ(Mᵢ/Cᵢ) / Σwᵢ`
- average-then-fit = **ratio of means**, `(ΣwᵢMᵢ)/(ΣwᵢCᵢ)`

They agree only when Cre+PCr is constant across the ROI; the gap scales with the
variance of the denominator (Jensen). **Decide and document which is the Aim-1
endpoint.** Ratio-of-means is what a single large voxel over the structure would
measure, which is arguably the regional quantity of interest.

### 3.2 Gating — all filters apply to both paths

A voxel failing CRLB may have artifacts or excess linewidth. In average-then-fit,
such distortion is baked into the single fitted spectrum at full weight and adds
**coherently** — it is not diluted by √N the way noise is. Combined path is
therefore *more* sensitive to bad voxels, not less. Same voxel set, same weights,
both paths.

Consequence: `n_voxels`, `effective_voxels`, `n_in_structure`,
`n_excluded_quality` are identical for both paths and need no suffixed variants.

**Add explicit gates** on per-voxel linewidth and frequency shift alongside CRLB.
CRLB is a composite indicator (low SNR, bad baseline, broad lines, poor fit all
fire it) and the count is not decomposable. Per-sub-voxel FWHM is already in the
export.

**Document:** CRLB gating is SNR-dependent, so it preferentially drops
low-signal ROI-edge voxels. The combined spectrum represents a slightly eroded
structure, not the full segmented one.

**Kreis caveat — important for the AC/DC endpoints.** CRLB rises when a
metabolite is genuinely reduced at fixed noise, so CRLB thresholding
preferentially discards exactly the cases a study is trying to detect. For
PCr during circulatory arrest this is not hypothetical. Do not threshold on the
CRLB of the metabolite under study; gate on quality indicators that are
independent of its concentration (linewidth, frequency shift, water reference,
and the CRLB of a stable reference such as tCr).

### 3.3 Output schema — suffixed columns

Use `weighted_mean_af`, `snr_af`, `crlb_af`, … **not** a `method` column. A
method column doubles row count and any existing consumer doing a groupby
without filtering silently double-counts. Suffixes are fail-safe: existing names
return exactly what they returned before.

- `weighted_sd` stays on the fit-then-average side where it is defined.
- Average-then-fit gets CRLB-derived uncertainty, labelled distinctly.
- `fwhm_af` / `snr_af` are composite (include inter-voxel broadening).
- `snr_roi_effective` becomes **measured** on the recon path, retiring the
  interp-factor estimate there. Keep the estimate for legacy CSV input.
- Emit a divergence indicator (delta or z-score) between the two estimators —
  routine QC read.

**Default table view:** per-voxel columns plus the divergence indicator. The
`_af` block is drill-down; regional concentrations and CRLBs are legible on the
`.PS` plot.

### 3.4 Recon parameters

- **Fermi filter: config flag, default OFF.** Rationale: neutral per-voxel in
  practice, and costs 3.7× in effective independent samples for the combined
  path. Keep the code — legacy studies were reconned with it on and exact
  reproduction will eventually be needed.
  - **Watch item:** Fermi was presumably there for sidelobe leakage (unapodized
    16×16 PSF has ~13% first sidelobes; lipid is the usual beneficiary). Check
    whether `n_excluded_quality` rises with it off. If it doesn't, the filter was
    buying nothing. If it does, the cost moved from resolution to voxel count.
    → **Measured 2026-07-30:** it does. Off, only 26 % of sub-voxels pass the `<7`
    denominator gate versus 64–72 % on. The cost moved to voxel count.
  - **When on, the corrected filter is the default** (decided 2026-07-30). The
    MATLAB divides by `kt` *outside* the exponential; correcting that gains
    sub-voxels at no cost — 72 % pass the gate versus 64 %, at identical median
    CRLB, S/N and linewidth. The difference is at the grid edge; the centre voxel
    is indistinguishable. `fermi_legacy=True` reproduces the as-written form and
    is required for the `.out` acceptance gate, so reproduction is an explicit
    opt-in rather than the inherited default.
- **Randomization: dropped.** See §2.4a. Truncation appeared to dominate it, but
  both are apodization and both understate %SD; neither can improve true CRLB by
  the information argument. Not built.
- **ECC is applied twice, for two different purposes.**
  1. **ECC on the acquired grid (physical).** Standard internal water
     registration, corrects real eddy-current and B0 phase. Always on.
  2. **ECC on the final zerofilled array (optional denoising).** Removes the beat
     phase introduced by interpolating between voxels at different water
     frequencies (§2.4b). This is *not* a physical correction — the structure it
     removes is interpolation-induced. Config flag, off by default until the bias
     study (§3.11) clears it.

  Because ECC is idempotent (§2.4b), (2) applied after (1) is safe and gives the
  same result as ECC-ZF alone on already-corrected data. The optional step
  therefore composes cleanly and can be toggled without reprocessing from raw.
- **Reverse-engineering SAGE is unnecessary.** Idempotency means any reasonable
  internal-water ECC converges to the same fixed point, and SAGE's exact `u` can
  be extracted from the paired exports whenever ground truth is wanted. Implement
  low-pass → `arg` → smooth/extrapolate → `exp(−iφ)` and validate against the
  fixtures.
- ECC spec: low-pass the voxel FID about the carrier to isolate residual water →
  `φ = unwrap(arg W)` → smooth/extrapolate past the water-SNR collapse →
  multiply by `exp(−iφ)`. Steps 1, 2, 4 can match SAGE to <0.05 rad. **Step 3 is
  a free parameter** — expose it (truncate-and-hold / linear or biexponential
  extrapolation / smooth continuation). Behaviour past water decay is where the
  denoising effect lives, so this is the parameter that matters.

### 3.5 Geometry

- Isocenter is **fixed at (17,17)** on the 32×32 grid, MATLAB 1-based. SAGE uses
  (16,16) 0-based — same physical voxel, different label. This is the most likely
  source of an off-by-one, and an off-by-one produces entirely plausible numbers.
- Correct for **both** 14×14 (f = 2.286) and 16×16 (f = 2.0) — isocenter maps to
  isocenter, no half-voxel confound, verified in §2.5.
- At f = 2.286 **only the isocenter coincides** with an acquired voxel center.
  The exact co-registration identity is available only on 16×16 studies — so lock
  the index convention on `testcsi53` first, then run `testcsi_legacy`.
- **Physical extent differs by FOV.** A fixed 9×9 spans 9 × FOV/32: 45 mm at
  FOV 160, 39.4 mm at FOV 140. Segmentation is T1-based so tissue fractions are
  correct either way, but the same structure occupies a different number of
  subvoxels. Sanity-check that `effective_voxels` for e.g. putamen is comparable
  across protocols, or ROI coverage rather than physiology could drive
  legacy-vs-current differences.
- Make the shift convention **explicit** in the port. The MATLAB zerofill uses
  DC-at-corner ordering with no spatial `fftshift` after the two `ifft` calls,
  and depends on an earlier `fftshift(csi_4d_2, 2)` on dimension 2 only. It
  resolves correctly, but the effect is only visible three steps later.
- **Guard:** validate recon output grid dimensions against the segmentation file
  and fail loudly on mismatch. Otherwise tissue fractions attach to the wrong
  voxels silently.

### 3.6 LCModel

- Binary path and `.basis` are **config, not per-study input**. Sane per-platform
  default, resolved at runtime.
- Single `.basis` for TE30 sLASER (replaces the commented FILBAS ladder).
- The existing control file already implements most of Table S2 of MRM 95:1896:
  `DKNTMN=0.02`, `ALSDSH=0.001` on Cre and PCr, MM30 via `NSIMUL=15` /
  `CHSIMU(15)`, `CHRATO(14)` MM30/MM09, `sddegz`/`sddegp` 3.0. Preserve these.
- ~~**Resolve on first local run:** whether the free build still requires
  `KEY= 210387309`~~ — **resolved 2026-07-30.** The local build accepts the
  reference key; a full fit of `bench_base.RAW` reproduces the reference `.tab`
  exactly (FWHM 0.053, S/N 19, NAA 3%, Cre/PCr 16%). `key` is a constructor
  argument so a build that rejects it can drop the line.
- `ECCDON=.TRUE.` with no `FILH2O` specified — LCModel's own ECC expects a water
  reference, so this is either inert or unaudited. It is now an explicit
  constructor argument defaulting to `True` **only** to reproduce existing
  results; set it `False` once the recon applies its own ECC. Do not let LCModel
  apply a second, different ECC on top of ours.
- **Plotting is on by default and cannot be disabled by omitting `FILPS`** —
  that combination is a fatal error (`FATAL ERROR MYCONT 3`), reported on stdout
  *while LCModel still exits 0*. Suppress per-voxel plots with `LPS=0` instead
  (§3.7). Two consequences: the runner must treat "exited 0 but wrote nothing"
  as a failure, and any per-voxel escape hatch toggles `LPS`, not `FILPS`.
- LCModel is already invoked **one voxel at a time** (`n_col=1, n_row=1`) despite
  the control file supporting `NDCOLS`/`NDROWS`. Average-then-fit is therefore the
  same writer and same parser with a different FID — close to free.
- Replace the `$$MISC` character-position parsing with a regex. The current code
  walks character offsets and aborts on mismatch; it will break the first time a
  field width shifts.

### 3.7 Outputs

Primary deliverable is the **per-anatomy `.PS` from LCModel**, not the table.

**Anatomical sums replace the 9× 3×3 blocks** used in the AC/DC proposal figure.
A 3×3 block is an arbitrary geometric division that straddles tissue boundaries,
and by the manual's own numbers buys ~1.15 effective samples — almost no
averaging gain for real partial-volume cost. Anatomical sums are larger, respect
structure, and make the tissue weighting meaningful rather than diluting.

- `LPS`/`FILPS` on for regional fits; per-voxel `.PS` **off by default** with an
  escape hatch for named subvoxels when chasing a gate failure.
- Expose `PPMST`/`PPMEND`, `SUBBAS`, `NEACH` in config.
- **Stamp `TITLE`** with region, `n_voxels`, `effective_voxels`, and recon
  parameters including whether the optional final ECC was applied. LCModel
  prints it at the top of the page — every plot becomes self-documenting.
- The regional plot is the diagnostic for whether ROI combination worked:
  imperfect alignment shows as **structured residual under the peaks**, not as a
  worse CRLB. First thing to look at when the two estimators diverge.
- **Ghostscript conversion** → PNG (GUI, DPI in config) and PDF (manuscript).
  LCModel writes landscape, so explicit page/rotation handling, not defaults.
  Assemble regional PDFs into one multi-page file per study.
  Keep conversion a **separate post-step** so missing Ghostscript degrades to
  "you have `.PS` but no previews" rather than failing the run.
  Verify Ghostscript on svid3 (sparse install) as well as the Mac.

**Saved per region** (phase 1):

```
<out_root>/<exam>_fits/
  <exam>_<region>.RAW          # exact LCModel input (~220 KB text)
  <exam>_<region>.CONTROL      # exact parameters used
  <exam>_<region>.tab
  <exam>_<region>.csv
  <exam>_<region>.PS
  <exam>_<region>.pdf / .png
  <exam>_<region>_weights.csv  # col,row,tissue_frac,weight,included,exclude_reason
  <exam>_results.csv           # per-study results table (both estimator paths)
  <exam>_fits.pdf              # multi-page assembly
  <exam>_fits_manifest.json    # recon params, out_root, basis checksum, LCModel version
```

The `.RAW` makes every regional fit re-runnable without touching the recon. The
**weights CSV is the irrecoverable one** — the combination is a derived product,
and "which subvoxels went into this putamen number, at what weights, and why were
the others excluded" is a question that will be asked. It also makes
`n_excluded_quality` decomposable per region, pairing with the explicit gates in
§3.2. Auditable, diffable, greppable — build this before any graphical
equivalent.

These `.RAW` files are also the natural unit for the bias study (§3.11): a
forward-modelled simulation writes region `.RAW`s in the same format and runs
through the identical fitting path, so simulation and pipeline share code rather
than diverging.

- Output location: `<out_root>/<exam>_fits/<exam>_<region>.pdf`, keyed on the same
  region token as the results row.

**Output root resolution (GUI and batch).** `GUI_out/` is a *default*, not a
literal. The root must be:

- settable from the TOML, so a batch config is self-describing;
- overridable from the CLI, so a loop can redirect per study without rewriting
  configs;
- resolved once and recorded in `<exam>_fits_manifest.json` alongside the recon
  parameters — a result copied out of context otherwise loses its provenance.

The per-study directory structure is **identical in both modes**; only the root
varies. Nothing downstream needs to know which mode produced a result, and a
batch run can be pointed at a GUI output tree to top it up.

**Clearing is scoped to `<out_root>/<exam>_fits/`, never to the root.** Stale
plots from a previous gate setting must not sit beside fresh ones — but a batch
loop clearing the root would delete the previous study's output. This is the
failure that costs a re-run of the whole batch.

**Results CSV is per study**, written into the study's own directory. A study
failing mid-loop cannot corrupt a shared file, and a partial batch leaves every
completed study intact and readable. Multi-study aggregation is a separate step,
deferred to phase 2 (§3b).

### 3.8 UI

- New **Recon tab** producing the intermediate (ZF factor, ECC on/off, reference
  low-pass width, extrapolation rule, optional final ECC flag, Fermi flag, output
  root). These apply to both estimator paths and don't belong in the Gates box.
- Average-then-fit is a **checkbox on the Segmentation tab**, not a separate page
  — it depends on gate results, which depend on the per-voxel fits.
- **Cache boundary is what makes the checkbox work.** Cache per-voxel fit results
  keyed on study + recon parameters. Changing a gate threshold must not
  re-run 81 fits — it changes only which subvoxels enter the combination, hence
  only the cheap regional fits. Get this wrong and the UI question returns as a
  symptom.
- **Disable, don't hide**, for CSV-only legacy studies, with the reason shown
  ("requires P-file") — same pattern as the interp-factor control reading
  `unknown`.
- Everything on the Recon tab must round-trip through Load/Save config. Recon
  parameters outside the TOML mean two studies processed months apart aren't
  comparable — and the randomization seed is one of those parameters.

### 3.9 Input paths

- Keep **both** external-CSV and computed-CSV paths in iteration 1. The legacy
  path is the reference for validation, not just backward compatibility.
- When both a P-file and CSV are present: during migration, run both and compare;
  afterwards, recon and ignore the CSV, with comparison behind a flag.

### 3.10 Coil combination — prewhitening (follow-on)

Independent of the spatial work, and a free SNR gain the current recon leaves on
the table.

**Do not apply randomization across coils.** The two correlations are different
in kind. Spatial correlation is *artificial* — 81 subvoxels interpolated from ~20
independent measurements — and randomization survives there only because it meets
signal that is either phase-matched to it (early times) or absent (late times).
Inter-coil correlation is *physical*: each channel is a real measurement, and the
signal carries a specific inter-coil phase relationship from the sensitivity
profiles that must be preserved for coherent addition. Randomizing per-coil phase
destroys that at every time point, and there is no tail where it is free because
the combination applies across the whole FID.

**The correct fix is prewhitening**, which is lossless and optimal: Roemer
combination with weights ∝ `Ψ⁻¹s`, where `Ψ` is the coil noise covariance. The
current recon weights by `|first FID point|²` with per-coil zero-order phase —
the right *form* (magnitude-weighted matched filter, phase-aligned) but it ignores
`Ψ` entirely.

**Target hardware is a 32+ channel AC/DC coil**, which changes the calculus from
the 8-channel case:

- **Gain is larger.** It scales with channel count and inter-element coupling; a
  dense 32+ array has more neighbours per element and stronger coupling. Plausibly
  10–20% rather than the few percent an 8-channel knee coil would give.
- **Cost does not scale.** A single fixed linear transform applied once at the raw
  stage.
- **`Ψ` is well conditioned.** 32×32 from ~2000 tail time points × ~20 independent
  voxels ≫ 32 samples per parameter.
- **Check the skipped frame first.** The MATLAB reader takes `matrix_size²+1`
  frames per coil and discards one. In GE CSI P-files that extra frame is commonly
  a baseline/noise frame — if so, it is an exact per-channel noise realization,
  strictly better than scavenging the FID tail, and requires no estimation code at
  all. **Verify before building an estimator.**
- **Fallback estimator:** prefer the far off-resonance *spectral* region (10–24
  ppm, verified signal-free in §2.4-era analysis) over the FID tail. Noise is white
  in t so the covariance is identical, but the spectral region is guaranteed clean
  even with 5% residual water retained by design.
- **Data volume:** ~270 MB of complex data per P-file (32 × 257 × 4096 × 8). The
  reader needs chunking, not a single `fread`.
- **Consider PCA coil compression** to ~8–12 virtual channels *after*
  prewhitening. SNR-lossless when done in that order, and it speeds everything
  downstream.

`Ψ` can otherwise be estimated as `Ψᵢⱼ = ⟨nᵢ(t)nⱼ*(t)⟩` over the FID tail,
t > ~400 ms, where §2.5 established the envelope is flat and signal is gone.

*For completeness:* prewhitening is not available spatially. The spatial
covariance is rank-20 for 81 voxels and cannot be inverted; attempting it just
returns the acquired grid, which is the honest statement that the information was
only ever 20-dimensional.

**Stage ordering:** prewhiten → coil combine → zerofill → ECC → randomize.
Randomization must come after combination (needs the inter-coil phase
relationship intact) and after the spatial FT (it is per-subvoxel, hence image
space).

**Open assumption this exposes.** The current combination computes weights *per
voxel* in image space, so the combination is spatially varying, which makes the
combined noise non-stationary and can modify the inter-voxel correlation.

**At 32+ channels this is no longer a minor concern.** Sensitivity profiles are
far more localized than with 8 channels, so the per-voxel weights vary much more
sharply across the FOV. Every `N_eff` number in §2.2 assumes stationarity. Cheap
test: apply a smoothly varying per-voxel weight to the simulated noise in the
harness, with a spatial scale matched to a 32-channel array's sensitivity
variation, and see whether `N_eff` moves.

### 3.11 Bias study (gates the optional final ECC)

> **STATUS: RUN, 2026-08-06.** All three arms complete, ~2500 LCModel fits.
> **`docs/bias-study-summary.md` is the readable summary** — start there; this
> section is the detail and the caveats.
> Results are below; everything from *"Bias, not CRLB"* onward is the original
> design, retained because the rationale still governs how the numbers are read.
> Where a design assumption was overturned by the build it is marked inline.

#### Results

**Reproduce:**

```bash
mrsi-truth --data-dir <study> --out-dir <dir>
mrsi-bias grid --truth <dir>/<scan>_sum.COORD --out-dir <bias>   # visual QC first
mrsi-bias arm1 --truth ... --out-dir <bias>
mrsi-bias arm2 --truth ... --out-dir <bias>
mrsi-bias arm3 --truth ... --out-dir <bias> --data-dir <study>
```

`arm3` needs the study as well, since its independent variable is the measured
field map. **Defaults reproduce the runs these results come from** — where a
conclusion depends on a setting the flag exists and its default is the one that
was used, so a re-run reproduces rather than re-explores. `--replicates 0` is
refused: a noiseless fit is not a null test.

##### What had to be true before any arm was believed

Each of these caught a real defect, and each is now a test:

| check | outcome |
|---|---|
| recon transparent to a uniform phantom | +0.00 % — but see below |
| fit alone returns the input at S/N ≥ 70 | passes (NAA ≤ 2 %, Glu ≤ 3 %) |
| ECC inert when there is nothing to correct | passes, given realistic water |
| flat B0 gives arm 3 no trend | passes — and it is what carries arm 3 |

- **The forward transform was wrong.** `image_to_kspace` is not the inverse of
  `kspace_to_image` — it is a different step in the same chain — so the recon
  applied `fft` four times instead of cancelling and a point object at (6,6) came
  back at (7,0). **A uniform phantom structurally cannot detect this**, so the
  original "+0.00 % transparent" result was true but vacuous. Fixed by
  `image_to_acquired_kspace`, with the round-trip identity this plan listed as a
  unit test and that had never been written. **A uniform phantom validates the
  spectral path only; every spatial claim needs a non-uniform test.**
- **Never run the null test noiseless.** With no noise the spline overfits and
  invents a residual (Glu +5.4 %, Gln +42.6 %) that vanishes at the SNR the truth
  was fitted at. ≥ 8 realisations at a stated S/N, always.
- **The non-metabolite composite must be scaled into the metabolites' units.**
  On the basis route the two sources are not commensurate and the composite
  silently fell to **2 % of peak instead of 35 %** — a phantom with no MM, no
  baseline and nothing for the fit to trade against, which is where the bias
  lives. Matched on integrated signal (`fid[0]`), not peak height.
- **ECC needs both its inputs simulated**, or it is inert by construction:
  per-voxel static offsets (`b0_offsets`, SD **3.55 Hz** from ECC's own linear
  term — the phase map's 2.21 Hz is a different statistic and under-estimates the
  gain) *and* the transient (`eddy_transient`, taken from `ecc_phase` with the
  linear part removed; **mostly spatial** — 0.96 rad in a typical voxel against
  0.31 rad common, τ = 40 ms). With both, the phantom reproduces the benchmark:
  **5×5 sum S/N gain 1.38× against 1.41× measured**, and the gain is on the sum
  rather than the voxel, which is the real data's signature.

##### Corrections to the design assumptions above

- **Item 4's "5 % residual water" is far too little.** Measured window is
  **8×–60× the tallest metabolite peak**: below 8× ECC estimates its phase from
  the composite's 4.3 ppm edge instead of water and the fit collapses (1× → 24 %
  worst error, 0.3× → 100 %); above 60× the water tail reaches into the fitted
  range and NAA moves. `testcsi53` runs **11–26×, median 16×** — mid-window, so
  the by-design residual water is well chosen. 20–50× is the optimum if it is
  ever a free parameter.
- **The "non-metabolite shape does not matter" claim held; its amplitude does
  not.** See the 2 %-vs-35 % defect above.
- **Water is only 1.6× broader than the metabolites**, not the 3.2× a textbook
  80 ms T2 implies: measured Lorentzian **2.0 Hz, T2 = 159 ms**. And ECC's usable
  window tracks the shim, ρ(FWHM, water 1/e) = **−0.91** — water is usable to
  390 ms below 0.030 ppm against 92 ms above 0.060, i.e. 17 % of the readout
  today and ~48 % at AC/DC-quality linewidth. **So ECC should work markedly
  better on AC/DC data**, a prediction the project can test.
- **The narrow arm cannot come from a `.COORD` truth.** Those curves carry the
  study's own 0.0565 ppm and apodisation only broadens; selecting the sharpest
  sub-voxels bottoms out near 0.036 ppm and costs the composition. Metabolites
  are built from the **`.basis`** instead, so one truth covers 0.02–0.09. The
  floor is then the **grid**, 0.0187 ppm at 4096 points / 5 kHz — which is also
  why the sharpest observed sub-voxel sits at 0.019 ppm. That is spectral
  resolution, not a well-shimmed voxel.
- **The 5.11-vs-6.13 Hz linewidth acceptance test was superseded**, not passed:
  linewidth is now set directly by an incremental Gaussian to a measured target
  (0.06 → 0.0619, 0.07 → 0.0714, 0.09 → 0.0929), so the budget is an input rather
  than a prediction. **T2\* is shared between metabolites and MM/Lip** (RH) — the
  swept Gaussian applies to the composite too; broadening metabolites alone was
  worth −22 % on Glu.

##### Arm 1 — SNR × linewidth, crossed

7 linewidths × 5 noise levels × 2 recon conditions × 8 realisations, two
estimators per recon. **Three metabolites, three different failure modes:**

- **Glu bias is a function of S/N almost alone.** All seven linewidth curves
  collapse onto one locus: **+48 to +52 % at S/N 3–7, +15 to +20 % at 12–20,
  +6 to +9 % at 33–51, −1 % at 100.** Linewidth acts through its SNR cost.
- **MYO is the opposite — linewidth almost alone.** The 0.09 ppm curve sits at
  −34 to −46 % at *every* S/N, offset ~35 points from 0.02 ppm.
- **NAA is robust to both**, within ±6 % everywhere.

**RH's prediction that average-then-fit is less biased holds.** 5×5-sum total
bias as a fraction of the single voxel's, in tCr units: 0.27 / 0.28 / 0.31 /
0.32 / 0.56 / 0.58 / 0.71 across 0.02 → 0.09 ppm.

**But not for a reason special to the estimator.** Binned by *achieved* S/N the
two lie on the same curve (Glu +12.6 % vs +12.9 % at S/N 22; +8.9 vs +10.6 at
33), so the advantage is entirely *averaging moves you along the bias-vs-SNR
curve*. That sharpens the prediction into something actionable: **any route to
higher SNR buys the same reduction, and fit-then-average structurally cannot,
because averaging after the fit removes variance and not bias.** The phantom is
uniform, so Jensen's gap is zero by construction and this is the SNR-dependence
alone — exactly the mechanism RH identified from the single-voxel work.

⚠️ **The summed-bias readout must be in tCr units** (`sum |measured − truth|`),
not percent-of-own-truth. Everything is already a ratio to Cre+PCr, so an
absolute difference weights each metabolite by the signal it carries; a
percentage total divides by each metabolite's own truth and a component at 1 % of
tCr contributes a hundred times what NAA does for the same spectral error. **Cre
and PCr are excluded** — their ratios sum to exactly 1.0, so counting both
double-counts one degree of freedom, and it is the Cre/PCr split that is not an
endpoint here.

##### Arm 2 — Glu titration

7 scale points × 2 linewidths × 5 noise levels, both estimators, B0 dispersion
and eddy transient throughout. **Item 3's question answered: there is no
non-linearity.** Curvature over the swept range is ≤ 0.081 everywhere and
≤ 0.035 for the 5×5 sum.

**But the slope is SNR-dependent, and that is the finding.** Single voxel at
0.05 ppm:

| S/N | slope | intercept | R² | bias at reference |
|---|---|---|---|---|
| 63 | 1.136 | −0.065 | 0.987 | +5.1 % |
| 31 | 0.982 | +0.066 | 0.949 | +6.9 % |
| 16 | 0.894 | +0.123 | 0.897 | +5.5 % |
| **7** | **0.750** | +0.283 | 0.700 | +12.1 % |
| **3** | **0.747** | +0.405 | 0.453 | +27.8 % |

**At S/N ≤ 16 a true 10 % group difference in Glu reads as 7.5–8.9 %.** The
intercept rises to compensate, so the *value* at the reference composition stays
roughly right while the *differences* shrink — which is the worse failure for a
comparative pilot, since an offset cancels in a group comparison and a slope does
not. `testcsi53` runs S/N 6–8 per voxel and `testcsi25` 3–5: **this is the
operating regime, not the tail.** The 5×5 sum holds 0.831 at S/N 10 where the
single voxel is down to 0.750 by S/N 7.

This is the design's "constant offset vs concentration-dependent slope" question,
and the answer is **the slope**, mediated by SNR rather than by concentration.

**Crosstalk is clean except Gln.** Slope of each metabolite against Glu input, in
tCr per tCr: NAA −0.014, MYO +0.009, GPC +0.003, Tau +0.010, Cre/PCr ±0.005 —
all negligible. **Gln is −0.024 at S/N 110 worsening to −0.091 at S/N 3** (11 %
low across the sweep at high SNR, 42 % at low). Glu+Gln tracks Glu at
+1.05/+1.00, so **Glx is protected exactly where Glu is not** — the two are
trading, which is what the +0.17 correlation in the real data already hinted at
and which cuts against the "report Glu, not Glx" reasoning below when SNR is low.

##### Arm 3 — bias vs local shim quality

4 map amplitudes × 2 noise levels × 6 realisations × 9 blocks. The phantom gained
`extra_gaussian_hz` (per-voxel T2\*, from the within-voxel spread) alongside
`b0_offsets` (the between-voxel spread) — the two statistics doing their two jobs.

✅ **The disqualifying test passes. Bias does not track local shim quality.**
ρ(local dispersion, summed bias) across the nine blocks ranges **−0.55 to +0.23,
all p ≥ 0.12**, and the sign is inconsistent and mostly *negative* — more
dispersion giving less bias, which is not a mechanism. Glu alone: ρ = −0.42,
p = 0.26, with the two extreme blocks giving +13.8 % (lowest dispersion) and
+0.9 % (highest), opposite to what a shim effect predicts.

🔑 **The flat-field control is what settles it.** At map ×0 the between-block
bias spread is 0.283 (low noise) and 0.723 (high), against a low-vs-high-shim
difference at ×1 of only **0.036**. The block-to-block variation is noise and the
shim contrast does not rise above it — so the effect is *bounded*, not merely
unmeasured.

⚠️ **The amplitude sweep (×0 / ×0.5 / ×1 / ×2) is knot-confounded** — knots run
62–100 at ×0, 48–84 at ×1, 25–35 at ×2 — and must not be read as a
shim-amplitude effect. With n = 9 blocks the power is limited; this bounds the
effect rather than excluding it.

##### The knot-branch rule, which the study had to learn

**LCModel's knot count tracks linewidth at ρ = −0.96 and the fit is bistable
across branches, so any recon condition that changes linewidth also moves the
knot count — and the branch change can swamp the effect under study.** Post-ZF
ECC narrows the 5×5 sum (FWHM 0.044 → 0.037), pulling knots 41 → 64, and made ECC
look **39 % worse** on summed bias despite a 1.38× SNR gain. Refit with the
baseline stiffened until both conditions land on 20 knots and the sign reverses:
**ECC is 10 % better**, which is what its SNR gain predicts.

##### The ECC knot shift is caused by ECC and cannot be matched away

The obvious repair — refit both conditions at a `DKNTMN` that lands them on one
knot count — was tried and **should not be used**, for two reasons.

**It costs more than it fixes.** The only setting where the counts agreed was
`DKNTMN` 0.25, which the table below shows is the worst of the six for absolute
bias and which carries 27 points of SNR-driven total bias against 7 at 0.02.
Matching there trades a branch confound for a larger one.

**And the shift is not a nuisance to be held fixed — it is part of what ECC
does.** Apodising the narrower condition up to a common width (so both are
fitted at `DKNTMN` 0.02, no spline stiffening) leaves the counts still apart:
over 72 no-ECC/+ECC pairs of 5×5 sums, **`knots(ECC) − knots(no-ECC)` is
positive in 100 % of pairs, mean +12.5**, while only 65 % of those pairs are
actually narrower with ECC. The knot difference therefore does not follow the
linewidth difference — within pairs the correlation is **+0.82**, the *opposite*
sign to the global rho(FWHM, knots) = −0.96 that would explain it. ECC adds
knots whether or not it narrows the line.

The mechanism that fits: ECC's phase estimate is itself noisy (§ the water
window is 17 % of the readout), so applying it leaves residual structure the
spline must follow. That is a real consequence of the correction, not an
artefact of how it was fitted.

**So the honest reading of the ECC arm is the unmatched one at `DKNTMN` 0.02:
post-ZF ECC makes the summed fit worse (+39 % on summed bias) when there is no
eddy-current transient for it to remove, and the cost shows up as baseline
complexity.** With a measured transient present the same comparison is +1 %,
i.e. the gain offsets the cost. Neither number should be quoted without the
other, and the earlier "at matched knots ECC is 10 % better" is withdrawn — it
was obtained by making the spline too stiff to respond to the very effect.

**The same argument applies to arm 3's amplitude sweep** (knots 62-100 at ×0,
48-84 at ×1, 25-35 at ×2). Scaling the field map changes the linewidth, which
moves the knots; holding them fixed would undo the manipulation. That sweep is
**not separable** and stays unquotable, which does not affect arm 3's actual
result — the disqualifying test is the *within*-scale comparison across blocks,
carried by the flat-field control.

⚠️ **`DKNTMN` 0.25 is diagnostic scaffolding, NOT a recommendation.** Read the
no-ECC column of that same refit: summed bias is **0.579 / 0.673 / 0.700 /
1.072** at `DKNTMN` 0.02 / 0.10 / 0.15 / 0.25 — **monotonically worse as the
spline stiffens, and best at the shipped 0.02.** Both conditions at 0.25 are
worse than either is at 0.02; all that changed is that they landed on the same
branch so their *difference* became readable. The arm-1 diagnostic says the same:
stiffening to 0.15/0.30 took Glu from +34.4 % to +46.6 % and +52.4 % at S/N 20.

This **agrees with the creatine study** — Figure S2, *"a heavily constrained
spline at dknmtn = 1.00 introduces baseline dependent bias… selection of high
dknmtn values is not recommended"*, and Table S2, which sets `DKNMTN = 0.02`.
There is no conflict on this point; an earlier summary of the table implied one.

##### Total metabolite bias vs SNR across `DKNTMN` — reproduces Figures 2 and 7

The creatine study's form of the question, and the one this study had left open.
Single-voxel spectra at 0.05 ppm refitted at six baseline stiffnesses, so the
**only** variable is the parameterisation. Signed total over the scored set,
``(sum measured − sum truth)/sum truth`` — negative means the spline has taken
metabolite signal, positive means the metabolites have absorbed baseline:

| `DKNTMN` | knots | S/N ≤5 | 5-9 | 9-15 | 25-45 | 45+ | **span** |
|---|---|---|---|---|---|---|---|
| **0.02** | 38 | **+5.4** | **−1.1** | **−1.8** | **−1.7** | **−1.2** | **7.2** |
| 0.05 | 38 | +20.4 | +16.6 | +13.3 | +4.0 | −0.9 | 21.3 |
| 0.10 | 38 | +26.9 | +21.6 | +14.4 | +4.9 | −0.8 | 27.7 |
| 0.15 | 31 | +27.9 | +22.6 | +15.5 | +6.5 | −0.2 | 28.1 |
| 0.25 | 20 | +28.2 | +23.4 | +17.9 | +8.9 | +1.1 | 27.1 |
| 0.50 | 11 | +24.3 | +21.2 | +17.9 | +12.1 | +7.5 | 16.8 |

🔑 **At `DKNTMN` 0.02 the total metabolite bias is essentially flat in SNR — a
7.2-point span against 21-28 for every stiffer setting, i.e. about 4x more
immune.** That is Figure 7's relative immunity to SNR, and it is a property of
0.02 specifically, not of LCModel. `sum |bias|` agrees independently: 0.02 is
the lowest at every SNR bin (2.367 / 1.759 / 1.257 / 0.813 / 0.490 in tCr
units, against 2.8 / 2.2 / 1.8 / 1.4 / 1.2 at 0.25). That is Figure S3.

**The mechanism runs opposite to the intuition that a flexible spline steals
signal.** The bias at stiff settings is **positive** and grows as SNR falls: a
spline that cannot follow the baseline leaves the metabolites to absorb it, and
how much they absorb depends on the noise. At 0.02 the spline takes the baseline
properly and the metabolites are left alone, so the total barely moves. This is
the same trade §3.11's phantom needed the non-metabolite composite restored to
show at all — with the composite at 2 % of peak instead of 35 %, none of this
would have appeared.

**Practical consequence: keep `DKNTMN = 0.02`, and treat it as load-bearing for
the SNR-dependence results rather than as a formatting detail.** The arm-1 and
arm-2 SNR curves are all at 0.02; at any stiffer setting they would carry an
extra 20-28 points of SNR-driven total bias on top.

##### PCr/tCr is out of this phantom's reach

Arm 1 has PCr/tCr swinging **+48.6 % to +5.4 %** across the S/N range — the
largest span of any metabolite (43.6 points), with Cre mirroring it (−39.5 % to
−4.4 %) since the two sum to 1 by construction. That appears to contradict the
creatine study's Figure 7 and its relative immunity to SNR. **It does not: the
two are not measuring the same quantity.**

Ruled out by measurement, not argument:

* **The MM30 prior** — adding Table S2's simulated 3.00 ppm macromolecule leaves
  the span at 40.5 against 37.2 without it. No effect. (Table S2's
  `NSIMUL=14`/`CHSIMU(14)` is `FATAL PARSIM 14` on *this* basis; the slot index
  is basis-specific and `control.MM30_CHSIMU` carries the one that works here.)
* **Linewidth** — the span is 33-55 points at every setting from 0.02 to
  0.09 ppm with no trend, so it is not simply that the 0.005 ppm CH3 separation
  is unresolved at the broader ones.
* **The shift priors** — `DEFAULT_SHIFT_DAMPING` already pins Cre and PCr
  exactly as Table S2's `NSDSH`/`ALSDSH` do.

What remains is the truth itself. **The phantom's PCr/Cre split comes from the
`.COORD` of the 9x9 sum fit** (Cre 415, PCr 337 → PCr/tCr 0.448), made on MRSI
data at 0.048 ppm with the shipped control — conditions under which the split is
not identifiable. The phantom puts in an arbitrary split and measures that it
does not come back. The creatine study establishes it with a single-voxel
acquisition, temperature-calibrated shifts (Table S3) and its own basis, none of
which this phantom reproduces.

**Do not read any PCr or Cre number from this study.** The scored set already
excludes both as denominator components; this is a second reason to keep it so.

The real study is **not** knot-confounded — `testcsi53` gives 35.4 knots without
ECC against 35.1 with, and the ratio changes are stable across baseline stiffness
(Glu +2.1 % at `DKNTMN` 0.02, +2.8 % at 0.25). **The §3.11 cheap preliminary
stands.** It was the phantom's summed spectra, far narrower than any real voxel,
that crossed a branch. `arm1.knot_branch_check()` flags any pair differing by
more than 5.

Same run, worth keeping: **absolute Glu/tCr on real data moves 0.859 → 1.184
(+38 %) between `DKNTMN` 0.02 and 0.25 while the ECC difference stays +2–3 %.**
Differential comparisons are robust here; absolute concentrations are not.

##### What this means for the pilot

1. **The headline is arm 2's slope compression, not the absolute bias.** Absolute
   Glu is biased tens of percent at per-voxel SNR, but an offset cancels in a
   group comparison and a slope of 0.75 does not. This argues for the **regional
   (average-then-fit) endpoint on bias grounds**, not only on precision.
2. **Arm 3's null is what the pilot needed** — a shim difference cannot
   manufacture a group difference in Glu, so §3.11's fatal outcome is excluded to
   within the bound above.
3. **Prefer Glx where a robust endpoint is wanted at low SNR.** The Gln crosstalk
   is what makes Glu fragile, and Glu+Gln absorbs it.
4. **Report knot count with every condition comparison.** It is the one
   confound that produced a wrong sign during this study.

##### Not established

- **Net ECC verdict.** The phantom reproduces ECC's SNR gain but its bias effect
  is only clean at matched knots; the real-data benefit still has to clear the
  ~4 % cost of applying a noisy phase estimate.
- **Absolute accuracy.** Everything above is differential. Absolute
  concentrations move 38 % with a baseline setting.
- **Gates-on/off and inverse-variance weighting** were specified as arm-1
  conditions and never run.
- **0.03 ppm fits sit at 100 knots, apparently a ceiling** — quote the 0.05 ppm
  rows.

---

**Bias, not CRLB, is the endpoint.** Two reasons: %SD from these treatments is
not trustworthy (§2.4a, §2.4c), and CRLB thresholding is the wrong instrument for
studies where a metabolite is genuinely reduced (§3.2, Kreis). Bias also
sidesteps the noise-model validity problem entirely.

This is **not** the single-voxel simulation from MRM 95:1896 with extra steps.
The operation under test acts on interpolation *between* voxels, so:

1. **Forward-model spatially.** Metabolite concentration maps → per-voxel spectra
   from the basis → k-space at the acquired matrix → noise → the real recon.
   Ground truth is the input concentration map. Do not generate per-voxel spectra
   independently.
2. **Use real B0 maps, not synthetic gradients.** The effect scales with
   inter-voxel frequency dispersion. Take HOS phase maps from actual studies and
   treat field steepness as the primary sweep. **The disqualifying result is bias
   that varies with local shim quality** — that means a systematic differing
   between brain regions and between subjects, far worse than a constant offset.
   This is the single most important question the study answers.
3. **Titrate, don't spot-check.** Fit slope and intercept per condition. Constant
   offset vs concentration-dependent slope are different failure modes and only
   the second is fatal for dynamic studies. Repeat at two or three field
   steepnesses to see whether the slope itself moves. **The endpoint is Glu, not
   PCr/tCr** — see "Choosing the titrated species" below.
4. **Keep 5% residual water in the model.** It is the ECC reference — a
   simulation without it cannot test the thing under test. Its phase must follow
   the same B0 map as the metabolites. **Satisfied at the basis level**: the
   basis in use is primarily experimental and carries residual water by design.
   ⚠️ **Superseded — 5 % is far too little.** The measured window is 8×–60× the
   tallest metabolite peak and the studies run 11–26×. See Results.

Conditions: ECC-ZF (reference), ZF-ECC, ECC-ZF-ECC. Measure per-voxel bias and
ROI-combined bias separately — they can differ, since the combination is where
the decorrelation acts.

#### Phantom construction (RH, 2026-08-04)

**Ground truth from a fit to the average of the 9x9 array of `testcsi_test`.**
High SNR, and self-consistent with this scanner, sequence and basis — so no model
mismatch is smuggled in. Whatever bias produced those amplitudes is irrelevant
once they are *inputs to the simulator*: they become exact truth by construction.
That also bounds the claim — the study measures **recon-induced** bias only,
since the simulated data is exactly representable by the basis.

The non-metabolite signal (MM + spline baseline) is extracted from the same fit
and re-added. Its absolute *shape* does not matter under these control
parameters — `DKNTMN=0.02` holds the spline stiff (measured `alphaB` 0.016, ~2
inflections either way). That invariance is about shape, not amplitude.
⚠️ **The amplitude needs underlining**: on the basis route the composite
silently fell to 2 % of peak instead of 35 %, and a phantom with no
non-metabolite background cannot show the bias the study is about. See Results.

**Linewidth sweep (arm 1).** Total Voigt FWHM, in ppm:

    0.02  0.03  0.04  0.05  0.06  0.07  0.09

`0.04/0.05/0.06` were added to the original four because the coarse set stepped
straight over the range the data occupies — `testcsi53` runs a median of
**0.048 ppm** (0.019–0.096 across the grid) and its centre voxel **0.057**, both
of which fell in the gap between 0.03 and 0.07. A bias-vs-linewidth curve would
then have to be interpolated exactly where it is read. Implemented as
`sim/lineshape.py::VOIGT_TARGETS_PPM`, with the Gaussian solved per target
against the fixed 1.25 Hz Lorentzian (at 127.799 MHz/ppm: 1.80, 3.11, 4.41,
5.69, 6.98, 8.26, 10.82 Hz).

Two conventions the implementation had to get right, both of which change the
answer at these widths: linewidth is measured on the **absorption line**, since
the magnitude spectrum of a one-sided FID is ~1.7× wider than the Gaussian that
produced it; and the half-maximum crossings must be **interpolated**, since a
6 Hz line spans five 1.22 Hz bins and whole-bin counting underestimates by
15–25 %.

**Record the baseline parameterisation on every fit — it is an SNR-dependent
output, not a nuisance.** LCModel chooses its spline knot count per fit, and on
`testcsi53` that choice moves concentrations by ~7 %: a 0.026 % change in HZPPPM
flipped the centre voxel between 29 and 28 knots, taking FWHM 0.057 -> 0.067 and
every metabolite with it, at identical `Data shift`. RH's single-voxel bias study
found the same — knot count was the key variable.

Measured across the 81 sub-voxels of `testcsi53` (now parsed onto `TabResult`
and written into the regional manifest):

| | range | median |
|---|---|---|
| spline knots | 20-67 | 33 |
| `alphaS` | 3-410 | 100 |

and its drivers, by Spearman rho against knot count:

| | rho |
|---|---|
| FWHM | **-0.96** |
| S/N, raw | +0.47 |
| S/N, with linewidth held fixed | **-0.34** |

**Linewidth is the dominant driver; the apparent SNR effect is mostly mediated
through it** — narrow lines have both higher S/N and more knots — and once
linewidth is partialled out, higher SNR gives slightly *fewer* knots. In
observational data the two are confounded, which is precisely why arm 1 crosses
SNR against linewidth rather than sweeping either alone. Both must be reported
per point: a knot-count flip is otherwise indistinguishable from bias.

**Linewidth budget.** 1.25 Hz exponential apodisation for metabolite T2
(T2 = 255 ms), plus the observed B0 distribution for T2*. Checked against
`testcsi53`: intra-voxel B0 SD 1.87 Hz → 4.40 Hz Gaussian, which with the 1.25 Hz
Lorentzian gives a Voigt FWHM of **5.11 Hz** against the observed **6.13 Hz**
(0.048 ppm). The 1.0 Hz shortfall needs an intra-voxel SD of ~2.3 Hz to close;
the phase map is finer-resolution and likely smoothed relative to true
dephasing, and an experimental basis carries some width of its own. **Reproducing
6.13 Hz is an acceptance test on the simulator**, not an afterthought.
⚠️ **Superseded**: linewidth is now set directly by an incremental Gaussian to a
measured target, so the budget is an input rather than a prediction. And T2\* is
shared with the MM/Lip composite, which this paragraph does not say. See Results.

**The two B0 statistics do different jobs**, and `imaging/phase_stats.py` already
returns both: `sd_hz` **within** a voxel drives T2* broadening; `mean_hz`
**between** voxels is the frequency dispersion the recon interpolates across and
the only one ECC acts on. On `testcsi53` the between-voxel SD is 2.27 Hz
(peak-to-peak 12.0) and the within-voxel median is 1.83 Hz.

**These studies ARE focally shimmed**, with the scanner's high-order shims —
what the field map shows is the *residual* the HOS leaves, and reducing that
residual further is what the AC/DC project is for. An earlier note in this file
called a focally-shimmed dataset a missing prerequisite; that was wrong, and it
was blocking the study for no reason.

**The residual varies enough across one slab to be the independent variable.**
Measured over `testcsi53`'s nine 3x3 blocks:

| | span |
|---|---|
| local dispersion `sd_hz` | **1.49 - 3.59 Hz (2.4x)** |
| block `mean_hz` | −10.4 to −5.2 Hz (5.2 Hz across the slab) |
| per-sub-voxel `sd_hz` | 0.73 - 3.87 Hz (5.3x) |

So the disqualifying test — *does bias vary with local shim quality?* — is
answerable **within a single study**, using the nine blocks, which is exactly
the analysis item 3 asks for. No new acquisition is needed to ask the question.

**Arm 3 scales the measured map** rather than waiting for differently-shimmed
scans: x0 (flat, the null), x0.5 (an AC/DC-improved residual), x1 (as acquired,
post-HOS), x2 (a degraded shim). The map's *spatial structure* is real and stays
fixed; only the amplitude moves, so the sweep spans both sides of the present
shim. Real AC/DC data would then validate the x0.5 point rather than being a
precondition for having one.

**Arms.** A 5x5 of *identical* ground truth at the centre:

* **flat B0** — the null. Bias must come out at zero; if it does not, the chain
  is broken and nothing downstream is interpretable.
* **real B0 map** — the first active arm. The map is not a decoration on the
  uniform phantom; it *is* the independent variable, since a spatially flat
  object gives the operation under test nothing to act on.

**Embed the patch, do not leave an island.** A 5x5 of signal in an otherwise
empty FOV is a sharp edge in image space, so PSF ringing would dominate the
measured bias — an artefact of the phantom. Fill the acquired matrix with the
uniform object and measure only the central 5x5.

**Order of work, so the basis reader is not on the critical path.** Enabling
`LCOORD`/`FILCOO` makes LCModel write a `.COORD` holding the data, total fit and
baseline arrays: ground truth is then the fit, the non-metabolite signal is the
baseline, and **arm 1 needs no basis parser at all**. A reader is required only
for the titration, which scales one basis function independently.

**The simulation must enter the same code path as real data.** `reconstruct()`
currently starts from a P-file; the post-coil-combination spatial path (Fermi →
FFT → zerofill → ECC) needs to be callable on synthetic k-space, rather than
composing those functions separately — otherwise the study characterises a copy
of the recon. Coil combination is not under test, so a single combined channel
with noise matched to the measured tail σ is a fair simplification.

**GM/WM realism buys nothing** for the ECC arm and is deliberately out of scope;
see the estimator section below for where heterogeneity *is* needed.

#### The metabolite CRLB gate is off (2026-08-05), and gating is a study condition

§3.2 argued from Kreis that CRLB thresholding is the wrong instrument when a
metabolite may be genuinely reduced. Measured on both studies, it is worse than
that: gating on the metabolite under study selects on **the quantity being
measured**, because `%SD = SD/value` means a larger fitted value passes more
easily for the same absolute uncertainty.

| | rho(ratio, %SD) | mean ratio kept | rejected | selection |
|---|---|---|---|---|
| `testcsi53` Glu | −0.74 | 0.963 | 0.442 | **+118 %** |
| `testcsi53` Glu+Gln | −0.71 | 1.243 | 0.615 | +102 % |
| `testcsi25` Gln | −0.91 | 0.814 | 0.267 | **+205 %** |
| `testcsi25` NAA | −0.68 | 0.899 | 0.332 | +171 % |

Removing it moves ROI means by up to **−36 %**, always downward, and recovers
24–38 % more reportable rows; the median well-determined row does not move at
all. `Gates.metab_crlb_limit` therefore defaults to `None`. The **denominator**
gate stays — dropping it moves means 4–14 %, and it is legitimate selection,
being independent of the metabolite under study. Tissue% and the optional gm%
gate are unaffected and, being known before fitting, are the only ones that
could ever skip a fit (worth 14–20 % of the grid; the denominator gate still
requires every in-structure sub-voxel to be fitted).

**The estimator comparison was confounded by this.** `combine_regions` never
gated on the metabolite; the per-voxel path did. Matching them on `testcsi53`
takes the gap from +2.9 % (mean-of-ratios larger in 56 % of rows) to −0.9 %
(47 % — a coin flip), so what was attributed to Jensen's inequality was
substantially the gate. On `testcsi25` the gap survives matching, so the
attribution is not simply wrong. `_compare_estimators` now re-aggregates the
per-voxel side without the metabolite gate whenever one is set, so the
comparison cannot be confounded again.

**Would SNR have been the better gate? Measured: every quality proxy is
confounded with the value.** RH's instinct — averaging low signal with full
noise should not help — is borne out: scatter about the ROI centre roughly
doubles in the low-SNR half (Glu+Gln 0.388 vs 0.152 on `testcsi53`,
rho(SNR, |r − median|) −0.19 to −0.39). But no available quality measure is
independent of the metabolite:

| candidate | rho with the ratio | why it is not clean |
|---|---|---|
| metabolite %SD | −0.53 to −0.91 | `%SD = SD/value` — it *is* the value |
| LCModel S/N | +0.10 to +0.45 | computed from the tallest peak, usually NAA |
| measured noise sigma | +0.31 to +0.72 | tracks coil sensitivity, which tracks signal |
| FWHM (§3.2's proposal) | −0.45 to −0.71 | broad lines sit where the ratio is low |

They agree because voxel quality is spatially structured and so is the ratio.
**Weighting inherits the problem**: weighting by a value-correlated quantity
pulls the mean exactly as gating on it does.

**A third mechanism at the fringe: chemical shift displacement (RH).** Separate
from noise dilution, and separate from composition. Each metabolite is selected
from a volume displaced by `Δf / BW` of the box dimension, so the numerator and
denominator of a ratio come from **partially non-overlapping volumes**. For this
prescription (45 x 50 mm box, 5 mm sub-voxels, 127.8 Hz/ppm), relative to
Cre+PCr at 3.03 ppm:

| | Δppm | Δf | shift @ 8 kHz | @ 12 kHz |
|---|---|---|---|---|
| NAA | −1.02 | −130 Hz | 0.81 mm (**16 % of a sub-voxel**) | 0.54 mm (11 %) |
| Glu | −0.68 | −87 Hz | 0.54 mm (11 %) | 0.36 mm (7 %) |
| Gln | −0.59 | −75 Hz | 0.47 mm (9 %) | 0.31 mm (6 %) |
| MYO | +0.53 | +68 Hz | 0.42 mm (8 %) | 0.28 mm (6 %) |
| GPC | +0.18 | +23 Hz | 0.14 mm (3 %) | 0.10 mm (2 %) |

(The bandwidth is not confirmed: `rhi_user20`/`user21` hold 8000 and 12000, which
are plausible excitation/refocusing values but unverified. sLASER's adiabatic
refocusing is why this is small at 3 T — with PRESS it would be several times
worse.)

**In the interior it cancels**: a uniform region displaced by 0.8 mm looks the
same. **At the box edge it does not** — one of the two volumes extends past the
selected box, so the ratio is biased by up to the displacement fraction, 10-16 %
for NAA/tCr and Glu/tCr. That is the same order as the effects being chased, and
it applies to exactly the fringe voxels the gate question is about.

Two properties make it useful rather than merely another confound:

* **It is pure geometry.** Distance from the PRESS boundary is independent of
  every measured value — the property `%SD`, S/N, sigma and FWHM all lacked. If
  a gate is wanted, *this* is the defensible one, and
  `recon/recon.py::press_mask` plus `MRSIGeometry` already have what it needs.
* **It is directional and metabolite-specific.** NAA and Glu displace one way,
  MYO and GPC the other, by known amounts. That is a signature no generic edge
  effect produces, so it can be confirmed rather than assumed.

**Implemented** in `sim/selection.py`, with 12 kHz as the in-plane refocusing
bandwidth (RH: refocusing defines in-plane; the excitation bandwidth applies to
the unresolved 10 mm slice, so its displacement is invisible). The forward model
applies a **per-metabolite** selection profile rather than one box for all —
without that the phantom cannot exhibit this bias at all, and an arm 3 finding no
edge effect would be uninformative. Overlaps are computed analytically, not
sampled: a 0.54 mm shift on a 10 mm acquired voxel is 5 % of a voxel, which a
binary mask would quantise away entirely.

**The fringe error is far larger than the per-voxel shift suggests**, because the
relative error scales as `shift / overlap`, and a voxel the box edge merely
clips has a small overlap. Ratio-to-tCr error from displacement alone, acquired
grid, this prescription:

| | interior | fringe (worst) |
|---|---|---|
| NAA | **0.00 %** | **38 %** |
| Glu | 0.00 % | 26 % |
| MYO | 0.00 % | 23 % |

Exactly zero in the interior — the cancellation is not approximate — and 13-38 %
in the ring the box edge cuts.

**And the analysed grid's outer ring sits on that edge.** The 9x9 analysed grid
is 45 x 45 mm at 5 mm sub-voxels; the PRESS box is 45 x 50 mm. The analysed
extent *equals* the box in x. So the outermost ring of reported sub-voxels is
precisely where this bias is largest — it is not a distant edge effect that the
analysed region happens to avoid.

This makes **overlap with the PRESS box the one principled gate**: it is pure
geometry, known before fitting, independent of every measured value, and it
targets a bias whose size and *sign per metabolite* are both predictable. The
figures above are on the acquired grid; zero-filling and the Fermi filter will
redistribute them, which is what the phantom measures through the full recon.

**The open question is whether "edge voxels read low" is composition or
measurement.** If edge voxels genuinely hold less metabolite, excluding them
redefines the ROI; if broad lines and low SNR make LCModel *underestimate*,
excluding them corrects a bias. Within-structure correlations mostly survive
(rho(FWHM, Glx) −0.63 thal, −0.64 put, −0.76 middle3x3, with two small-n
positives), which leans toward measurement but does not settle it.

**The phantom settles it, and this is now a first-class study output.** With
identical truth in every voxel, any ratio-versus-linewidth or ratio-versus-SNR
trend is *pure estimation bias* — no composition explanation is available. If
the trend is there, a linewidth or SNR gate is a bias correction and should be
reinstated on that basis; if it is not, both are selection and the denominator
gate alone is right. Test gating **and** inverse-variance weighting against the
same truth.

**Gating on/off is itself a bias-study condition (RH).** The phantom knows the
truth, so it can measure the selection bias directly rather than inferring it:
run each arm with the metabolite gate off (the default) and on, and the
difference *is* the gate-induced bias. In the uniform arm, where every voxel has
identical truth, any gated-vs-ungated difference is **pure selection** with no
other mechanism available — the cleanest possible measurement of it.

#### Choosing the titrated species: Glu, not PCr/tCr

PCr/Cr separation was the endpoint of the earlier single-voxel work. It is not
the primary goal in these subcortical studies, and the measured conditioning
says it would be the wrong probe here anyway. **Glu is the endpoint; Glx is
secondary; PCr/Cr is out of scope for this study.**

Measured on the gated sub-voxels of both studies (default settings, post-ZF ECC
on), plus the production reference voxel:

| | Glu | Gln | Glu+Gln |
|---|---|---|---|
| `testcsi53`, median %SD | **16** | 50 | 18 |
| `testcsi25`, median %SD | 26 | 48 | 25 |
| production reference voxel (16,16) | **15** | 89 | 22 |

* **Glx does not behave the way the usual argument assumes.** Reporting Glu+Gln
  is normally justified by the parts anti-correlating, so the sum is better
  determined than either. Here the errors are **positively** correlated,
  ρ ≈ +0.17: the observed absolute SD of Glx (2.08 / 1.77) *exceeds* the
  independent-error prediction (1.94 / 1.63). Glx **inherits** Gln's error
  rather than cancelling it.
* **Gln is not measurable per-voxel at all** — 48-50 %SD median, 89 % at the
  production reference. The 30 % metabolite gate excludes it almost everywhere
  (0-1 gated voxels across both studies), so any per-voxel Gln or Glx endpoint
  is computed on a severely SNR-selected subset.
* **This is visible in the preliminary below**: on `testcsi25` Glu moves −0.15 %
  when ECC is switched off while Glx moves −7.65 %, i.e. Gln carries the entire
  shift. The Glx sensitivity is Gln's ill-conditioning being pushed around.

**Two sweeps, not one.**

* **(a) Glu at fixed Gln** — absolute bias in the endpoint of interest.
* **(b) The Glu/Gln split at fixed Glx** — the separation question, and the true
  analogue of the PCr/Cr sweep. Answerable **only** on the SNR ladder below: at
  per-voxel SNR the split is undetermined before the recon touches it.

**Range is physiological, not 0→1.** PCr/tCr 0→1 was reasonable because both
endpoints are physically reachable. Glu → 0 is not, and LCModel's soft
non-negativity misbehaves near zero, which would contaminate the fitted slope
with an artefact of the constraint. The reference voxel gives Glu ≈ 9.7,
Gln ≈ 2.06 (institutional units), Glu/Glx ≈ 0.83. Sweep **Glu ±40 % about 9.7**
and the **split over 0.60-0.95**.

**tCr is exonerated as the reference for this operation** (see the preliminary):
Cre+PCr moves −0.6 to −0.7 % across the ECC switch against Glx's −5.8/−7.7 %, so
it can be held fixed as a control. The simulation should still report absolute
and ratio bias separately — decomposing the two is something only the simulation
can do — but the real data already says the numerator is where the action is.

#### Cheap preliminary — RUN 2026-08-04, and it does NOT clear ECC

Fit the same voxels with and without the optional final ECC and check whether
concentration *ratios* move at all; if they are stable, bias is bounded and the
full study becomes confirmatory rather than exploratory.

Run on both studies, restricted to sub-voxels passing the gates in **both**
conditions so gate-membership changes cannot confound it. Ratio change when
post-ZF ECC is switched **off** (median, IQR, % of voxels sharing the sign):

| metabolite | `testcsi53` (n=62) | `testcsi25` (n=51) |
|---|---|---|
| NAA | **+0.54 %** [+0.02,+1.62], 74 % | **−0.80 %** [−2.64,+0.24], 69 % |
| Glu | −4.04 % [−5.63,−1.67], 84 % | −2.72 % [−5.60,+1.35], 73 % |
| Glu+Gln | **−5.80 %** [−8.89,−2.63], 80 % | **−8.97 %** [−10.62,−3.24], 86 % |

**Ratios are not stable, so the full study stands.** Glu+Gln moves 6-9 % with a
consistent sign on both studies — the order of the biological effects the pilot
is powered for.

* **It does not say which condition is right**, only that they differ. Without
  ground truth that is unanswerable, which is what the forward model is for.
* **Precision is unchanged; the central value moved.** "Per-voxel fits are flat
  with and without ECC" (§2.4a, measured) was about %SD / FWHM / S/N and remains
  true. Accuracy and precision are separable here and only the first is at issue.
* **The effect tracks J-coupling.** Singlet-dominated NAA moves ≤1 %; the coupled
  multiplets move 3-9 %. A phase-only correction perturbs multiplet phase far
  more than a singlet — and this is a specific prediction the forward model must
  reproduce, which doubles as a validity check on the simulation.
* **NAA's sign differs between the two studies** (+0.54 % vs −0.80 %). Small, but
  that is the signature item 2 calls disqualifying. Two studies cannot establish
  it — the test is arm 3's nine 3x3 blocks, where local shim residual varies
  2.4x within one slab.
* Do **not** quote the raw signed-rank p-values (1e-3 to 3e-7). Neighbouring
  sub-voxels are spatially correlated — the whole §2.2 story — so voxel-wise *n*
  overstates independence. Effect size and sign consistency are the robust
  statements.

#### A second thing the study should adjudicate: which *estimator* is less biased

The study was scoped around ECC, but it can settle §3.1's open question at the
same time, since both paths now exist and take the same voxel set and weights.

**Prediction (RH, 2026-08-03): average-then-fit should win.** Fitting the
combined spectrum estimates the non-metabolite terms — macromolecules and
baseline — at the region's effective SNR rather than a single sub-voxel's, and
those terms are what metabolite estimates trade against.

**Partially supported already, and narrower than stated.** Measured on
`testcsi53` (per-voxel n=81 vs 6 regional fits):

| term | per-voxel %SD | regional %SD |
|---|---|---|
| MM09 | 26 | 20 |
| MM20 | 30 | 21 |
| MM12 | 45 | 36 |
| MM14 | 61 | 46 |
| MM17 | 40 | 30 |

* **MM is better determined regionally**, consistently ~1.3x.
* **But the gain is sub-linear in SNR.** S/N goes 6 -> 16 (2.7x); noise-limited
  %SD would improve by the same factor. Getting 1.3x says MM determination is
  only partly noise-limited — the rest is model mismatch, which averaging cannot
  fix.
* **The baseline is unchanged**: `alphaB` 0.016 both ways, ~2 inflections, and
  regional fits used *fewer* knots (32 vs 36). `DKNTMN=0.02` was already holding
  it stiff, so the baseline half of the mechanism is not operating here.

**The competing effect, which the study must separate.** The same averaging that
raises SNR also sums voxels with genuinely different MM content into one
lineshape. A regional fit then models a composite matching no single voxel —
a bias source the per-voxel path does not have, growing with heterogeneity.
So the honest form of the prediction is *MM/metabolite crosstalk falls, but
lineshape mismatch rises*, and which dominates is what the forward model has to
say.

**Two mechanisms, and they need separating.** It is tempting to think a phantom
with identical spectra in every voxel cannot distinguish the estimators. That is
true of one mechanism and false of the other:

1. **Jensen's gap** on the ratio (mean-of-ratios vs ratio-of-means) — vanishes
   exactly when between-voxel variance is zero.
2. **SNR-dependent bias in LCModel** (RH, from the single-voxel work) — does
   **not** vanish. Averaging raises SNR, so the two paths fit at different SNRs
   and carry different biases even when every voxel is identical. Averaging
   biased per-voxel estimates removes variance, not bias.

So a **uniform phantom is the cleanest arm for the estimator question**, not a
null: it switches mechanism 1 off and isolates mechanism 2. Adding heterogeneity
would confound them. Heterogeneity belongs in a separate, later arm that targets
mechanism 1 — and a two-level concentration step suffices there; GM/WM realism
buys nothing.

**What to measure, beyond ECC bias — the SNR ladder.** Hold ground truth exactly
constant and average 1, 3x3, 5x5, 9x9 sub-voxels, fitting each. That traces bias
against SNR directly, with the x-axis given honestly by the measured N_eff
(8.8 / 19.7 / 48.8 for 3x3 / 5x5 / 9x9 with linear ECC — so ~3x / 4.4x / 7x SNR
over a single voxel, against a per-voxel median S/N of 8). It is the direct
quantitative test of the prediction above, and it spans the range where the bias
would move. Keep B0 fixed across the ladder: the ECC arm wants the real map for
inter-voxel dispersion, the ladder wants only the voxel count varying, so the two
sweeps must not be collapsed.

**A third thing the same phantom measures: gate-selection bias.** If bias depends
on SNR and the CRLB gate preferentially keeps higher-SNR voxels, the
fit-then-average estimate is computed on an SNR-selected subset — a bias on top
of the per-voxel one. With identical truth everywhere, any difference between the
gated and ungated average is *pure* selection bias, cleanly separable. This
matters most for exactly the endpoint of interest: the 30 % metabolite gate
excludes Gln almost everywhere. Average-then-fit sidesteps it entirely by never
gating on the metabolite under study (§3.2's Kreis constraint) — a second
argument for it, independent of the non-metabolite-SNR one.

Note the MM/baseline numbers above are all **precision**, not bias. Only the
forward model, with a known input concentration map, can distinguish them.

---

## 3b. Deferred to phase 2

Explicitly out of scope for the first iteration, to avoid structural churn while
the core path is being established:

- **Multi-study aggregation.** Phase 1 writes `<exam>_results.csv` per study into
  that study's own directory (§3.7). Aggregation across studies is a separate
  read-only step that walks a set of output roots and concatenates, adding exam
  ID and the manifest's recon parameters as columns. Deliberately deferred: it is
  trivial once the per-study schema is stable, and building it early would freeze
  the schema before §3.3's open questions are settled. It must never re-run fits
  — if aggregation needs data that isn't in the per-study CSV, that's a signal the
  per-study schema is wrong, not that aggregation needs more powers.
- **Voxel-weight overlays on T1.** A continuous colormap of combination weight
  per subvoxel, per region, with acquired-grid boundaries drawn and excluded
  voxels hatched. Genuinely useful — a displaced or mirrored ROI is obvious in a
  picture and nearly invisible in a table of indices — but the weights CSV
  (§3.7) covers the audit requirement, and a graphic cannot be diffed. Best built
  *during* the geometry acceptance test if it is built at all.
- **FreeSurfer segmentation overlay** on the T1 slice. Separate figure answering
  a separate question (what the segmentation did, vs what the pipeline did).
- **Normalized grid-on-T1 spectral quality figure.** QC display showing spectral
  quality across the slice. Normalized traces are correct *here* precisely
  because the point is shape and artifacts, not amplitudes — and it does not
  conflict with the quantitative figure because the two have different jobs.
  Note the normalization must come from the display-only path (§2.5), never the
  quantitative one.

Geometry note for all three: subvoxels are 10 mm thick, containing ten 1 mm T1
slices, all within the MRSI slab, and the segmentation covers **all** of them —
so tissue fractions are true volume-weighted averages and there is no projection
ambiguity in the quantification. Only the *display* must pick a slice to draw on.
Show the central slice and caption it as one of ten within the slab; the in-plane
extent, which is what matters for spotting a displaced ROI, is exact.

---

## 4. Sequencing

Short-lived branches off `main`, not one long-lived branch. `main` keeps the CSV
path green throughout, which is what makes it usable as the reference.

**Tag current state first:**
```
git tag -a legacy-csv-2026-07 -m "Pre-recon: external LCModel CSV input only"
git push origin legacy-csv-2026-07
```

| order | branch | gate |
|---|---|---|
| 0 | ~~`fix/roi-standard-error`~~ | **no code change needed — see note below** |
| 1 | — | ~~simulation: does randomization justify the feature?~~ **answered, dropped (§2.4a)** |
| 2 | — | LCModel local: build, resolve KEY + ECCDON, diff vs svid3 — **done** |
| 4 | `feat/lcmodel-driver` | control writer + runner + parser + Ghostscript + weights CSV |
| 3 | `feat/average-then-fit` | agreement with fit-then-average modulo Jensen, on current recon |
| 5 | `feat/pfile-recon` | **geometry acceptance test**; chunked reader (~270 MB at 32ch) |
| 6 | `feat/optional-final-ecc` | bias study (§3.11) — flag exists but defaults off until cleared |
| 7 | `feat/coil-prewhitening` | measured before/after SNR gain; 10–20% expected at 32+ ch (§3.10) |
| — | phase 2 | overlays and QC figures (§3b) |

Do not change the recon and the estimator at the same time — a difference in
results would be unattributable.

> **Order correction (verified against the source, 2026-07-30).** 4 must precede
> 3. Average-then-fit requires fitting a *combined* spectrum, and this repo has
> no LCModel invocation at all today — it only parses an externally-produced CSV
> (`io/lcmodel_csv.py`). §3.6's "same writer, same parser, close to free" is true
> of the MATLAB workflow, not of this codebase, where the writer/runner/parser
> arrive with `feat/lcmodel-driver`. Item 3 does **not** need item 5: the SAGE
> fixtures are already a reconned 9×9 subvoxel FID set for `testcsi53`, so
> average-then-fit can be built and validated on those. Effective order: 4 → 3 → 5.

**`fix/roi-standard-error`:** if anything downstream computes SE as
`weighted_sd/√effective_voxels`, that is understated by roughly `f`. Subvoxels
are not independent, for exactly the reason the manual already documents for SNR;
the same `÷ f²` correction applies to the SE of the weighted mean.

> **Verified 2026-07-30: nothing in this repo computes an SE.** `weighted_sd` is
> produced in `analysis/aggregate.py` and reported; no consumer divides it by
> `√effective_voxels`. The only `sqrt` calls are the weighted SD itself and
> `effective_snr`, which already carries the ÷f² correction. The exposure is
> therefore **external** — whoever loads `results.csv` into stats software and
> does the obvious thing. Rather than leave that as a documentation warning, the
> pipeline now emits the corrected column itself (f is auto-derived from the
> P-file):
>
> ```
> weighted_se = weighted_sd × f / √effective_voxels
> ```
>
> Blank when `f` is unknown, matching the `snr_roi_effective` convention — never
> a naïve uncorrected SE.

---

## 5. Acceptance tests

| test | criterion |
|---|---|
| **Geometry** | Recon `testcsi53` from P-file, fit per voxel, match legacy CSV **voxel for voxel**. Aggregate agreement will pass with a mirrored grid — insufficient. Hard gate on `feat/pfile-recon`. |
| **RAS cross-check** | Compute voxel centers in RAS from P-file + T1 headers, sample segmentation there, compare tissue fractions to the existing `.txt`. Independent verifier of the index convention: disagreement tells you *which* is wrong, not merely that something is. Note ACPC prescriptions are oblique — full 3D affine required; corner points (tlhc/trhc/brhc) are generally more reliable than center+normal+rotation, and populated fields vary with GE software version. |
| **LCModel binary** | Run known-good `.RAW` + control pairs from svid3 through the local build; diff metabolite tables and CRLBs. Version string and date will differ. |
| **ECC module** | Against the SAGE fixtures: `\|u\| = 1.000000` to float precision at all t; coincident-point identity between the 6_10 and 12_20 grids to 7.6e-6 rad. Exact, fast, catches a broken port immediately. |
| **Grid dimension guard** | Recon output dims vs segmentation file — fail loudly, not silently. |
| **Estimator consistency** | Both paths on same gated voxels: means agree modulo the ratio-of-means offset, precision better on combined. Large disagreement = frequency misalignment broadening the composite, or outlier voxels dominating the per-voxel average. |

---

## 6. Repo assets to commit before code

- **This document**, as `docs/recon-plan.md`, plus a `CLAUDE.md` pointing at it so
  agent sessions start from settled conventions rather than re-deriving them.
- **SAGE exports as test fixtures** — the four `.sdf`/`.shf` pairs, **6.7 MB**
  measured (an earlier draft said ~3.5 MB), fine committed directly. These are
  the ECC module regression tests. Now at `tests/fixtures/sage/`; the `.shf`
  headers carry no subject identifiers, and `.gitignore` denies `*.sdf`/`*.shf`
  repo-wide with only that directory re-allowed, so an unreviewed export cannot
  be swept in by `git add -A`.
- **Analysis scripts** from the characterisation work, in `studies/` outside the
  package. The noise-covariance simulation is the acceptance test for the
  randomization feature, and if any of this reaches a paper the numbers must be
  reproducible from something more durable than a chat log.

  > **Status 2026-07-30: only `make_benchmark_raw.py` survived as a file.** The
  > §2.1–2.4 characterisation (ECC `u` extraction, `N_eff` noise-covariance
  > simulation, time-resolved windowing) exists only as chat-log output — exactly
  > the durability problem this bullet warns about. Those numbers are currently
  > **not reproducible from the repo.** Reconstructing them is a prerequisite for
  > any writeup, and the `N_eff` harness is also needed for open question 7.
- **MATLAB reference recon** at `reference/matlab/` — the port source for
  `feat/pfile-recon` (§2.5 analyses `recon_slaser_csi_lcmodel_snr_fwhm_piglet_siam.m`).
  Reference only; not executed by the package.

---

## 7. Open questions

1. ~~CRLB benchmark: randomization vs truncation.~~ **Answered (§2.4a).** Both
   are apodization, both understate %SD, neither can improve true CRLB. Replaced
   by the bias study (§3.11).
2. **Which estimator is the Aim-1 endpoint** — ratio-of-means or mean-of-ratios.
3. **Does the ZF-ECC effect hold on `testcsi_legacy`?** It depends on metabolite
   signal being gone by ~100 ms, which is a property of the data (TE 30, these
   linewidths), not of the method. Different shim, different grid.
4. **`n_excluded_quality` with Fermi off** — did the filter buy anything?

   **Answered 2026-07-30**, on coil-combined data from the ported recon. The
   filter buys voxel count, substantially:

   | | Cre+PCr %SD median | passing `<7` | S/N median | FWHM median |
   |---|---|---|---|---|
   | ported recon, **Fermi on** | 6 | **59 %** | 10 | 0.053 |
   | ported recon, **Fermi off** | 8 | **26 %** | 6 | 0.048 |
   | production CSV | 3 | 99 % | 11 | 0.053 |

   Turning it off costs more than half the surviving sub-voxels at the `<7`
   denominator gate, and moves FWHM away from production (0.048 vs 0.053) —
   further evidence production was reconned with it on, consistent with
   `use_fermi=1` being the MATLAB default.

   This does **not** overturn §3.4's "default off": the filter still costs ~3.7×
   in effective independent samples. The right reading is that the two are in
   direct tension — resolution and independence against per-voxel fit quality —
   so the choice belongs in the manifest as a deliberate per-analysis decision
   rather than a silent default either way.

   *Superseded evidence below*, kept so the single-coil attempt is not repeated.

   **All four SAGE fixture conditions fitted through the new driver
   (2026-07-30), against the production `testcsi53_r_subcort.csv`:**

   | condition | n | Cre+PCr %SD median | passing `<7` | S/N median | FWHM median |
   |---|---|---|---|---|---|
   | ZF then ECC | 81 | 10 | 10 % | 4 | 0.053 |
   | ZF, no ECC | 81 | 12 | 2 % | 4 | 0.053 |
   | acquired grid, ECC | 25 | 12 | 4 % | 3 | 0.048 |
   | acquired grid, no ECC | 25 | 14 | 4 % | 3 | 0.053 |
   | **production CSV** | 81 | **3** | **99 %** | **11** | 0.053 |

   **The fixtures are single-coil exports and cannot be compared with production
   this way.** They are `P88064.7_**c17**` — channel 17 of a "Raw Unknown CSI
   Multicoil" acquisition — while the MATLAB recon combines all 32 (`for
   coil=1:32`). The observed ~3.1× S/N and ~4× CRLB gap is the coil combination,
   consistent with an effective ~10 channels contributing per voxel. Neither ECC
   ordering nor zerofilling explains it: all four conditions cluster within
   10–14 % SD, far from production's 3 %.

   This does **not** implicate the Fermi filter, and it does not block the
   `feat/pfile-recon` geometry gate — that branch reads all 32 channels and
   combines them, which is precisely the missing factor. Fermi remains untested;
   answering this question needs coil-combined data, i.e. it belongs *after*
   item 5, not before it.

   Two by-products worth keeping:
   - **ECC measurably improves the fit** at fixed linewidth: 10 vs 12 % SD
     zerofilled, 12 vs 14 % on the acquired grid. Direction and rough size agree
     with §2.4c's "probably mostly real, discount ~15 %".
   - The fixtures remain valid for what they are for. §2.1's `u =
     FID_ecc/FID_noecc` is a per-channel ratio, so single-coil data measures it
     exactly.
5. **`weighted_sd` for average-then-fit** — CRLB-derived or bootstrap over
   subvoxel subsets.
6. ~~**Does the pipeline's existing P-file reader** cover header length, coil count,
   points, spectral width, center frequency, frame layout?~~ **Answered — no, and
   the gap is larger than "reads only what the interp factor needs."**
   `imaging/pfile.py` extracts geometry only: plane corners `rhi_{tlhc,trhc,brhc}`,
   `rhi_ctr`, PRESS `rhi_user8–13`, `rhr_xcsi/ycsi`, `rhr_rh_user4`, psd name and
   revision. None of header length, coil count, point count, spectral width,
   center frequency or frame layout is read.

   Structurally more important: `_read_header` calls `Pfile.__new__` +
   `read_header()` specifically to **bypass spec2nii's missing probe-sl3 *data*
   mapper**. There is a header path and no data path at all. So `feat/pfile-recon`
   is not "extend the reader" — it is writing the raw-data reader spec2nii cannot
   provide (chunked, ~270 MB at 32 channels). That is the largest single piece of
   work in this plan and it gates items 5–7.
7. **Does spatially varying coil weighting perturb the `N_eff` numbers in §2.2?**
   Per-voxel weights make the combined noise non-stationary. **Escalated:** at
   32+ channels sensitivity is far more localized than at 8, so this needs
   testing rather than assuming. Harness test in §3.10.
8. **Is the skipped frame in the P-file a noise reference?** The reader takes
   `matrix_size²+1` frames per coil and discards one. If that is a baseline/noise
   frame it gives exact per-channel `Ψ` for free. Check before writing any
   estimator (§3.10).
9. **Actual prewhitening gain** on the 32+ channel AC/DC coil. Expected 10–20%
   given channel count and coupling, but worth measuring before building.
10. ~~Does the segmentation `.txt` carry through-slab averaged tissue fractions
    or single-slice?~~ **Answered:** the segmentation covers all T1 slices within
    the MRSI prescription, so fractions are true volume-weighted averages over the
    full 10 mm subvoxel. No through-plane ambiguity in quantification.
11. ~~Does the ZF-ECC advantage over ECC-ZF survive proper windowing of either
    path?~~ **Moot.** LCModel does not permit apodization — pre-windowing
    invalidates its noise model and biases the lineshape estimate (§2.4a). So a
    windowed comparison describes a pipeline that would never ship. The
    admissible comparison is unwindowed, which is what §2.2 measured.

    **This strengthens the finding.** ZF-ECC is *not* windowing: unit modulus
    leaves the envelope untouched, so the lineshape LCModel estimates is
    unperturbed. It delivers a noise reduction that windowing would also deliver,
    without the lineshape cost that makes windowing inadmissible. The claim is
    therefore **"the only admissible route to this noise reduction when the
    fitting model forbids apodization,"** not "recon order matters unless you
    window."

    Residual caveat to quote alongside it: ZF-ECC makes noise mildly
    non-stationary in t, so %SD is optimistic by ~1.14× (§2.4c). Small,
    one-sided, and far less than truncation's ~2.0×. Bias (§3.11) remains the
    open gate.
