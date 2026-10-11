# Overdiscrete B0-corrected reconstruction (Kirchner)

An alternative spatial path, `mrsi-recon --spatial kirchner` (Recon tab:
**Spatial → Kirchner overdiscrete B0 correction**). It follows Kirchner,
Fillmer & Henning, *Mechanisms of SNR and line shape improvement by B0
correction in overdiscrete MRSI reconstruction*, MRM 2017;77:44–56.

**Not the default.** Fermi 75/40 with post-zero-fill ECC stays the default
until RH decides otherwise.

## What it does

After coil combination (acquired resolution), in place of zero-fill + post-ZF
ECC (`src/mrsi_pipeline/recon/overdiscrete.py`):

1. **Fine grid.** Zero-fill to `--od-factor` × the acquired matrix (default 4:
   16 → 64, 2.5 mm at 160 mm FOV; the paper used 5). For one channel of
   uniform sensitivity this is the paper's intermediate image F′. The
   multichannel F′ with coil sensitivities is not implemented yet.
2. **Align.** Each fine sub-voxel is demodulated by its own B0 offset,
   h·exp(−i2πΔf₀t). sLASER is an echo acquisition, so the paper's TE* term for
   FID sequences is not needed. `--b0-source` chooses where Δf₀ comes from:
   - `water` (default): each fine sub-voxel's residual-water frequency (lag-one
     autocorrelation with one refinement pass). Sub-voxels with no water take
     the nearest value, then light smoothing.
   - `map`: the study's HOS field map, averaged over each fine sub-voxel's box
     through the slab. **Its sign and offset are fitted against the water** and
     recorded in the manifest, since no sign convention for the GE HOS map is
     established here.
3. **Target SRF.** A Gaussian combines the fine sub-voxels into the 32×32
   analysis grid. Output cell 16 stays the isocentre, so every label, tissue
   fraction and downstream step is unchanged. By default its width makes the
   **overall PSF match Fermi 75/40** (1.48 acquired voxels): an SRF of FWHM
   1.22 voxels (12.2 mm). `--srf-fwhm-mm` overrides it.
4. **ECC.** Per-coil ECC inside the combination as before, then ECC on the
   output. `--od-ecc-reference` sets that output ECC's reference, and the
   fine-grid ECC's for `--b0-source ecc`.
   - **brick** (the default, so earlier runs reproduce);
   - **smooth** (added 2026-10-10, RH: no brick-wall phase discontinuity). It
     was better on bias, and on in-vivo test–retest, in
     `docs/multicoil-study.md`.
   - **poly / poly_eddy** (2026-10-11): the Coello-style spatial polynomial
     reference (`--ecc-poly-order`). On this path it sets the fine-grid ECC
     of `--b0-source ecc` too, which is the closest analogue of Coello's
     overdiscrete-grid correction.

**With Δf₀ = 0 the path is exactly a Gaussian k-space filter** (tested to
0.2 %). Everything the method adds comes from putting the alignment *between*
the interpolation and the spatial averaging.

## Why it must be judged by calibration, not by %SD

Kirchner et al. report a 3.7× SNR gain at 7 T, mostly from **noise
decorrelation**. Sub-voxels shifted by different frequencies stop sharing
noise, which then partly cancels when they are averaged. The calibration study
(`docs/calibration-study.md`) found that the same kind of decorrelation, from
the smooth ECC reference, makes the summed noise variance fall with time.
That correlates spectral points and makes LCModel's regional %SD too small
(~0.6× no-ECC) while the true scatter does not improve. The line-shape gain
from aligned signal adding coherently is real. The noise gain needs the
calibration harness to tell how much is real.

## Results (2026-10-08)

### Simulation (`mrsi-bias calibration --intravoxel-field`, 200 draws)

The phantom is on a 4× grid with a continuous field (12 mm correlation length,
2.21 Hz between-voxel SD), plus the measured eddy transient. Figures are
NAA / Glu.

| | 0.05 ppm, S/N 8 | 0.03 ppm, S/N 16 |
|---|---|---|
| Sum 5×5 linewidth, brick ZF-ECC → Kirchner (water) | 0.0431 → 0.0423 ppm | 0.0233 → 0.0227 ppm |
| Sum 5×5 true scatter, brick → Kirchner (water) | 3.2 / 8.6 → 3.3 / 8.9 % | 2.0 / 5.7 → 2.1 / 5.3 % |
| Per-voxel S/N, brick → Kirchner (water) | 7.5 → 12.5 | 14.9 → 24.8 |
| Per-voxel calibration vs no-ECC, Kirchner water / true | 0.74–0.77 / 0.85–0.87 | 0.71–0.80 / 0.79–0.87 |
| Per-voxel calibration vs no-ECC, brick / smooth ZF-ECC | 0.98–1.00 | 0.96–1.02 |

- **Lines narrow by 2–3 % and the true scatter barely changes** (±5 %).
- **The apparent S/N rises 40–70 %, and per-voxel %SD becomes understated**,
  which ZF-ECC does not do per voxel. Aligning fine sub-voxels with different
  frequencies decorrelates their noise inside each output voxel.
- **The water-derived field calibrates worse than the true field.** Noise in
  the per-sub-voxel frequency estimate adds random shifts (recon-plan §2.4).
- **The null** (`kirchner_nob0`, the Gaussian SRF without alignment) behaves
  like a Fermi recon per voxel. Its sums pick up brick ECC on the output.

### Real data: testcsi39_8 (cortical, 16×16), regional NAA

| Region | default | brick | Kirchner water | Kirchner map |
|---|---|---|---|---|
| acc | 0.029 / S/N 36 | 0.029 / 37 | **0.024** / 32 | 0.048 / 84 |
| pcc | 0.043 / 17 | 0.048 / 15 | **0.033** / 18 | 0.057 / 45 |
| supfront | 0.029 / 57 | 0.029 / 60 | **0.024** / 49 | 0.043 / 102 |

Values are FWHM in ppm / S/N.

- **The ratios are unchanged** within fitting error with water-derived B0.
- **Measured N_eff:** default 43.6, brick 74.8, Kirchner water 14.9, Kirchner
  map 127.
- **The real field has more structure than the phantom's.** Narrowing is
  17–23 % here against 2–3 % in simulation.

**The map source is not usable on existing studies.** The HOS maps are
correctly registered (head-mask Dice vs T1: 0.86 / 0.91 as sampled), but they
are shim-calibration scans at their own shim state. Map discovery now takes the
last map before each MRSI (`imaging.discover.phase_before`). Even that map
correlates only r ≈ 0.4–0.5 with the MRSI's water frequency, and the 64×64
maps are noisy in the cortical box. Kirchner with the HOS map broadened
testcsi39's lines (ACC 0.029 → 0.048 ppm): wrong per-voxel frequencies spread
the signal. A map-sourced Kirchner needs a field map acquired with the MRSI's
own shim, immediately before it (protocol request to CNI). Expected gain over
water-derived B0 in the current cortical box: about 5–15 % narrower regional
lines. The bound is the within-voxel field during MRSI, at most ~1–1.5 Hz SD
given the 4–6 Hz measured linewidths.

### ECC at 64 (`--b0-source ecc`, 2026-10-09)

Zero-fill to 64, brick ECC on every fine sub-voxel (the full water phase, not
a frequency), then the same Gaussian SRF and output ECC.

**It beats water-derived Kirchner in simulation**, the opposite of the
prediction that per-sub-voxel ECC would stamp independent phase noise:

| | per-voxel calibration vs no-ECC | per-voxel true scatter, NAA / Glu / MYO | sum 5×5 calibration vs no-ECC |
|---|---|---|---|
| 0.05 ppm, S/N 8: Kirchner water | 0.72–0.77 | 5.0 / 12.9 / 21.5 % | 0.66–0.73 |
| 0.05 ppm, S/N 8: **ECC at 64** | **0.92–0.97** | **4.7 / 11.6 / 21.2 %** | **0.90–0.99** |
| 0.03 ppm, S/N 16: Kirchner water | 0.71–0.80 | 3.0 / 8.4 / 7.0 % | 0.61–0.84 |
| 0.03 ppm, S/N 16: **ECC at 64** | **0.90–1.00** | **2.6 / 6.7 / 6.6 %** | 0.78–0.95 |

- **Its tail noise stays correlated like no-ECC.** At 0.05 ppm / S/N 8 the
  adjacent r is 0.78 against 0.43 for Kirchner water, and the summed tail
  variance 0.83 against 0.13. The interpolated water is nearly identical in
  neighbouring fine sub-voxels, so their ECC phases are too. Kirchner's
  decorrelation comes from noise in its per-sub-voxel frequency estimate.
- **Linewidth matches the true-field ceiling:** per voxel 0.0221 vs 0.0222 ppm
  at 0.03 ppm.
- **Real data** (testcsi35_8, testcsi39_8): the same regional linewidths and S/N
  as Kirchner water, and ACC concentrations within 0.002.

## Coil combination on the Kirchner path (grid, 2026-10-09)

Fermi/Kirchner × per-coil ECC on/off × prewhitening off/on, on testcsi35_8 and
testcsi39_8.
- **Prewhitening:** no consistent benefit on either path. It lowers regional
  S/N in most cells and raises N_eff sharply, a decorrelation signature.
- **Per-coil ECC off:** regional S/N rises 10–100 % and N_eff reaches its
  ceiling (165/165 on Fermi).
  - Glu falls, Gln falls, MYO rises, consistent with the S/N-dependent bias
    curve (`docs/bias-study-summary.md` §4) via a better-determined spline.
  - The linewidth effect is mixed.
- **This can't be settled without the multi-coil simulation** (eddy transient
  plus intravoxel field) or test–retest on the seven matched pairs. Per-coil ECC
  stays the default.

## Test-retest on the seven matched volunteers (2026-10-09)

`scripts/test_retest`: 14 cortical sessions (V2–V8), each fitted with Fermi or
ECC at 64, each with per-coil ECC on or off. Figures are the within-subject CV
of the regional ratios. Seven pairs resolve differences of roughly ±25–30 % in
a CV.
- **No setting clearly beats the default** for NAA, MYO or GPC+Pch (2–7 %
  everywhere).
- **ECC at 64 with per-coil ECC off is clearly worse** for Glu and Gln: ACC Glu
  17.7 % vs 6.3 %, Gln 86 % vs 27 %. Don't use it.
- **ECC at 64 with per-coil ECC on** matches the default for ACC Glu (6.2 %),
  but is worse for Gln (37 % vs 27 %) and for Glu in two frontal regions. Its
  lines are slightly narrower (ACC 0.032 vs 0.034 ppm).
- **Fermi with per-coil ECC off** is about even; no basis for changing the
  default.
- The simulation's 5–15 % precision gain is below what seven pairs can detect.
  The Glu/Gln degradation points at a multi-coil interaction that the
  single-coil simulation can't model.

## Bottom line

- **The real benefit is the coherent summation of aligned signal**, i.e.
  narrower regional lines, at no scan cost.
- **ECC at 64 (`--b0-source ecc`) is the better alignment in simulation**: the
  same narrowing as water-derived Kirchner, %SD close to no-ECC, and the lowest
  true scatter. **On real test-retest it doesn't beat the default.** Glu/Gln
  reproducibility is worse in some regions, badly so with per-coil ECC off.
  Keep the default for study numbers, and use ECC at 64 only with per-coil
  ECC on.
- **Most of the S/N gain is noise decorrelation**, so neither regional nor
  per-voxel %SD should be read at face value on this path. Any use in the paper
  must report calibration alongside.
- **Not recommended as the default** without RH's decision. If adopted, gating
  on per-voxel %SD would need to account for the understatement.
