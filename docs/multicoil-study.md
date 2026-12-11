# Multi-coil Monte Carlo: the coil stage, and CSF-null water

**Questions.** The single-coil calibration study (`docs/calibration-study.md`)
can't reach the recon's coil stage, and the real data say that stage matters:
- per-coil ECC off raises regional S/N 10–100 % and moves Glu/Gln/MYO;
- prewhitening helped nowhere;
- ECC at 64 with per-coil ECC off reproduced Glu/Gln far worse on
  test-retest (`docs/overdiscrete.md`).

Separately, CSF-null VAPOR narrowed troy 9/18's lines. On the overdiscrete
paths that narrowing was significant with a measured N_eff
(`scripts/csf_null`). This study asks which of these effects are real, and at
what cost.

Code:
- `src/mrsi_pipeline/sim/multicoil.py`
- `mrsi-bias calibration --multicoil`
- `scripts/multicoil/stage_b.py`

## Method

- **Phantom:** the calibration phantom, on a 4× object grid with a continuous
  field (12 mm correlation, 2.21 Hz between-voxel SD), the measured eddy
  transient, and residual water 27×. Built **per channel**:
  - **Sensitivities:** the 32 channels of testcsi53 (`testcsi_test`), from the
    early residual water. NAA-peak estimates were too noisy (~1.5 rad
    voxel-to-voxel phase jumps). Normalised to unit RSS with the common phase
    removed, interpolated (cubic) onto the object grid and applied there, so
    each coil weights the intravoxel field differently.
  - **Noise:** testcsi53's measured inter-channel covariance (mean
    |off-diagonal correlation| 0.18, condition number 20), Cholesky-coloured,
    one seed per phase encode.
  - Eddy and field are common to every coil.
- **Recon:** the production code. `recon.reconstruct_coils` is the in-memory
  seam that `reconstruct(pfile)` wraps (bit-identical on testcsi53), and the
  arms use the CLI's own settings:

  | Arm | Spatial | Per-coil ECC | Post-ZF / output ECC | Prewhiten |
  |---|---|---|---|---|
  | `mc_none` | Fermi 75/40 | – | – | – |
  | `mc_default` | Fermi | taper | smooth | – |
  | `mc_brick` | Fermi | brick | brick | – |
  | `mc_pcoff` | Fermi | – | smooth | – |
  | `mc_prewhite` | Fermi | taper | smooth | yes |
  | `mc_ecc64` | Kirchner SRF, ECC per fine sub-voxel | taper | brick | – |
  | `mc_ecc64_pcoff` | as above | – | brick | – |
  | `mc_kirchner_water` | Kirchner, water B0 | taper | brick | – |

- **Scoring:** as the calibration study, plus `*_sd_tcr` (the SDs in units of
  each arm's noiseless tCr). Arms differ in global scale: Roemer output is
  object × RSS, about 3.7× the magnitude-weighted combination here, and the
  Kirchner SRF is about +7 %. Compare precision on `empirical_sd_tcr`;
  `calibration_vs_none` is relative to `mc_none`.

## A bug found on the way: prewhitening normalised every voxel

The Roemer path took its sensitivity from each coil's NAA peak, which is coil ×
object, and divided by sᴴΨ⁻¹s. Every voxel therefore came out at NAA = 1.00:
all 49 in-box testcsi53 voxels exactly, and pure-noise voxels outside the box
at "S/N" 9–10. Per-voxel S/N is scale-free and was right. But regional sums
weighted each voxel by 1/NAA, and absolute scale was lost.
- **Fixed** (unit-RSS sensitivity per voxel). The prewhitened output is now
  object × RSS.
- **Per-voxel NAA S/N** on testcsi53 is +12 % over the unwhitened combination.
- **The 9×9 summed S/N is still half the unwhitened one** on real data. Signal
  coherence is unchanged (0.87 vs 0.88), but the noise band's summed variance
  is 18× the per-voxel sum, against 4× unwhitened.
  - Real data's "noise" band carries an NAA-linked floor (`sim/phantom.py`
    notes), and Roemer aligns every voxel to the NAA phase, so that floor would
    add coherently.
  - The simulation, whose noise band is pure noise, separates the two
    explanations (below).

## Results

### Stage A: the coil stage (100 draws per condition, 2026-10-09)

Each cell gives the true scatter as empirical SD × 10³ in units of tCr, then
the calibration vs `mc_none`. With 100 draws an SD carries about ±7 %, so read
only differences of more than about 10 %. Outputs are in
`~/Desktop/sim_calibration/mc_lw050_snr8` and `mc_lw030_snr16`; σ was 0.01047
and 0.007165.

**Per voxel (centre 3×3), Glu / MYO:**

| Arm | 0.05 ppm, S/N 8 | 0.03 ppm, S/N 16 |
|---|---|---|
| mc_none | 122 / 132 (1.00) | 66 / 58 (1.00) |
| mc_default | 125 / 136 (0.85) | 70 / 59 (0.87–0.88) |
| mc_pcoff | 124 / 134 (0.98) | 70 / 60 (0.95) |
| mc_brick | 122 / 135 (0.90–0.92) | 67 / 58 (0.94) |
| mc_prewhite | **112 / 122** (0.86) | **62 / 53** (0.91) |
| mc_ecc64 | **107 / 122** (0.87–0.91) | **58 / 49** (0.96–0.97) |
| mc_ecc64_pcoff | 105 / 118 (0.92–0.95) | **73 / 49 (0.70 / 0.86)** |
| mc_kirchner_water | 107 / 123 (0.85–0.90) | 58 / 49 (0.93) |

**Summed 5×5, Glu / MYO:**

| Arm | 0.05 ppm, S/N 8 | 0.03 ppm, S/N 16 |
|---|---|---|
| mc_none | 66 / 89 (1.00) | 35 / 36 (1.00) |
| mc_default | 68 / 92 (0.73–0.78) | 38 / 33 (0.78–0.89) |
| mc_pcoff | 67 / 90 (0.76–0.79) | 37 / 34 (0.79–0.87) |
| mc_brick | 72 / 94 (0.66–0.69) | 40 / 33 (0.78–0.94) |
| mc_prewhite | 62 / 80 (0.77) | 38 / 31 (0.73–0.88) |
| mc_ecc64 | 63 / 84 (0.90–0.91) | **32 / 30 (0.99–1.07)** |
| mc_ecc64_pcoff | 63 / 83 (0.90–0.91) | **42 / 31 (0.70 / 0.91)** |
| mc_kirchner_water | 63 / 85 (0.85–0.87) | 34 / 30 (0.90–0.99) |

**Findings:**
1. **ECC at 64 with per-coil ECC on is the best arm in both conditions.**
   - Per-voxel true scatter is 10–18 % below the default for Glu, MYO and
     GPC+Pch.
   - Its summed %SD is the most honest of any ECC arm: 0.90–1.07 vs no-ECC,
     against 0.73–0.89 for the default.
   - Its lines are narrowest after prewhitening: 0.0225 vs 0.0230 ppm per
     voxel at 0.03 ppm.
2. **ECC at 64 with per-coil ECC OFF fails at the cortical S/N, as on
   test–retest.** At S/N 8 it matches per-coil on. At S/N 16:
   - Glu true scatter is +26 % per voxel and +31 % summed, with calibration
     0.70.
   - Glu/Gln bias shifts (summed Glu +8 vs +14 %, Gln +59 vs +112 %).

   Its alignment of each fine sub-voxel by its own water phase needs the
   channels to agree first. That is the test–retest Glu/Gln degradation,
   reproduced against truth.
3. **Per-coil ECC on the Fermi path:**
   - It doesn't change true scatter in either condition.
   - It makes per-voxel %SD read 10–15 % small (calibration 0.85–0.88 vs
     0.95–0.98 off).
   - At S/N 16, switching it off moves summed Glu (+9.0 → +6.4 %) and Gln
     (+79 → +63 %) down, and MYO very slightly up. That is the real-data
     direction, though far smaller than the real 10–100 % S/N change. The rest
     of that change isn't modelled here: per-coil phase or frequency
     differences beyond coil sensitivity.
4. **Prewhitening (after the fix) is a real but uneven gain.**
   - Glu, Gln and MYO true scatter fall about 10 % per voxel in both
     conditions; NAA does not improve (worse at S/N 16).
   - Per-voxel %SD reads 10–20 % small at S/N 16 (calibration 0.79–0.94).
   - It narrows lines the most: 0.0222 ppm.
5. **The brick reference isn't more honest than smooth once there are coils.**
   Summed calibration is 0.66–0.69 at S/N 8 (smooth 0.73–0.78). This reverses
   the single-coil result, because per-coil brick ECC is part of this arm.
6. **Bias barely depends on the arm.** NAA, tCr and GPC+Pch are within ±4 %
   everywhere. Glu +6 to +28 %, MYO −7 to −25 % and Gln (+60 to +150 %,
   poorly determined) are set by S/N and linewidth far more than by
   processing.

### Stage B: CSF-null vs default suppression (20 paired draws per cell, 2026-10-10)

**Setup:**
- testcsi53's CSF map (mean 0.19; 31 sub-voxels > 0.2, 45 < 0.05) splits the
  object into tissue and a CSF water pool (T2 0.4 Hz, +2 Hz off the tissue
  line).
- Residual water per pool follows troy 9/18's measured doses: CSF/tissue share
  0.34 under default, 0.15 under CSF-null, with tissue water ×1.23.
- Pulsation is a per-encode random phase on the pool, SD 0, 0.5 or 1 rad.
- Arms: `mc_none` (the ECC-off control), `mc_default`, `mc_kirchner_water`,
  `mc_ecc64`.
- Run with `scripts/multicoil/stage_b.py`; outputs in
  `~/Desktop/sim_calibration/mcB/`.

**The pool does change the reference.** In noiseless `mc_none` recons:
- High-CSF water amplitude relative to low-CSF falls from 0.96 (no pool) to
  0.74 (default) and 0.71 (CSF-null).
- CSF-null moves the water frequency +0.87 Hz per unit CSF. Troy moved
  +2 to +2.5 Hz (`scripts/csf_null/drift.py`): the same direction, about a third
  of the size.

**Result: no CSF-null effect on linewidth in any arm, at any jitter.**
Per-voxel NAA FWHM, CSF-null minus default:

| Jitter | Arm | All | CSF > 0.2 | Slope (Hz per unit CSF) | Troy-style p < 0.05 |
|---|---|---|---|---|---|
| 0 | default | −0.00 ± 0.01 | +0.02 ± 0.01 | +0.07 ± 0.03 | 5 % |
| 0 | ECC at 64 | −0.01 ± 0.01 | −0.00 ± 0.02 | −0.01 ± 0.04 | 10 % |
| 0.5 | default | +0.00 ± 0.01 | +0.00 ± 0.02 | +0.00 ± 0.05 | 0 % |
| 0.5 | ECC at 64 | −0.03 ± 0.01 | −0.04 ± 0.02 | −0.05 ± 0.03 | 20 % |
| 1 | default | −0.01 ± 0.01 | −0.01 ± 0.02 | +0.02 ± 0.03 | 5 % |
| 1 | ECC at 64 | −0.01 ± 0.01 | −0.00 ± 0.02 | −0.01 ± 0.03 | 20 % |
| troy 9/18 | default (real) | −0.50 | −1.08 | about −1 | p 0.06 |
| troy 9/18 | ECC at 64 (real) | −0.81 | −1.28 (sulcal) | −0.39 | p 0.0002 |

Values are in Hz; ± is the SE across draws. Kirchner water and `mc_none` are
the same to within ±0.03 Hz.

**Findings:**
1. **Neither CSF water in the ECC reference nor pulsation up to 1 rad changes
   metabolite linewidth.** Every effect is at least 10× below troy's.
2. **Nothing else moves either.**
   - Interactions (variant minus default) are ≤ 0.04 Hz.
   - Alignment spread in CSF > 0.2 voxels shrinks a little, 0.32 → 0.27 Hz at
     1 rad, against troy's 1.75 → 0.61.
   - Calibration and Glu/MYO/NAA bias are identical between default and
     CSF-null to within 0.3 points.
3. **The troy-style single-session test is anticonservative on ECC at 64.**
   - With no true effect it reached p < 0.05 in 10 of 60 draws across the
     three jitters (expected 3; binomial p ≈ 0.001).
   - The default (2/60) and Kirchner (4/60) arms are near nominal.
   - The change-map N_eff underestimates the correlation the ECC-at-64 path
     leaves, so troy's ECC-at-64 p-values (0.0001–0.0002) overstate the
     evidence.
4. **So what the model leaves out has to explain troy.** Candidates:
   - **Run order / drift.** Both sessions ran default first. Between runs the
     field changed by a consistent ~0.5–0.65 Hz/cm plane in both, and the
     field spread was smaller in the CSF-null run both times (`drift.py`).
   - **A larger or different CSF residual than modelled.** Troy's
     water-frequency shift per unit CSF is about 3× the model's. The CSF line
     may sit further off-resonance, or be broadened by flow.
   - **Pulsation stronger than 1 rad, or affecting tissue as well** (brain
     motion), which this model doesn't include.

   The decisive data are a default–default repeat and counterbalanced order,
   with a field map before each run (scanner to-do list, kept outside the repo).

### Default lock-down: overall absolute bias (2026-10-10)

**RH's criterion:**
- Minimise overall ABSOLUTE bias: the per-metabolite bias against truth (ratio to
  tCr), then its absolute value averaged over NAA+NAAG, GPC+Pch, MYO and Glu,
  so opposing biases can't cancel. Gln (+40 to +150 %, poorly determined) is
  reported but not scored.
- FWHM and S/N gains should appear in that number.
- No brick ECC.

**Grid:** two truths (testcsi53 subcortical, testcsi35_8 cortical) × two
conditions, 100 draws, with the measured per-coil frequency disagreement
(0.25 Hz). Run with `scripts/multicoil/default_lockdown.py`; outputs in
`~/Desktop/sim_calibration/lockdown/`.

**Mean |bias| % over the four cells** (RMS error, bias and scatter combined):

| Arm | Per voxel | Sum 3×3 | Sum 5×5 | Sum 7×7 |
|---|---|---|---|---|
| no ECC | 10.8 (14.6) | 9.6 (12.4) | 8.1 (10.2) | 7.2 (8.8) |
| current default (Fermi, per-coil taper, smooth ZF-ECC) | 11.2 (15.1) | 9.4 (12.4) | 7.3 (9.6) | 6.1 (7.9) |
| Fermi, per-coil off | 11.9 (15.6) | 9.6 (12.5) | **6.8** (9.1) | **5.2 (7.2)** |
| prewhiten | 11.0 (14.8) | 9.2 (12.0) | 7.1 (9.2) | 5.9 (7.7) |
| ECC at 64, brick | 10.7 (13.8) | 9.7 (12.2) | 8.6 (10.3) | 7.8 (9.2) |
| ECC at 64, smooth | 10.4 (13.7) | 9.4 (11.9) | 8.0 (9.9) | 7.0 (8.5) |
| **ECC at 64, smooth, per-coil off** | **9.3 (12.8)** | **8.5 (11.1)** | **6.9 (9.0)** | 5.9 (7.6) |
| Kirchner water, smooth | 10.4 (13.6) | 9.4 (11.9) | 8.0 (9.9) | 6.9 (8.5) |

The ranking is the same in each truth and each condition taken separately.

**Findings:**
1. **ECC at 64 with smooth throughout and per-coil ECC off has the lowest
   overall bias.** It is best per voxel and in the 3×3 sum, tied for best in
   the 5×5, and 0.7 points behind Fermi with per-coil off in the 7×7. Its RMS
   error is the lowest at every estimator except 7×7.
2. **Replacing brick with smooth improves ECC at 64 at every estimator.** The
   brick-free version is also the better one.
3. **Switching per-coil ECC off lowers bias on both paths.**
   - On ECC at 64 with smooth it costs some Glu precision at cortical S/N
     (per-voxel SD +6–11 % vs per-coil on). That is far less than the brick
     version's +26–31 %, and still 8–15 % better than the current default.
   - Per-coil disagreement in real coils is small (≤ 0.25 Hz, included here).
4. **Its per-voxel %SD reads ~20 % small** (calibration 0.80–0.83 vs no-ECC,
   against 0.85–0.88 for the current default). CRLB-based gates become
   correspondingly more lenient.
5. **The arm differences are 1–2 points of mean |bias|. The large biases are
   common to every arm and set by the fit, not the recon:**
   - MYO −8 to −27 % and Glu +5 to +15 % in the summed 5×5;
   - per-voxel Glu reaches +28 % at S/N 8.

   No recon choice removes them; that is a basis/baseline question.

### Real-data check of the lock-down winner (2026-10-10): it fails

`scripts/test_retest` config `ecc64s_pcoff` (ECC at 64, smooth throughout,
per-coil ECC off) on the 14 cortical sessions (V2–V8).

**Test-retest (within-subject SD, ratio units):**

| | acc Glu | acc Gln | supfront Glu |
|---|---|---|---|
| current default | 0.054 | 0.057 | 0.066 |
| `ecc64s_pcoff` | **0.211** | **0.165** | 0.096 |

**The cause is one session.** V2's second scan (testcsi34_9) reads ACC Glu/tCr
0.17, against ~0.80 with per-coil ECC on (0.42 with the brick version, which is
the earlier `ecc64_pcoff` failure). Without V2, ACC Glu SD is 0.060 vs 0.057.

**SVS agreement:** the worst score of the five settings (5.24; Glu −6.4 ± 4.7 %).

**Conclusion:**
- Per-coil ECC protects against a channel that misbehaves in an individual
  session. Without it the ECC-at-64 path, which ECCs every fine sub-voxel, can
  fail badly.
- The simulation can't show this; its channels never misbehave. The measured
  per-coil disagreement (≤ 0.25 Hz) is the typical channel, not the outlier.
- **Per-coil ECC stays ON.**

### The locked default (2026-10-10)

Among arms with per-coil ECC on, the summed regions that SpectroSurfer reports
favour the current default:

| | Per voxel | Sum 5×5 | Sum 7×7 |
|---|---|---|---|
| current default | 11.2 % | 7.3 % | 6.1 % |
| ECC at 64, smooth | 10.4 % | 8.0 % | 7.0 % |
| Kirchner, smooth | 10.4 % | 8.0 % | 6.9 % |
| prewhiten | 11.0 % | 7.1 % | 5.9 % |

Values are mean |bias|.

**Default: Fermi 75/40 per coil → per-coil ECC (taper reference) → zero-fill 32
→ smooth post-ZF ECC → HSVD; no brick ECC, no prewhitening, no apodisation.**
- This is the existing default, now chosen on overall absolute bias against two
  truths, and it uses no brick reference.
- **Prewhitening** is marginally better in sums (0.2 points). It isn't adopted
  until its real-data summed-S/N loss is explained.
- **ECC at 64 smooth with per-coil on** is better per voxel and stays an option
  for per-voxel work; it hasn't been checked on real data.
- **For regional %SD:** the default's summed calibration is 0.78–0.89 vs no-ECC.
  Report regional precision accordingly.

### Real-data check: ECC at 64, smooth, per-coil ECC on (2026-10-10)

The brick-free counterpart of the only setting that trended better on real
data. Within-subject SD relative to the default, geometric mean over 25 region ×
metabolite cells (`scripts/test_retest/pooled.py`), with 95 % bootstrap
intervals over volunteers:

| | All 5 | Glu | Gln | GPC+Pch |
|---|---|---|---|---|
| V3–V8 (`TEST_RETEST_EXCLUDE=V2`) | **0.86 [0.76, 0.98]** | **0.73 [0.58, 0.91]** | 1.03 | **0.87 [0.68, 0.99]** |
| all 7 | 1.02 [0.79, 1.21] | **0.79 [0.62, 0.96]** | 1.54 [0.82, 2.10] | 0.92 |

- **Without V2 it is the only setting significantly more reproducible than the
  default.** It also beats its own brick version (0.86 vs 0.93).
- **V2's Gln anomaly appears on every ECC-at-64 path:** testcsi34_9 ACC Gln
  0.44 vs 0.14. V2 has poor prescriptions with heavy out-of-band lipid (RH).
- **SVS agreement:** 3.73 % (with V2) and 4.22 % (without) vs the default's
  4.14 / 4.09. These are indistinguishable.
- **Against the simulation:**
  - per-voxel bias is better (10.4 vs 11.2 %);
  - regional bias is worse (summed 5×5 8.0 vs 7.3 %, 7×7 7.0 vs 6.1 %);
  - %SD is more honest (summed calibration 0.84–0.91 vs 0.77–0.78).

**The default decision is RH's.** The current default wins on simulated
regional bias by ~0.8 points. ECC at 64 smooth with per-coil on wins on in-vivo
reproducibility, per-voxel bias and %SD honesty, without brick. V2's
behaviour should be understood first.

### Before vs after a sum (2026-10-11)

`sim/sum_order.py`: the same correction is placed after zero-fill, on the
acquired grid before the interpolation sum, or per coil before the coil sum.
The phase is either estimated or an oracle from the noiseless phantom.
testcsi53 truth, 100 draws, both conditions. Outputs are in
`~/Desktop/sim_calibration/sum_order/`.

**ABSOLUTE calibration** (1 = honest), Glu / MYO / NAA+NAAG, 0.05 ppm / S/N 8:

| Arm | Per voxel | Sum 5×5 | Sum 7×7 |
|---|---|---|---|
| no ECC | 1.31 / 1.15 / 1.24 | 1.54 / 1.11 / 1.27 | 1.53 / 1.18 / 1.22 |
| after zero-fill | 1.30 / 1.13 / 1.23 | 1.23 / 0.85 / 1.01 | 1.17 / 0.85 / 0.90 |
| after, oracle | 1.29 / 1.14 / 1.23 | 1.24 / 0.85 / 1.03 | 1.19 / 0.84 / 0.90 |
| before interpolation, oracle | 1.27 / 1.10 / 1.21 | 1.29 / 0.88 / 1.04 | 1.29 / 0.93 / 0.96 |
| before coil sum | 1.12 / 0.96 / 1.06 | 1.23 / 0.81 / 1.00 | 1.22 / 0.88 / 0.93 |
| before coil sum, oracle | 1.18 / 1.02 / 1.13 | 1.22 / 0.81 / 1.00 | 1.21 / 0.89 / 0.94 |

**Findings:**
1. **After the last sum, ECC leaves per-voxel %SD exactly as without ECC**
   (1.30 vs 1.31), whether the phase is estimated or the oracle. This is
   ZF-ECC's distinctive property.
2. **Before the coil sum it shifts per-voxel %SD** by about −0.15, and the
   spectral lag-1 correlation rises to 0.18. About half the shift is each
   coil's noisy water reference (the oracle recovers to 1.18); the other half
   is rotating each coil's noise differently before the coils are summed.
3. **On the acquired grid** (independent noise) the per-voxel effect is small,
   which is why nominal-grid ECC stayed honest in the single-coil study.
4. **The regional decorrelation is deterministic.** The oracle equals the
   estimate, and the tail adjacent correlation falls 0.78 → ~0.4 either way.
   It comes from rotating zero-filled sub-voxels, which share noise, by
   different phases.
5. ⚠️ **Report regional calibration in ABSOLUTE terms.** Unaligned no-ECC sums
   are strongly over-reported by LCModel (Glu 1.54–1.75), so "relative to
   no-ECC" overstates the understatement.
   - In absolute terms ZF-ECC regional %SD is 0.85–1.33: still over-reported
     for Glu, about right for NAA, and slightly understated for MYO at S/N 8.
   - The earlier "0.6–0.9× no-ECC" statements (calibration study, this doc's
     Stage A) are relative figures.

### Coello-style polynomial reference (2026-10-11)

`--ecc-reference poly|poly_eddy`, `--ecc-per-coil-reference`,
`--ecc-poly-order` (recon/ecc.py `spatiotemporal_phase`): each sub-voxel's
smooth phase model, with the time-varying part fitted across space by a 2-D
polynomial. Each sub-voxel keeps its own zero-order phase.

**Where it can act.** With per-coil ECC on, the post-zero-fill stage sees only
~0.03 rad of phase (the polynomial changes it by 0.006 rad), so any reference
there is inert.
- **Coello-faithful** (per-coil ECC off, polynomial post-ZF): no gain over
  plain smooth ECC.
- **Smoothing the frequency too** costs voxel alignment (testcsi35_8: ACC
  0.024 → 0.029 ppm).

**Per-coil stage.** The polynomial is applied to each coil's own water, eddy
terms only.
- **A bug** first broke every real session. The frequency and the slow
  exponentials are collinear over a short reliable stretch, so the eddy-only
  variant now keeps each voxel's mean slope over the common window and smooths
  only the curvature (regression test in `tests/test_recon_ecc_poly.py`).
- **Corrected lock-down, mean |bias|** (two truths × two conditions, 100
  draws):

  | | Per voxel | Sum 3×3 | Sum 5×5 | Sum 7×7 |
  |---|---|---|---|---|
  | default | 11.2 | 9.4 | 7.3 | 6.1 |
  | per-coil poly4, eddy-only | 10.9 | 8.7 | 6.4 | 5.1 |
  | per-coil poly2, eddy-only | 10.8 | 8.6 | 6.4 | 5.0 |
  | per-coil poly4, frequency smoothed | 10.9 | 8.7 | 6.6 | 5.3 |
  | per-coil off + post-ZF poly4 eddy-only (Coello-faithful) | 11.8 | 9.8 | 7.0 | 5.3 |

- **Real data reverses it.** Test–retest relative to the default, V3–V8:
  eddy-only 1.24 [1.11, 1.36], frequency-smoothed 1.17 [0.95, 1.39]. Regional
  lines broaden slightly in about half the sessions, and SVS agreement is
  indistinguishable.
- **Why the simulation misjudged it:** real eddy transients are only weakly
  smooth across acquired voxels (adjacent r 0 to +0.42 on five scans), so the
  polynomial removes real coil-and-voxel phase structure. This is the third time
  the simulation has misjudged the per-coil stage (after per-coil ECC off and
  ECC at 64 with per-coil off). The coil model is the simulation's weak point.

**Not adopted.** Kept as documented options, off by default.

## Default recon: decision (2026-10-11)

**Keep the current default:** Fermi 75/40 per coil → per-coil ECC (taper) →
zero-fill 32 → smooth post-zero-fill ECC → HSVD. No brick, no prewhitening, no
apodisation.
- It is robust in vivo in every session, V2 included.
- It is mid-field on simulated bias, and among the settings that held up in
  vivo only ECC at 64 smooth with per-coil on beats it, and only per voxel.
- Its final stage is ECC after the last sum, which leaves per-voxel %SD exactly
  as without ECC.

**Recommended option** for per-voxel or targeted work: ECC at 64, smooth
throughout, per-coil ECC on (`--spatial kirchner --b0-source ecc
--od-ecc-reference smooth`).
- **For:** the only setting significantly more reproducible in vivo (0.86×
  default in V3–V8, Glu 0.73×); better simulated per-voxel bias.
- **Against:** worse simulated regional bias; V2's Gln sensitivity.

**Ruled out:** per-coil ECC off on any path, brick references, and the
polynomial references.

### Stage B, continued: per-shot SVS phase and tissue motion (2026-10-12)

**Existing SVS** (`scripts/csf_null/svs_shot_phase.py`; 172 voxels, rejected
studies excluded; the GE files keep all 196 averages).
- **Shot-to-shot residual-water phase** (detrended; thermal noise < 0.1°):
  thalamus 5.8°, insula 5.3°, basal ganglia (CHESS) 5.3°, hippocampus 7.7°,
  ACC 4.5°, PCC 4.3°, DLPFC 4.0°.
  - Deep vs cortical: 5.7 vs 4.2° (p = 1e-4). Frequency scatter is ~50 % higher
    in the deep voxels.
  - **It is unrelated to voxel CSF fraction** (ρ −0.07). The thalamus (CSF
    0.01) scatters most, which points to regional tissue motion (Greitz 1992),
    not CSF in the reference.
- **troy, default vs CSF-null SVS:** phase scatter is lower with CSF-null in 3/3
  pairs (PCC 4.4 → 3.9°, ACC 6.2 → 5.0°, 9/14 4.7 → 4.0°).
  - Each pair alone is ≈ 1–2 SE, and the order is not counterbalanced.
  - Frequency scatter is unchanged.

**Tissue-motion simulation** (`--motion-map` subcortical, `--deep-jitter`,
`--global-jitter`; `stage_b.py run_motion`).
- **Conditions:** measured (global 0.073, deep 0.068, CSF 0.5 rad) and stress
  (≈5×).
- **The CSF-null linewidth change is ≤ 0.04 Hz in every group** (all, moving,
  static, CSF > 0.2) and every arm. Still null.
- **Motion costs precision at the stress level:** default per-voxel NAA SD
  +35 %, calibration 0.79–0.81. ECC at 64 smooth is less affected (calibration
  0.87–0.90).
- **The model's limit:** a per-encode phase constant over the readout blurs
  across voxels but cannot broaden a line. That would need per-shot frequency
  jitter, which CSF-null did not reduce in troy.

**Conclusion:** no simulated mechanism (CSF reference, CSF pulsation, tissue
motion) reproduces troy's narrowing. Order or drift remains the leading
explanation. The prospective SVS study (stored singles plus PPU,
counterbalanced, a default–default repeat) decides it.
