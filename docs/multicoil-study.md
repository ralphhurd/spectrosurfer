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

### Stage B: CSF-null vs default suppression

*(20 paired draws per cell; running.)*
