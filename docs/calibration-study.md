# LCModel %SD calibration: a Monte Carlo study

**Question.** LCModel derives %SD (its Cramér–Rao bound) assuming the fitted
spectral points carry independent noise. Does each processing choice leave that
bound honest? recon-plan §2.4a showed empirically that apodisation does not, and
§2.4c *estimated* that post-zero-fill ECC understates %SD by ~1.14×. Neither had
been measured against a known answer.

**Measure.** The calibration ratio, per arm × estimator × metabolite:

    mean over draws of LCModel's reported SD  (pct_sd / 100 × concentration)
    -------------------------------------------------------------------------
    SD across draws of the concentration itself

Reproduce with:

```bash
uv run --extra imaging mrsi-bias calibration --truth ~/Desktop/truth/testcsi53_sum.COORD --out-dir ~/Desktop/sim_calibration/full200 --replicates 200 --workers 18
```

**Compare arms on absolute SDs.** In `calibration_summary.csv`, use
`reported_sd` / `empirical_sd` (concentration units) and `mean_conc`. The
`*_pct` columns divide by each arm's own mean, so an arm that biases a
metabolite low reads as less precise for the same absolute error. The
calibration ratio itself is computed per draw in concentration units, so it is
unaffected. (The %-based arm comparisons quoted below predate this switch; the
arms' means differ by a few % at most, so their conclusions stand.)

Code: `src/mrsi_pipeline/sim/calibration.py`. Outputs: `calibration_fits.csv`
(every fit), `calibration_summary.csv`, `calibration_manifest.json`,
`calibration_sum5x5.png`. `--summarise-only` rescores without refitting.

## Method (2026-10-08 run)

- **Phantom:** the bias-study forward model (`sim/phantom.py`), single coil,
  run through the pipeline's own recon functions.
  - 16×16 acquired, zero-filled to 32×32, FOV 160 mm, box 45×50 mm.
  - 0.05 ppm Voigt (the in-vivo median), basis-built metabolites from the
    testcsi53 whole-grid truth.
  - Residual water 27× the metabolite peak.
  - Measured eddy transient (0.65 rad spread, τ 40 ms).
  - Per-voxel B0 SD 2.21 Hz.
  - Fermi 75/40 in every arm.
- **Noise:** k-space noise per phase encode, calibrated to centre-voxel LCModel
  S/N 8.0 (sigma 0.01773 relative). **200 independent draws**; draw *r* is
  seed *r* in every arm, so arms differ only in processing.
- **Arms:**

  | Arm | Processing |
  |---|---|
  | `none` | no ECC |
  | `ecc_nominal` | ECC on the acquired grid |
  | `zfecc_brick` | post-zero-fill ECC, brick-wall reference |
  | `zfecc_smooth` | post-zero-fill ECC, smooth reference (the current default) |
  | `lor1`, `lor2`, `lor4` | the default, then Lorentzian 1, 2 or 4 Hz |
  | `gau2`, `gau4` | the default, then Gaussian 2 or 4 Hz |
  | `trunc200` | the default, then truncation at 200 ms (the §2.4a control) |

  HSVD water removal (CLI defaults) runs before LCModel in every arm.
- **Estimators:**
  - each of the centre 3×3 sub-voxels fitted alone, scored voxel by voxel and
    averaged;
  - sum-then-fit over the centre 3×3, 5×5 and 7×7, as the regional fits do.
- **Fitting:** the production LCModel control. 24,120 fits, 90 min on 18 cores.

## Results

**1. LCModel is not calibrated at 1 even with no processing.** Unprocessed, it
reports about 1.15–1.3× the true scatter (per voxel and in sums). That is
consistent with its regularised fit (baseline and lineshape priors) being a
biased estimator, which can scatter less than its own CRLB. `calibration_vs_none`
in the summary compares each arm with `none`.

⚠️ **Read the ABSOLUTE calibration first** (corrected 2026-10-11). It says
whether a reported %SD can be trusted; 1 is honest. The ratio to `none` mixes
two things:
- the arm's own effect;
- LCModel's over-reporting of the no-ECC baseline. That over-reporting is
  largest in unaligned sums (1.19–1.57 here) and grows with S/N.

An arm that aligns voxels raises the summed S/N, and LCModel then over-reports
less. So the ratio to `none` makes a regional understatement look larger than
it is. The first version of this document led with those ratios.

**2a. Absolute calibration, 200 draws** (NAA+NAAG / Glu / GPC+Pch / MYO; 1 =
honest):

| Arm | Per voxel | Sum 3×3 | Sum 5×5 | Sum 7×7 |
|---|---|---|---|---|
| none | 1.30 / 1.17 / 1.12 / 1.22 | 1.34 / 1.17 / 1.19 / 1.26 | 1.34 / 1.20 / 1.34 / 1.22 | 1.32 / 1.28 / 1.34 / 1.19 |
| zfecc_brick | 1.29 / 1.16 / 1.15 / 1.20 | 1.28 / 1.12 / 1.22 / 1.19 | 1.30 / 1.15 / 1.33 / 1.15 | 1.28 / 1.21 / 1.38 / 1.11 |
| zfecc_smooth | 1.28 / 1.16 / 1.17 / 1.21 | 0.91 / 0.83 / 0.92 / 0.85 | 0.75 / 0.76 / 0.89 / 0.72 | 0.82 / 0.79 / 0.83 / 0.70 |
| lor1 | 0.61 / 0.58 / 0.60 / 0.56 | 0.59 / 0.56 / 0.57 / 0.51 | 0.52 / 0.53 / 0.58 / 0.49 | 0.51 / 0.55 / 0.57 / 0.52 |
| trunc200 | 0.61 / 0.56 / 0.58 / 0.52 | 0.64 / 0.58 / 0.61 / 0.50 | 0.59 / 0.57 / 0.61 / 0.51 | 0.62 / 0.59 / 0.63 / 0.50 |

**2b. Calibration relative to no-ECC, 200 draws** (see the warning above). Each range spans NAA+NAAG,
Cre+PCr, Glu, GPC+Pch and MYO.

| Arm | Per voxel | Sum 3×3 | Sum 5×5 | Sum 7×7 |
|---|---|---|---|---|
| ecc_nominal | 0.97–1.04 | 0.95–1.05 | 0.96–1.00 | 0.92–1.01 |
| zfecc_brick | 0.98–1.02 | 0.94–1.03 | 0.94–0.99 | 0.92–1.03 |
| **zfecc_smooth** | **0.99–1.04** | **0.67–0.77** | **0.56–0.66** | **0.59–0.62** |
| lor1 / lor2 / lor4 | 0.47–0.53 / 0.33–0.42 / 0.25–0.32 | 0.41–0.48 / 0.31–0.38 / 0.25–0.31 | 0.39–0.44 / 0.32–0.38 / 0.25–0.35 | 0.39–0.44 / 0.32–0.38 / 0.27–0.37 |
| gau2 / gau4 | 0.41–0.48 / 0.27–0.36 | 0.39–0.49 / 0.26–0.34 | 0.40–0.44 / 0.28–0.34 | 0.39–0.45 / 0.30–0.35 |
| trunc200 | 0.43–0.51 | 0.40–0.52 | 0.41–0.47 | 0.42–0.47 |

**3. The smooth reference understates REGIONAL %SD while making precision
slightly worse.** The two sides of the ratio, summed 5×5:

| Arm | NAA+NAAG reported / true | Glu reported / true | MYO reported / true |
|---|---|---|---|
| none | 5.0 / 3.7 % | 12.4 / 10.3 % | 20.1 / 16.4 % |
| zfecc_brick | 4.7 / 3.6 % | 11.3 / 9.8 % | 19.1 / 16.6 % |
| **zfecc_smooth** | **3.2 / 4.2 %** | **8.8 / 11.6 %** | **11.3 / 15.6 %** |
| lor2 | 2.7 / 6.2 % | 6.6 / 15.0 % | 6.3 / 14.9 % |

- In absolute terms, the default's regional calibration is 0.70–0.92 in this
  condition (table 2a).
  So regional %SD from the default recon understates the true scatter by about
  10–30 %. The "1.6× relative to no-ECC" quoted here first is mostly the
  no-ECC baseline's own over-reporting.
- **Per-voxel %SD (which the gates use) is unaffected.**
- **The brick reference gets the same concentrations with an honest %SD.**
- Apodisation and truncation understate %SD about 1.6–3.3× in absolute terms
  (2–4× relative to no-ECC), and also *increase* the true
  scatter (per-voxel NAA 5.5 → 7.1 % at Lorentzian 1 Hz). Their apparent
  precision is entirely false.

**4. Mechanism (hypothesis, not yet tested).**
- The effect appears only after summing, and only with the smooth reference.
- The smooth phase model continues deterministically through the signal-free
  tail. This decorrelates the noise *between* sub-voxels there, so the summed
  noise floor drops without any gain in information. That is §2.4/§2.4c's
  "information-neutral" decorrelation, here measured at 0.70–0.92 absolute
  (~1.6× relative to no-ECC, which overstates it) rather than the
  estimated 1.14×.
- It also explains why smooth raised N_eff on real data (troy 8_2: 169 → 230):
  that gain is this decorrelation.
- A direct test: inter-sub-voxel noise correlation in the tail, brick vs smooth.

**5. Concentration bias** (summed 5×5, vs truth):

| Arm | Glu | MYO |
|---|---|---|
| none | +12.8 % | −23.4 % |
| smooth | +8.6 % | −18.1 % |
| brick | +16.1 % | −25.3 % |

- NAA, tCr and GPC+Pch are within ±2 % in every ECC arm.
- The MYO bias is the known linewidth effect (check_sim_truth).

## Stage 0: the simulated P-file matrix with current defaults

The 60-cell `mrsi_data_sims` matrix was refitted with today's defaults into
`~/Desktop/out_sims_2026-10`, with a centred 7×7 region added to every cell.
`check_sim_truth.py` **passes** (worst gated |bias| 17.3 %, tolerance 20 %;
August 15.7 %). The bias changes are small: MYO −1 to −2 points at the broad
end, Glu −4 points at 0.07 ppm.

These sims have 32 real coil sensitivities but **no eddy transient and no B0
spread**, so ECC has nothing to model. Their regional %SD hardly moved
(August → now), consistent with the mechanism above, and they cannot test the
calibration result. Five seeds per cell is too few to calibrate anything.

A fix was needed first: `io/sources._is_standard` rejected the simulated layout
(`sim_pfile.7/P00000.7`), so every sim cell failed to resolve. Fixed and tested.

## Further conditions (2026-10-08): 0.03 ppm, and the cortical S/N

Six arms, 200 draws each. **Absolute** calibration of smooth ZF-ECC in the sums
(all four metabolites, 3×3 to 7×7):
- 0.79–1.02 at 0.03 ppm / S/N 8;
- 0.85–1.14 at 0.03 ppm / S/N 16 (brick 0.93–1.12).

Calibration relative to no-ECC in the summed 5×5
(Glu / MYO):

| | 0.05 ppm, S/N 8 | 0.03 ppm, S/N 8 | 0.03 ppm, S/N 16 |
|---|---|---|---|
| brick ZF-ECC | 0.95 / 0.94 | 0.97 / 0.99 | 0.75 / 0.79 |
| smooth ZF-ECC | 0.63 / 0.59 | 0.68 / 0.69 | 0.71 / 0.71 |

- **At the cortical S/N (16), the brick reference decorrelates the tail too**
  (adjacent r 0.08, summed variance 0.22). More S/N keeps the water above the
  floor longer, so each sub-voxel's frequency is applied deep into the tail.
  "Brick stays honest" holds at S/N 8, not at 16.
- **In absolute terms both ZF-ECC arms are near 1 at S/N 16** (Glu 1.00 /
  0.95), because unprocessed LCModel over-reports more there (1.34–1.36).
- **The size of the effect depends on the field model.** With a continuous
  intravoxel field (the Kirchner runs) smooth ZF-ECC's summed calibration is
  0.76–0.89× no-ECC, against 0.56–0.66× with a piecewise-constant field. Report
  the field model with any number.
- **At S/N 16 many NAA and GPC+Pch entries are rounding-limited**; Glu and MYO
  carry the conclusion.

## Caveats

- **One condition** (0.05 ppm, S/N 8), one coil, one truth.
- **Integer %SD:** in the sums NAA and tCr run at 2–5 %SD and are flagged
  `rounding_limited`. The conclusions rest on Glu, MYO and GPC+Pch, which show
  the same pattern.
- The sim "centred" regions centre on mask_value 42 (row 4, column 5 of the
  9×9), one column off the true centre. This is a legacy convention, kept so
  the blocks nest; the phantom uses true-centre blocks.
- Per-coil ECC (also a default) is untested here; that needs the multi-coil
  P-file check with an eddy transient added.

## Next

1. **The mechanism test:** tail noise correlation, brick vs smooth.
2. **A decision on the default** `--ecc-reference` (RH): CLAUDE.md lists smooth
   as provisional pending exactly this comparison.
3. Widen to 0.03 ppm and a second noise level.
4. The multi-coil P-file check with eddy and B0 added (`mrsi-sim-pfile`
   `--eddy-scale`/`--b0-sd-hz`).

## Correction (2026-10-11)

The multi-coil before-vs-after-sum experiment (`docs/multicoil-study.md`)
showed that a ratio to no-ECC exaggerates any regional understatement.
Unaligned no-ECC sums are themselves over-reported by LCModel, up to 1.5–1.75
for Glu. The absolute values are the ones to quote:
- **Single coil, piecewise field** (table 2a): smooth ZF-ECC's sums are
  0.70–0.92 at S/N 8. This is a real understatement, smaller than first stated.
- **0.03 ppm:** 0.79–1.14.
- **Multi-coil, after-zero-fill ECC:** 0.85–1.33.

**Per voxel, every ECC arm matches no-ECC.** The before-vs-after experiment
traces this to the correction coming after the last sum. The regional
decorrelation is real and deterministic (an oracle phase gives the same).

