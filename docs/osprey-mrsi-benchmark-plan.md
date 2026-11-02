# Benchmark plan: SpectroSurfer (LCModel) vs Osprey-MRSI

Status: **scoped by RH, 2026-11-01** (decisions in §7). Nothing is built yet; Osprey runs
wait on RH's MATLAB license.

## 1. Goal

Compare SpectroSurfer's fit (LCModel 6.3-1N, default recon and controls) with
Osprey-MRSI's linear-combination model ([HJZollner/osprey-mrsi], MIT) on the same
spectra. Two kinds of data:

1. **Ground truth.** Simulated spectra with known metabolites and backgrounds, which
   score bias (estimate − truth) and precision (SD against the reported CRLB).
2. **In vivo.** The V3–V8 cortical test-retest pairs and the subcortical slab scans,
   which score repeatability (CVintra, ICC), agreement with SVS, and agreement
   between the two fitters.

The question it answers: are the biases we report (Glu/Glx background
sensitivity, MYO −1 mM, NAA/NAAG and Cre/PCr trades, GABA high) LCModel- and
spline-specific, or common to linear-combination modelling at this S/N and
linewidth?

## 2. Benchmark data already on disk (keep)

| Set | Location | Content |
|---|---|---|
| **ACC background six-ways** | `~/Desktop/ideal_ref/background_six_ways/` | ACC truth metabolites × {native ACC, cortical wm75, putamen} non-metabolite background × FWHM {0.038, 0.043} at S/N 35. 100 noisy draws plus a noiseless FID per condition (`.RAW`), with LCModel's fits. Truth and settings are in `benchmark_manifest.json` (README there). ~0.9 GB. |
| Putamen six conditions | `~/Desktop/ideal_ref/subcort/conditions/put/` | Putamen truth × FWHM {0.038, 0.057} × S/N {38, 19, 13}, 100 draws each. |
| ACC / wm75 six conditions | `~/Desktop/ideal_ref/conditions/{acc,wm75}/` | Cortical truths × own width / 0.05 × S/N 1, ½, ⅓. |
| sim_cortical / sim_subcort | `MRS_data/mrsi_sims/` | Full synthetic MRSI P-files with ground-truth labels, which exercise recon + regional fitting end to end. |
| In vivo | `MRS_data/cni/spectrowips/` + `GUI_output/` | V3–V8 cortical pairs; L-BG slab scans; SVS ACC/BG voxels. All on current defaults since 2026-10-30. |

Generators: `scripts/ideal_ref/background_six_ways.py`, `ideal_conditions.py
[--set subcort]`, `scripts/synthetic/build_sim_{cortical,subcort}.py`. The draws use
fixed seeds, so each set can be regenerated if a folder is lost.

## 3. What has to be built

### 3.1 NIfTI-MRS export (needed: Osprey-MRSI reads NIfTI-MRS, not GE P-files)

**Status 2026-11-01:** the single-voxel writer and reader are built
(`src/mrsi_pipeline/io/nifti_mrs.py`, `tests/test_nifti_mrs.py`).
- ~~On-disk data equal spec2nii's `raw` conversion~~ (wrong, corrected 2026-11-02): NIfTI-MRS
  holds our FIDs **unconjugated**. spec2nii's Siemens DICOM conversion stores exactly our
  Siemens reader's FID, and Osprey's loader then reads NAA at 2.02 ppm. spec2nii's
  LCModel `raw` converter conjugates, the opposite of its vendor converters for our data.
- The six-ways set is exported (`scripts/benchmark/export_six_ways.py` →
  `background_six_ways/nifti_mrs/`, 12 files, identical to the `.RAW` draws).
- **MRSI grid writer, built 2026-11-01.**
  - `write_mrsi` / `write_recon` / `read_mrsi` write `[col, row, 1, t]` with the RAS
    affine from `MRSIGeometry`. Voxel (i, j) is `cell_center(i + col0, j + row0)`.
  - Two files: the full zero-filled grid and the analysed PRESS-box crop.
  - `mrsi-recon --nifti-mrs` writes `<scan>_mrsi.nii.gz` and `<scan>_mrsi_box.nii.gz`.
  - Checked on sim_cortical_8 (`scripts/benchmark/check_nifti_orientation.py`):
    - voxel FIDs equal the fit's `.RAW` (to the `.RAW`'s own text precision);
    - the ground-truth ACC fraction sampled through the NIfTI affine correlates
      r = 0.995 with the pipeline's own ACC percentages (columns flipped 0.76, rows
      flipped 0.64).
- Next: a visual check in FSLeyes (fsleyes-plugin-mrs) against the T1, before Osprey.

Osprey-MRSI reads Philips natively; Siemens and GE must be converted to NIfTI-MRS
first ([wtclarke/spec2nii], BSD-3). spec2nii can't do this for our data: it
lists GE MRSI, but its GE data path lacks the `probe-sl3` mapper, which is why
`recon/pfile_data.py` exists (recon-plan §2). Conversion must therefore come from
**our reconstruction**, written with the `nifti-mrs` package (already installed
through spec2nii; v1.4.1).

- `mrsi_pipeline/io/nifti_mrs.py`:
  - `write_mrsi(recon, path)`: the reconstructed grid as complex FIDs,
    `[x, y, z, t]`, with the affine from the P-file geometry (`MRSIGeometry`, the
    same row/col/normal convention as `recon.spatial.kspace_to_image`).
    - Header extension: SpectrometerFrequency, ResonantNucleus `1H`, EchoTime,
      RepetitionTime, the sequence name, and the recon settings as a
      SpectroSurfer-specific key.
    - Options: coil-combined (default), or per-coil with `DIM_COIL`.
  - `write_svs(fid, path, ...)`: a 1×1×1 voxel (regional sums, simulated draws).
    - The draws of one condition go in one file with `DIM_DYN`, or one file each.
  - Water reference written alongside (the `_ref` naming Osprey expects; to be
    confirmed with Osprey's loader).
- **Validation:**
  - the round trip through `nifti_mrs` and spec2nii's own checks;
  - orientation against dcm2niix/T1 in FSLeyes (fsleyes-plugin-mrs);
  - one sub-voxel's spectrum identical before and after;
  - the affine reproduces the PRESS-box overlay of panel E.
- CLI: `mrsi-recon --nifti-mrs` (writes beside the fits) and a standalone
  `mrsi-export-nifti` for existing outputs. The sims get it through the same
  writer.

### 3.2 NIfTI-MRS import (in scope, RH 2026-11-01)

**Status 2026-11-01:** single-voxel import is built into `mrsi-svs` (`svs/nifti.py`;
docs/svs.md, "NIfTI-MRS single voxels"). RH's choices:
- our own combine/ECC/PWS for `DIM_COIL`/`DIM_DYN`;
- a water reference when given, for ECC and mM;
- a basis that must match (sLASER TE 30 or `--basis`).

**MRSI grids, built 2026-11-02** (`recon/nifti_grid.py`):
- `mrsi-recon --pfile grid.nii.gz` and `mrsi-segment --pfile grid.nii.gz` take a
  NIfTI-MRS grid.
- Our exports round-trip exactly (region files and regional fits identical on
  sim_cortical_8). Foreign grids get geometry from the affine.
- **Foreign-grid geometry, built 2026-11-02:** `mrsi-nifti-geometry` writes the acquired
  matrix and PRESS box to a `<stem>.geometry.json` sidecar. Verified exact on a
  stripped copy of sim_cortical_8.
- Remaining:
  - 3D and coil-resolved grids;
  - a T1 given as NIfTI for segmentation (segmentation still finds the T1 as DICOM in
    the study folder).

Reading NIfTI-MRS would let SpectroSurfer fit data from other vendors (spec2nii
from Siemens twix/DICOM, Philips) and Osprey's example MRSI data, and makes the
benchmark two-way (each tool on the other's preprocessed spectra).

- An `io` reader to the same in-memory spectra the LCModel writer takes.
- The regional path needs a grid ↔ segmentation geometry from the affine (as
  `grid/reconcile.py` does for the P-file).

### 3.3 Osprey-MRSI runner

- **Runtime:**
  - Osprey-MRSI needs **MATLAB ≥ 2017a** plus the Optimization and Statistics
    toolboxes, and SPM12 for segmentation.
  - Neither the Mac nor svid3 has MATLAB; only Octave 11 is on the Mac.
  - Octave is unlikely to run Osprey's GUI or toolbox calls, but could be tried
    headless while the license is renewed (§7.1).
- **Job file:** Osprey's single-file job, written by a small script
  (`scripts/benchmark/osprey_job.py`) from the benchmark manifest. It points at the
  NIfTI-MRS files and the basis, and turns off steps that would change the data
  (alignment, eddy current correction) where the inputs are already processed.
- **Basis:** Osprey-MRSI ships pre-simulated basis sets, among them
  `fit/basissets/mrsi/BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat` (GE unedited sLASER,
  TE 30, no MM; Osprey adds its own MM/lipid terms in the fit). Two Osprey runs:
  - **fully default:** Osprey's GE sLASER TE 30 basis plus its MM model (the method as
    shipped);
  - **our metabolite basis:** imported, with Osprey's MM model. This separates basis
    from fitter.

  Osprey also imports LCModel `.basis` files. Use
  `slaser_30ms_37c_no_mm_pol_Oct_22.basis`, so both fitters see the same metabolite
  model.
  - MM and lipid handling differ (Osprey's default MM basis vs LCModel's simulated
    MM + spline). Per §7.3, Osprey runs with its own default MM model.
- **Outputs:** Osprey's tables (amplitudes, ratios to tCr, CRLB), parsed into the
  same columns as `regional_results_all.csv` (`structure`, `metabolite`,
  `ratio_af`, `crlb_af`, …).

### 3.4 Scoring (`scripts/benchmark/score.py`)

- **Ground truth:**
  - per metabolite and condition: bias (mean estimate − truth) as ratio to tCr
    and in mM (truth tCr), and SD;
  - CRLB honesty: median reported CRLB against the empirical SD, in absolute
    units (the rule in `precision-absolute-sd`);
  - failed-fit counts;
  - the same box-plot figure (`ideal_conditions.figure`, LCModel and Osprey side by
    side).
- **In vivo:**
  - CVintra / CVinter / ICC as in `tr2.py` (to be committed as
    `scripts/test_retest/cv_icc.py`);
  - Bland–Altman of Osprey against LCModel per region;
  - MRSI against SVS agreement.
- **MRSI-specific** (Osprey fits per voxel; we fit regional sums):
  - Osprey per voxel → tissue-weighted regional mean;
  - LCModel on the same regional sums;
  - Osprey on our regional sums (exported as a single voxel).

  This separates "fitter" from "voxel versus regional" differences.

## 4. Phases

| Phase | Deliverable | Depends on |
|---|---|---|
| 0 | RH's answers to §7. MATLAB access settled. | — |
| 1 | NIfTI-MRS writer for single-voxel spectra; the six-ways set exported; Osprey fits it (single voxel, no MRSI machinery). First bias comparison. | MATLAB |
| 2 | NIfTI-MRS writer for the MRSI grid, with affine validation; sim_cortical exported; Osprey-MRSI run on the grid with the sim's truth labels. | 1 |
| 3 | In vivo: V3–V8 cortical pairs and subcortical slabs through Osprey-MRSI; repeatability and SVS agreement for both fitters. | 2 |
| 4 | NIfTI-MRS import; Osprey's example datasets through SpectroSurfer. | 1 |
| 5 | Write-up for Paper 1 (or a separate benchmark note). | 1–3 |

Phase 1 is the cheapest decisive test: it needs no MRSI geometry, and the
six-ways set isolates the background. If Osprey shows the same background-driven
Glu swing (+0.05 to −0.07 in ratio), the effect is generic to linear-combination
modelling; if not, it is LCModel's spline.

## 5. Tests

- `tests/test_nifti_mrs.py`:
  - writer round trip (data, dwell, frequency, TE);
  - the affine against `MRSIGeometry` for a 16×16 cortical and a 14×14 subcortical
    header;
  - the `DIM_DYN` layout for draws.
- Scoring unit tests on synthetic tables.
- The full suite keeps passing, and `main` keeps the legacy CSV path green.

## 6. Risks

- **MATLAB availability** (blocking).
- Osprey-MRSI is young (about 55 commits, no release). Pin a commit and record it.
- **Basis and MM mismatch** can dominate the comparison. Hence the matched and
  default runs.
- Osprey's preprocessing may realign or re-phase already-processed spectra. Turn
  it off, or record it.
- **No subject data in git:** NIfTI-MRS exports of in vivo data are subject data.
  They go to `GUI_output`/`--out`, never the repo; the in vivo NIfTI files must be
  git-ignored like the P-files.

## 6b. Phase 1 run, 2026-11-02

- **Osprey-MRSI:** b0bd1b1590 at `~/Desktop/osprey-mrsi`, branch `spectrosurfer-r2026b`
  with `scripts/benchmark/osprey_patches/`:
  - 0001 drops lsqnonlin's `CheckGradients`, which R2026b rejects (a debugging flag,
    false by default);
  - 0002 removes `libraries/pad/pad.m`, an unused duplicate of `op_pad` that shadows
    MATLAB's `pad()` and breaks `optimoptions`.

  SPM12 isn't installed; `scripts/benchmark/matlab_shims/spm_check_version.m` stands in
  for the platform check only.
- **Fitter:** `Osprey_gLCM`, called per draw as `mrsi/MRSI_gLCM_wrapper.m` calls it, via
  `scripts/benchmark/osprey_six_ways.m`. It uses the default MRSI procedure
  `3Step_Spline_invivo_Reg_Optim_MRSI.json`, with `MMLipLCModel.json` MM/lipids and
  zero-fill on. No MRSI preprocessing is applied, since the sims are clean. The
  parallel pool must be opened explicitly (`parpool('Processes', N)`); an automatic
  pool crashes in `-batch`.
- **Runs:**
  - "default": Osprey's `BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat`;
  - "our basis": our `.basis` converted by `scripts/benchmark/osprey_basis_from_lcmodel.m`
    (names mapped to Osprey's, ppm relabelled 4.65 → 4.68, CrCH2 from Osprey's basis, H2O
    added as `io_LCMBasis` does).

  The procedure fits no glycine.
- **Scoring:** `scripts/benchmark/score_six_ways.py`, per-draw ratio to tCr against the
  truth.

## 7. Decisions (RH, 2026-11-01)

1. **MATLAB:** RH is renewing a Stanford MATLAB license for the benchmark. Until then,
   build and test everything up to the Osprey call: export, import, job files and
   scoring.
2. **Scope:** through MRSI, using **our raw sims**: phases 1–2 (six-ways single voxels,
   then sim_cortical / sim_subcort MRSI grids). In vivo (phase 3) is not in the
   current scope.
3. **Basis/MM:** Osprey runs with **its own default macromolecule solution**. There is
   no LCModel-matched Osprey run. The metabolite basis is still our LCModel `.basis`,
   imported (to be confirmed: Osprey may need its own simulated basis to pair with
   its MM model).
4. **NIfTI-MRS import:** yes, in scope (§3.2).
5. **Unit of comparison:** Osprey's native per-voxel MRSI output, against our
   per-voxel fits and our regional values. If Osprey can produce regional values (its
   atlas-based analysis), compare regionally too.
6. **Coordination:** run independently for now; no contact with the Osprey-MRSI
   author yet.

Revised phases: 1 → 2 → 4 (import) as the build order; phase 3 (in vivo) deferred;
phase 5 write-up after 2.

[HJZollner/osprey-mrsi]: https://github.com/HJZollner/osprey-mrsi
[wtclarke/spec2nii]: https://github.com/wtclarke/spec2nii
