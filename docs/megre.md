# R2*/T2*, QSM and SWI in the MRS boxes (`mrsi-megre`)

Added 2026-10-02. It puts the single-voxel boxes and MRSI grids on the study's
multi-echo GRE and reports quantitative values inside each box and region, as
cpb-mrs does with ADC and SWI.

```bash
uv run --extra imaging mrsi-megre --data-dir ~/Desktop/MRS_data/cni/spectrowips/testcsi30 \
    --out-dir ~/Desktop/GUI_output
```

## Which studies

Only the **"FSPGR ME QSM 1x1x1.6"** series (`efgre3dME`, GE) is used. It's in
testcsi25–40:
- 12 echoes, TE 2.92–36.97 ms (ΔTE 3.09);
- 256² × 116 slices, 0.94 × 0.94 × 1.6 mm;
- magnitude, real and imaginary for every echo, told apart by the GE private tag
  (0043,102f).

testcsi41–53 have no multi-echo GRE: `mrsi-megre` says so and their columns stay blank.
The HOS B0 maps are already handled elsewhere and aren't used here. The full imaging
inventory is in `GUI_output/imaging_inventory/` (local).

## What it computes (`<study>_megre/`, NIfTI on the GRE grid)

| Map | How |
|---|---|
| `r2star`, `t2star` | Voxelwise log-linear fit of magnitude vs TE, weighted by S², over echoes above the noise floor; R2* clipped to 0–200 s⁻¹ |
| `qsm` (ppb) | Consecutive-echo phase → field (no spatial unwrapping needed: brain fields stay within ±162 Hz); V-SHARP (12 → 1 mm); early-stopped LSQR dipole inversion; mean over the lateral ventricles = 0 |
| `swi`, `swi_minip` | Homodyne-filtered phase (32 × 32 Hanning) at the echo nearest 20 ms → paramagnetic phase mask⁴ × magnitude; minIP over 8 mm |
| `brain_mask`, `qsm_mask`, `local_field_hz` | The masks and the background-removed field |

`megre_info.json` records the echo times, phase sign, reference offset and pipeline
version.

**Gotchas found on testcsi30:**
- **Slice sign alternation.** The GE reconstruction flips every other slice (π
  between neighbours). The loader detects it per axis and undoes it (`megre.unchop`).
- **Phase sign.** It's −1 for these data. With +1 the pallidus came out −107 ppb and
  WM +10: right order and size, but inverted.

## ⚠️ QSM is for comparisons, not absolute ppb

The inversion is unregularised early-stopped LSQR, the first stage of iLSQR. On a
simulated sphere it recovers about 70 % of the true susceptibility. Restricting the
unknowns to the brain recovered 96 % on the sphere, but on real data it turned residual
background into about 30 ppb of front-back shading and pushed the caudate to −6 ppb.

The free version is smooth and correctly ordered on testcsi30: pallidus 107 > putamen 76
> caudate 39 > thalamus 19 > WM −10 > cortex 5 ppb (CSF = 0). Use it to compare regions
and subjects within this pipeline, not against toolbox QSM. R2* has no such caveat:
testcsi30 gives pallidus 35, putamen 34, caudate 26, thalamus 22, WM 20, cortex 19 s⁻¹.

## Values in the boxes and regions

Maps are sampled trilinearly on the **same 1 mm lattice as the tissue composition**
(`box_offsets`).

**Single voxels** — new columns in `<study>_svs_results.csv`, from
`<study>_megre_svs.csv`:
- `r2s_median`, `r2s_sd`, `t2s_median_ms`, `qsm_median_ppb`, `qsm_sd_ppb`;
- cpb-mrs's SWI dark-spot measure: `swi_dark_fraction`, `swi_dark_volume_mm3`,
  `swi_largest_cluster_mm3`, `swi_n_clusters`. A spot is darker than the box median −
  2.5 × 1.4826 × MAD; clusters are 6-connected.

**MRSI** — new columns in the regional tables:
- Each sub-voxel is measured on its own cell lattice (`<scan>_megre_subvoxels.csv`).
- Each region pools the sub-voxels its fit used, with the fit's own weights
  (`<scan>_regions/*_weights.csv`): weighted mean of sub-voxel medians and a pooled SD.
- Columns: `r2s_median`, `r2s_sd`, `t2s_median_ms`, `qsm_median_ppb`, `qsm_sd_ppb`,
  `swi_dark_fraction`.

**Kept current:** `mrsi-svs` and `mrsi-recon` re-measure their new boxes from the
cached maps after each run, and `mrsi-refresh` re-merges from the saved sub-voxel CSVs.

## Figures (`<exam>_figures/`)

- **`<exam>_svs<N>_megre.png`:** rows T1 / R2* / QSM / SWI (minIP in the
  slice-parallel plane); columns are the box-frame planes through the box centre,
  oriented like the native axial/coronal/sagittal views. Box in yellow, SWI dark spots
  marked.
- **`<scan>_megre.png`:** an MRSI scan in the single-voxel layout: rows T1 / R2* /
  QSM / SWI minIP | SWI, columns the PRESS box's three planes, the box in yellow,
  SWI dark spots in red, and the analysed grid in cyan (the cells in the MRSI
  plane, the cell boundaries across the slab in the two through-slice planes).
  It replaced `<scan>_megre_grid.png` and `<scan>_swi_grid.png` (2026-10-05).
  The red is the regional tables' `swi_dark_fraction`, drawn: in each analysed
  sub-voxel (voxel size × slab thickness), plain-SWI samples below that cell's
  own median − 2.5 × 1.4826 × MAD. A structure that fills a cell, like the
  pallidum, sets the cell's own median and is not marked; a single voxel's
  figure uses its box's threshold, as its table does.
- **SWI minIP**: a sliding minimum-intensity projection along the GRE slice axis
  over 8 mm (5 slices of 1.6 mm), so veins, which run across slices, show as
  continuous dark lines (Reichenbach et al., Radiology 1997;204:272–277; Haacke
  et al., MRM 2004;52:612–618). It is exact only in planes parallel to the GRE
  slices, so the through-slice planes show plain SWI, and the red is marked on
  plain SWI everywhere.

## Cohort check (2026-10-02, 14 studies)

`GUI_output/imaging_inventory/megre_validation.py` (local): FastSurfer regions resampled
onto each GRE grid.

| region | R2* median [range] s⁻¹ | QSM median [range] ppb | retest \|Δ\| R2* / QSM (6 volunteers) |
|---|---|---|---|
| pallidum | 35.1 [28.3–39.2] | 114 [12–161] | 2.9 / 26 |
| putamen | 22.8 [20.5–36.3] | 39 [4–96] | 0.9 / 11 |
| caudate | 21.4 [19.7–25.9] | 40 [17–63] | 0.9 / 7 |
| thalamus | 21.5 [19.0–22.9] | 5 [−23–21] | 0.7 / 7 |
| WM | 20.1 [18.9–22.4] | −14 [−24–2] | 0.4 / 7 |
| cortex | 18.5 [17.5–20.0] | −2 [−10–14] | 1.0 / 8 |

- **R2\*** is ordered as in the literature. Its test–retest difference is small against
  the between-subject spread (putamen 0.9 vs SD 4.7), so it measures the person.
- **QSM** is ordered correctly and is reasonable in deep grey (putamen retest 11 vs SD 24
  ppb). In WM and cortex it is noise-dominated (retest ≈ SD).
- **testcsi31's QSM is unreliable** (pallidus 12 ppb, its retest testcsi40 84). Its GRE
  shows motion striping and the pallidus sits off the FastSurfer outline: subject motion,
  not the pipeline. Check `<study>_megre/` maps before using QSM from a study.
