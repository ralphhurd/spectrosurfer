# Data directory (not versioned)

Everything under `data/` is git-ignored. Nothing here is committed — this file is
the only tracked item. Keep raw scans and derived tabular files on local disk or
external storage and point the pipeline at them.

## Expected inputs for one scan

Given a scan id `<sub>` (e.g. `testcsi53`):

| File | Meaning |
|------|---------|
| `<sub>_r_subcort_fixed.csv` | LCModel fit table (one row per sub-voxel; metabolite value, `%SD`, `/Cre+PCr` triplets). Grid must be reconciled/consistent with the segmentation extent. |
| `<sub>_percentages_gm.txt` | Gray-matter tissue fraction per `mask_value`. |
| `<sub>_percentages_wm.txt` | White-matter tissue fraction per `mask_value`. |
| `<sub>_percentages_put.txt` | Putamen tissue fraction per `mask_value`. |
| `<sub>_percentages_caud.txt` | Caudate. |
| `<sub>_percentages_pal.txt` | Globus pallidus. |
| `<sub>_percentages_thal.txt` | Thalamus. |
| `<sub>_percentages_ins.txt` | Insula. |
| `<sub>_percentages_nacc.txt` | Accumbens. |
| `<sub>_percentages_subcort.txt` | Union of subcortical structures (QC only). |

Each `.txt` file has a header line `mask_value tissue%` followed by one row per
sub-voxel. The number of data rows must equal `n_rows * n_cols` of the CSV grid.

The reference scan used during development lives at `~/Desktop/testcsi53`.
