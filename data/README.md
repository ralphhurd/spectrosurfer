# Data directory (not versioned)

Everything under `data/` is git-ignored. Nothing here is committed — this file is
the only tracked item. Keep raw scans and derived tabular files on local disk or
external storage and point the pipeline at them.

## Expected inputs for one scan

Given a scan id `<sub>` (e.g. `testcsi53`):

| File | Meaning |
|------|---------|
| *(any name)* `.csv` | LCModel fit table (one row per sub-voxel; metabolite value, `%SD`, `/Cre+PCr` triplets). Grid must be reconciled/consistent with the segmentation extent. **The name doesn't matter** — the file is identified by its `Col , Row , ...` header, so it's found even if it's named `<sub>_r_subcort.csv`, the legacy `<sub>_r_subcort_fixed.csv`, or anything else. Result/QC CSVs written by this program are ignored. Use `--csv-suffix` only to disambiguate if a folder somehow holds more than one LCModel export. |
| `<sub>_percentages_<token>.txt` | **Preferred.** Tissue fraction per `mask_value` for region `<token>`, one row per sub-voxel (contiguous `1..N`). |
| `<sub>_<token>_subvoxel_value_selection.txt` | **Fallback**, used when the `_percentages_` file for that region is unavailable. Reduced/sparse: lists only the non-zero sub-voxels; absent `mask_value`s are treated as tissue 0 and filled against the grid. |

Every region found under **either** layout is auto-discovered and reported under
its token, so a region that only ever got reduced still appears.

**ROI regions** are any `<token>` you provide — the lab set is `put` (putamen),
`caud` (caudate), `pal` (globus pallidus), `thal` (thalamus), `ins` (insula),
`nacc` (accumbens), but an arbitrary `<sub>_percentages_newlocation.txt` is
reported too, as `newlocation`.

**Reserved tokens** are not reported as ROIs:

| Token | Role |
|-------|------|
| `gm` / `wm` | Gray/white tissue fractions — used for the optional `gm/(gm+wm)` gate. |
| `subcort` | Union of subcortical structures — QC only. |

Each `.txt` file has a header line `mask_value tissue%` followed by one row per
sub-voxel. The number of data rows must equal `n_rows * n_cols` of the CSV grid.

To analyze a specific subset instead of all discovered regions, use
`--structures put caud …` (CLI) or a `structures = [...]` list in the config.
