# Segmentation Analysis — Quick Guide

Per-ROI, tissue-weighted metabolite summaries from a segmentation + LCModel study,
in the GUI (**Segmentation** tab) or from the CLI.

## What it does

For each anatomical region it joins the per-sub-voxel tissue fractions to the
LCModel fit table on a canonical `mask_value` grid, applies quality gates, and
reports a **tissue-fraction-weighted mean and SD of the `metab/(Cre+PCr)` ratio**
per region.

Inputs in the study directory (all auto-discovered):

- **LCModel CSV** — identified by its `Col , Row , …` header, so the filename does
  not matter (`<scan>_r_subcort.csv`, the legacy `_fixed` variant, or anything
  else). CSVs this program writes are ignored.
- **Region tissue files** — either the full `<scan>_percentages_<region>.txt`
  (preferred) or the reduced `<scan>_<region>_subvoxel_value_selection.txt`
  fallback (sparse; absent sub-voxels are treated as 0 and filled to the grid).
- `gm` / `wm` fractions (for the optional gm gate) and `subcort` (QC) are
  **reserved** and never reported as ROIs. Every other region — including novel
  ones — is discovered and reported under its file token.

## Running in the GUI

```bash
uv run python -m mrsi_pipeline.ui.app        # Segmentation tab is the default
```

1. **Data directory / Scan id** — pick the study folder; the **Scan id** fills in
   automatically from the folder's files (shared with the imaging tab).
2. Choose a **metabolite set** and **gate** thresholds (below).
3. **Run** to populate the per-ROI results table; **Export…** to write CSV/JSON.
   The filename defaults to `<scan_id>_<metabolites>_results.csv` — e.g.
   `testcsi25_core_results.csv`, `testcsi25_all_results.csv`, or for an Alt set the
   resolved names, `testcsi25_NAA-Glu+Gln_results.csv`. The dialog opens in
   **`GUI_out`** (a sibling of your `mrsi_data` input folder, created on demand),
   or in whatever folder the Figure-2 tab last exported into. The CSV sits
   *beside* `<exam>_figures/`, not inside it:

   ```
   GUI_out/
   ├── testcsi25_core_results.csv
   └── 25364_figures/…
   ```
4. **Load config… / Save config…** read and write a TOML file with the same
   settings the CLI's `--config` uses, so choices move between GUI and CLI.

## Choices

### Metabolite set

| Option | Metabolites reported (ratio to Cre+PCr) |
|---|---|
| **Core** | `NAA`, `Gln`, `Glu`, `Glu+Gln` (matches the workbook's Overview tabs). |
| **Alt** | A custom, comma-separated list you type. Names are **case-insensitive** and match the CSV's columns (e.g. `naa, glu+gln`, `Lac`, `NAA+NAAG`). |
| **All** | Every metabolite present in the CSV (except the `Cre+PCr` denominator). |

The denominator is always `Cre+PCr`; it is required and not reported against
itself.

### Gates

A sub-voxel contributes to a region only if it passes all enabled gates. Defaults
are carried from the lab workbook; all are adjustable.

| Control (GUI label) | Default | Meaning |
|---|---|---|
| **tissue% >** | `0.1` | Include the sub-voxel if its structure tissue fraction exceeds this (its fraction is also the aggregation weight). |
| **metab %SD <** | `off` | CRLB limit on the metabolite **under study**. Off since 2026-08-05: it selects on the value rather than the quality — `%SD = SD/value`, so a larger fitted value passes more easily. Measured rho(ratio, %SD) −0.53 to −0.91, and the sub-voxels it kept averaged **94–205 % higher** than those it rejected. Set a number to reproduce prior work. |
| **Cre+PCr %SD <** | `10` | CRLB limit on the denominator fit. Was `7` (the workbook's value) until 2026-08-04: on reconned data that sat at the median of the grid, so it decided roughly half the sub-voxels. |
| **Enable gm/(gm+wm) gate** | off | Optional gray-matter restriction (partial-volume handling is already covered by tissue-fraction weighting, so this is off by default). |
| **gm/(gm+wm) >** | `0.5` | Threshold used only when the gm gate is enabled. |

All comparisons are strict (`>` / `<`), so a value exactly on a threshold is
excluded.

## Reading the results table

One row per (region, metabolite):

| Column | Meaning |
|---|---|
| `structure` | Region token (`put`, `caud`, …, or a novel one). |
| `metabolite` | Metabolite name. |
| `weighted_mean` | Tissue-fraction-weighted mean of `metab/(Cre+PCr)`. |
| `weighted_sd` | Tissue-fraction-weighted SD (`NaN` if fewer than 2 sub-voxels pass). |
| `weighted_se` | Standard error of the weighted mean, **corrected for zero-fill correlation** (below). Blank when the interpolation factor is unknown. |
| `n_voxels` | Number of sub-voxels that passed the gates. |
| `effective_voxels` | Σ of tissue weights — the effective number of fully-occupied sub-voxels (≤ `n_voxels`). |
| `n_in_structure` | Sub-voxels with tissue% above the threshold (before quality gating). |
| `n_excluded_quality` | How many of those the CRLB/gm gates dropped (`n_in_structure − n_voxels`). |

`n_excluded_quality` is the reliability flag: a region where most sub-voxels were
gated out rests on very little data. For example `caud, Gln` with
`n_in_structure = 11`, `n_voxels = 1`, `n_excluded_quality = 10` reports a mean
from a *single* voxel (and so a blank `weighted_sd`). A `NaN` `weighted_mean`
means every candidate sub-voxel was gated out.

There is no separate QC file — these counts live in the one results table.

### Precision

Floating-point columns are shown and exported to **2 decimal places**, with
trailing zeros kept (`0.80`, not `0.8`) so a column reads as a table. Counts stay
whole numbers. `fwhm_ppm` is the one exception at **3 decimals** — linewidths run
0.05–0.09 ppm, so 2 dp would round every ROI to `0.06` or `0.09` and throw the
measurement away.

A **blank** cell means *not measurable* (e.g. `weighted_sd` with a single passing
sub-voxel), never a value that rounded to zero. The GUI table, the terminal
output and the CSV all use the same rule, so they cannot disagree. JSON export
stays numeric, since it is read by programs rather than pasted into tables.

### SNR and linewidth (when the CSV provides them)

Some LCModel exports append per-sub-voxel `FWHM (ppm)` and `SNR` columns *after*
the metabolite triplets. Older CSVs without them run unchanged — the columns are
simply absent rather than blank — so legacy studies need no special handling, and
an `S/N` spelling is recognised as `snr`. When present they are carried through
and averaged over the **same gated sub-voxels** as each row, adding:

| Column | Meaning |
|---|---|
| `fwhm_ppm` | Tissue-weighted mean linewidth over the contributing sub-voxels. |
| `snr` | Tissue-weighted mean per-sub-voxel SNR. |
| `snr_roi_effective` | *Estimated* SNR of the ROI-averaged measurement (below). Blank unless the interpolation factor is given. |

**It is auto-derived from the study's P-file.** When a `*pfile.7/P*.7` sits in
the data directory, the factor is read straight from the GE header
(`zerofill ÷ acquired matrix` per axis — 32/16 = 2.0, 32/14 ≈ 2.286), so
`snr_roi_effective` is populated with no manual step. The CLI and GUI report
which value was used and that it came from the pfile.

The manual control is an **override** for the pfile-less case: in the GUI it is
the **interp factor** field at the bottom of the Gates box (it reads `unknown`
until you set it, and shows the auto-derived value in the status line after a
run); `--interp-factor` is the CLI equivalent and `interp_factor` the config
key. A value you set always wins over the pfile. With neither a pfile nor a
manual value the column stays blank rather than assuming √N.

### Standard error of the weighted mean

`weighted_se` is **not** `weighted_sd / √effective_voxels`. Sub-voxels are
interpolated from a coarser acquired grid and are not independent — the same
reason `snr_roi_effective` cannot use √N. Using
`N_independent = effective_voxels / f²`:

```
weighted_se = weighted_sd × f / √effective_voxels
```

The naive form understates the error bar by roughly `f` (≈2× on current
protocols). Because `f` is auto-derived from the P-file this needs no setup; when
`f` is unknown the column is blank rather than reporting an uncorrected SE.

### Grid cross-check (P-file)

When a P-file is present, the derived grid shape is also checked against the
P-file's analyzed grid (PRESS box ÷ voxel — 9×9 for the 5 mm ACPC case, 9×11 for
the 4.375 mm 140-FOV case). This catches a **uniformly truncated** LCModel export
— whole trailing rows dropped still looks like a smaller complete rectangle to
the CSV alone, but disagrees with the P-file — and fails that scan loudly rather
than analysing a wrong grid. No P-file, no cross-check; the complete-rectangle
check on the CSV's own span still applies either way.

**On averaging SNR.** Combining N spectra improves SNR by √N *only if their noise
is independent*. Recon sub-voxels are not: the grid is zero-filled (e.g. 14×14 →
32×32), so neighbours are correlated by the interpolation. Pass `--interp-factor`
(= `zerofill / matrix` per axis — 32/16 = 2.0, 32/14 ≈ 2.286) and the independent
count is estimated as

```
N_independent     = effective_voxels / interp_factor²
snr_roi_effective = snr × √max(N_independent, 1)
```

Concretely, a 3×3 block of a 2.29×-interpolated grid is only ~1.15 independent
samples, so SNR rises ~7 % (6.67 → 7.14) — **not** the ×3 a naïve √9 implies.
Without `--interp-factor` the column is left blank rather than asserting a gain.

## Command line

```bash
uv run mrsi-pipeline --data-dir ~/Desktop/mrsi_data/testcsi_test --scan-id testcsi53 \
    --metabolite-set core --out results.csv
```

Useful flags: `--metabolite-set core|alt|all`, `--alt-metabolites naa glu+gln`,
`--structures put caud …`, `--tissue-threshold`, `--metab-crlb`, `--denom-crlb`,
`--gm-gate`/`--gm-min`, and `--config file.toml` (flags override the file). See
`uv run mrsi-pipeline --help`.

`--scan-id` is optional — it is detected from the files in `--data-dir` when
omitted. With `--out-dir` the results are auto-named
`<scan_id>_<metabolites>_results.csv`, which makes batching a
plain loop over study folders:

```bash
for d in ~/mrsi_data/*/ ; do uv run mrsi-pipeline --data-dir "$d" --out-dir ~/out || true ; done
```

Example `config.toml`:

```toml
data_dir = "/Users/ralphh/Desktop/mrsi_data/testcsi_test"
scan_id  = "testcsi53"
metabolite_set = "core"

[gates]
tissue_threshold = 0.1
# metab_crlb = 30   # off by default; see below
denom_crlb = 10
```

See also [`figure2_imaging.md`](figure2_imaging.md) for the imaging (Figure 2)
tab, and [`../data/README.md`](../data/README.md) for the expected input files.

## Where the fits and the fractions come from

The Results tab consumes two things, both produced by earlier tabs into the same
output root: the fits from **Recon + fit** — a study CSV named
`<scan_id>_r_subcort.csv` — and the tissue fractions from **Anatomy**, the
`<scan_id>_percentages_<token>.txt` files. Until those steps have run the page
says so rather than reporting an error: a folder holding only a P-file, a T1 and
a phase map is the normal starting point, not a broken study.

Regions are merged across the study directory and the output root, so regions no
segmentation can supply — `middle3x3`, `UR3x3` — stay with the study while the
anatomy comes from the output root.

The GUI does not accept an externally produced LCModel CSV. A P-file is required
in any case, so the fits originate in the pipeline; `mrsi-pipeline` on the
command line keeps that path for legacy studies.

## Sub-voxel gates

Beside the ROI table is a **Sub-voxel gates** tab: one row per (structure,
sub-voxel) with its tissue fraction, its `Cre+PCr` and per-metabolite `%SD`,
whether it passed, and — when it did not — which gate stopped it, in the order
the gates apply (tissue%, gm fraction, denominator `%SD`, metabolite `%SD`).

It answers the question the ROI table raises but cannot settle: `n_excluded_
quality` says a structure lost 18 of 22 sub-voxels; this says which 18 and why.
The same table is written by a recon run as `<scan_id>_voxel_gates.csv`.

It is derived from the same gate functions the aggregation uses, so the counts
cannot disagree — that equivalence is asserted in `tests/test_gate_report.py`.
