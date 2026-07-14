# MRSI Segmentation–LCModel Pipeline

Joins per-structure tissue segmentation to LCModel metabolite fits and produces
**per-ROI metabolite summaries** (putamen, caudate, globus pallidus, thalamus,
insula, accumbens) for the CNI MRSI / AC-DC shim pilot.

This replaces a hand-assembled Excel workbook with a tested, reproducible
pipeline. Phase 2 (DICOM / T1 / phase-map visualization) is deferred.

## How the join works

The LCModel `.csv` grid labels (`Col`/`Row`) do **not** reliably match the
segmentation grid, so the pipeline reconciles them explicitly on a canonical
`mask_value` key instead of trusting the CSV's own labels:

- Grid dimensions `(n_rows, n_cols)` are **derived from the data** (e.g. a 140-FOV
  scan yields an 11×9 = 99 grid), not hardcoded.
- **Columns are the inner loop**:
  `mask_value = (row - row_min) * n_cols + (col - col_min) + 1`.
- Each `*_percentages_<structure>.txt` file lists `mask_value tissue%`; its entry
  count must equal `n_cols * n_rows` (validated).

### Aggregation

Per ROI × metabolite, over sub-voxels passing the gates, a **tissue-fraction
weighted mean** (and weighted SD) of the `metab/(Cre+PCr)` ratio:

```
weighted_mean = Σ(wᵢ·rᵢ) / Σ wᵢ        wᵢ = structure tissue%ᵢ,  rᵢ = metab/(Cre+PCr)ᵢ
```

Default gates (all configurable): `tissue% > 0.1`, metabolite `%SD < 30`,
`Cre+PCr %SD < 7`. The `999` `%SD` sentinel is excluded by the CRLB gate.

## Install

```bash
uv sync --extra dev
```

## Run

CLI:

```bash
uv run mrsi-pipeline --config config.toml
# or point at a data directory directly (see --help)
```

GUI:

```bash
uv run python -m mrsi_pipeline.ui.app
```

## Data

No data is committed. Place scan inputs under `data/` locally (git-ignored) or
pass explicit paths. See [`data/README.md`](data/README.md) for the expected
layout.

## Tests

```bash
uv run pytest
```

Integration tests that use a real scan are skipped unless the local data
directory is present.
