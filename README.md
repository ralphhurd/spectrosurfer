# MRSI Segmentation–LCModel Pipeline

Joins per-structure tissue segmentation to LCModel metabolite fits and produces
**per-ROI metabolite summaries** for the CNI MRSI / AC-DC shim pilot.

Any anatomical region is supported: every `<scan>_percentages_<token>.txt` file
in the data directory is discovered automatically and reported under its file
token (`put`, `caud`, `pal`, `thal`, `ins`, `nacc`, or an arbitrary one like
`newlocation`). The `gm`, `wm`, and `subcort` files are reserved (tissue classes
/ union, used for gating and QC, not reported as ROIs).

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

New to Python / setting up a fresh machine? See **[INSTALL.md](INSTALL.md)** for
step-by-step instructions (no prior Python needed — `uv` installs it for you).

For an already-set-up dev machine:

```bash
uv sync --extra dev
```

## Run

CLI:

```bash
# Flag-driven:
uv run mrsi-pipeline --data-dir /path/to/scan --scan-id testcsi53 --out results.csv

# Or from a reusable TOML config (flags still override it):
uv run mrsi-pipeline --config config.example.toml
uv run mrsi-pipeline --config config.example.toml --scan-id othercase
```

See [`config.example.toml`](config.example.toml) for all options (`--help` too).

GUI:

```bash
uv run python -m mrsi_pipeline.ui.app
```

The GUI has **Load config…** / **Save config…** buttons that read and write the
same TOML format as the CLI's `--config`, so settings move freely between the two.

## Data

No data is committed. Place scan inputs under `data/` locally (git-ignored) or
pass explicit paths. See [`data/README.md`](data/README.md) for the expected
layout.

## How this differs from the legacy workbook

The workbook took a **plain (unweighted) mean** of the ratio over gray-matter
gated sub-voxels. This pipeline instead uses a **tissue-fraction weighted mean**
(partial-volume aware) and leaves the `gm/(gm+wm)` gate **off by default** (still
available via `--gm-gate`). The deterministic stages — grid reconciliation, the
`mask_value` join, and the CRLB/tissue gating — match the workbook exactly; only
the final combination step is redesigned.

## Validation

- **Deterministic cross-check** (in `tests/test_integration.py`): on the
  reference scan the caudate selection reproduces the workbook's `Caud` tab
  (`tissue% > 0.1` → mask values `{7, 8, 16, 17, 26}`), and the `mask_value`
  join direction is confirmed (`mask 23 ↔ Col 16, Row 14`, putamen tissue 1.0).
- **Unit tests** cover parsing (sci-notation / `999`), grid geometry on 9×9 and
  11×9 grids, and the weighted-mean math on hand-computed cases.

## Tests

```bash
uv run pytest
```

Integration tests that use a real scan are skipped unless the local data
directory is present (override the path with `MRSI_TEST_DATA=/path/to/scan`).
