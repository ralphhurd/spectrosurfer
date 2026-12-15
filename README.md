<p align="center"><img src="docs/assets/logo/spectrosurfer_logo.svg" alt="SpectroSurfer" width="480"></p>

# SpectroSurfer — MRSI Segmentation–LCModel Pipeline

*SpectroSurfer* is the display name of this pipeline; the package and its command-line
tools keep their `mrsi-*` names (`mrsi-recon`, `mrsi-segment`, `mrsi-web`, …).

Joins per-structure tissue segmentation to LCModel metabolite fits and produces
**per-ROI metabolite summaries** for the CNI MRSI / AC-DC shim pilot.

Any anatomical region is supported: every `<scan>_percentages_<token>.txt` file
in the data directory is discovered automatically and reported under its file
token (`put`, `caud`, `pal`, `thal`, `ins`, `nacc`, or an arbitrary one like
`newlocation`). The `gm`, `wm`, `csf` and `subcort` files are reserved (tissue classes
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
`Cre+PCr %SD < 10`. The `999` `%SD` sentinel is excluded by the CRLB gate.
The denominator limit was the workbook's `7` until 2026-08-04; pass
`--denom-crlb 7` to reproduce that.

## Install

New to Python / setting up a fresh machine? See **[INSTALL.md](INSTALL.md)** for
step-by-step instructions (no prior Python needed — `uv` installs it for you).
For a headless Linux server, see **[docs/server_install.md](docs/server_install.md)**.

The shared recon/LCModel core is a separate package, installed from a sibling folder
named `mrs-core`, so clone both side by side:

```bash
git clone https://github.com/ralphhurd/spectrosurfer-core.git mrs-core
git clone https://github.com/ralphhurd/spectrosurfer.git mrsi-lcmodel-pipeline
cd mrsi-lcmodel-pipeline
uv sync --extra gui --extra imaging --extra dev
```

Fitting also needs LCModel (not bundled) and an LCModel basis set for your sequence.
The default is `slaser_30ms_37c_std.basis` (sLASER TE 30, 37 °C, no GSSG; available
from the author). Point `$MRSI_BASIS` at your copy, or pass `--basis`. The optional
`slaser_30ms_37c_GSSG.basis` adds GSSG, and a fit with it also reports GSH+GSSG;
`slaser_30ms_37c_2HG.basis` adds a simulated 2HG entry (for glioma studies). Keep them
in the same folder and the GUI basis picker offers them.

## Citing

Please cite the archived release: **SpectroSurfer**, Zenodo,
[doi:10.5281/zenodo.25107172](https://doi.org/10.5281/zenodo.25107172) (all versions;
each release has its own version DOI), and see [`CITATION.cff`](CITATION.cff).
Changes per release are in [docs/changelog.md](docs/changelog.md).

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

The tabs run in the order the work happens, each consuming the previous stage's
output. Pick the study folder once — all four share it, and one output root
(set on the Recon tab) receives everything they produce.

1. **Recon + fit** — reconstructs the P-file, fits every sub-voxel with LCModel,
   then fits each anatomical region from the averaged FIDs. Writes the study
   CSV, panel C, and the per-sub-voxel gate report. This is where a study
   starts: **no externally produced LCModel CSV is needed**, and a folder holding
   only a P-file, a T1 and a phase map is the normal input.
2. **Anatomy** — segments the T1 with FastSurfer (~2 min, CPU, no FreeSurfer
   licence) and projects the labels onto the MRSI grid, writing the
   `<scan>_percentages_<token>.txt` files step 3 consumes plus **panel E**, the
   subcortical segmentation with the sub-voxel grid and PRESS box. A progress
   bar tracks the segmentation, driven by FastSurfer's own per-plane log. The
   labelled volume is cached, so a re-run only re-projects. Leave **Labelled
   volume** empty in the normal case; fill it in to project a segmentation you
   were given instead of producing one. See
   [docs/segmentation-local.md](docs/segmentation-local.md).
   **Reference image** picks the series shown and drawn on (a T2 or FLAIR from the
   same exam, say); FastSurfer still runs on the T1. **Draw ROI…** paints up to
   three named ROIs (a lesion, edema, …) slice by slice, with a box-slice stepper
   and NIfTI import; each becomes its own region `roi_<name>`, with its own regional
   fit in the Results and on the web pages.
3. **Results** — the per-ROI metabolite analysis over the fits from step 1 and
   the tissue fractions from step 2, plus a **Sub-voxel gates** table showing
   which sub-voxels passed and, for the rest, which gate they failed. **Load
   config…** / **Save config…** read and write the same TOML the CLI's `--config`
   does, so settings move freely between them. See
   [docs/segmentation.md](docs/segmentation.md) for the metabolite-set and gate choices.
4. **Figure 2 (imaging)** — enter a data directory + **exam number** (e.g. `32599`)
   and it discovers the T1, phase-map, and P-file subdirectories, renders panels
   A/B/D/E — and shows panel C from step 1 — with adjustable window/level and
   brain-mask fraction, and exports PNGs + phase stats + ImageJ overlays.
   Panel E is re-rendered live from step 2's labelled volume; it is simply
   absent until the study has been segmented. Every panel — including the ones
   step 1 and step 2 draw — is written to `<out-dir>/<exam>_figures/`. Requires
   the `imaging` extra. See
   [docs/figure2_imaging.md](docs/figure2_imaging.md) for a step-by-step guide.

`mrsi-pipeline` on the command line still reads an externally produced CSV: that
is the legacy path, and what keeps old and new results comparable.

## Figure panels (imaging, optional)

Reproduces panels **A/B/D** of the AC/DC proposal Figure 2 from raw inputs — the
isotropic T1 (DICOM), one HOS B0 phase map (DICOM), and the GE P-file. All MRSI
geometry (oblique plane, voxel grid, PRESS box) is derived from the P-file header.

```bash
uv sync --extra imaging
uv run mrsi-figures \
  --pfile /path/to/Pxxxxx.7 \
  --t1    /path/to/T1_dicom_dir \
  --phase /path/to/hos_b0map_dicom_dir \
  --out-dir figures/ \
  --export-editable
```

Everything lands in an `<exam>_figures/` subdirectory of `--out-dir`, with each
file exam-prefixed: `panelA.png` (prescription on sagittal + the MRSI plane),
`panelB.png` (16-color phase map ±219 Hz, brain-masked), `panelD.png`
(color-coded voxel grid on the MRSI plane), and `phase_stats.csv` (per macro/sub
voxel B0 stats in Hz). The second view of A/B is the prescribed MRSI plane by
default (`--ab-plane axial` for the native axial). Grayscale window/level is
configurable (`--t1-window/--t1-level` or `--t1-clip LO HI`). With
`--export-editable` an `editable/` subdirectory adds 16-bit TIFF T1 planes,
32-bit-float (Hz) phase planes, and an ImageJ `RoiSet.zip` + JSON of the
grid/PRESS overlays — so you can window and re-LUT in ImageJ/Fiji.

## Data

No data is committed. Place scan inputs under `data/` locally (git-ignored) or
pass explicit paths. See [`data/README.md`](data/README.md) for the expected
layout.

### Where a study's files live

A study directory holds **only what came off the scanner**; everything the
pipeline derives is written to, and read back from, `--out-dir`:

| `--data-dir` (acquisition) | `--out-dir` (produced) |
|---|---|
| T1 DICOM series | LCModel CSV (`mrsi-recon`) |
| B0 phase map | `<scan>_percentages_<token>.txt` (`mrsi-segment`) |
| P-file | figures, QC, results |
| non-anatomical regions, e.g. `middle3x3`, `UR3x3` | |

Pass the same `--out-dir` to `mrsi-segment`, `mrsi-recon` and `mrsi-pipeline`
and a study needs nothing but a T1, a phase map and a P-file to run end to end:

```bash
mrsi-segment  --data-dir ~/Desktop/mrsi_data/study --out-dir ~/Desktop/out/study
mrsi-recon    --data-dir ~/Desktop/mrsi_data/study --out-dir ~/Desktop/out/study
mrsi-pipeline --data-dir ~/Desktop/mrsi_data/study --out-dir ~/Desktop/out/study
```

**The out-dir wins on conflict**, and regions are merged from both trees — so a
region only one tree has (`middle3x3` in the study, `thal` in the out-dir) is
still found. To supply your own tissue fractions instead of segmenting, drop
`<scan>_percentages_<token>_external.txt` into the study directory: an
`_external` file is a **fallback**, used only where nothing was generated, so
running `mrsi-segment` later silently takes over without your having to remove
it. See [`docs/segmentation-local.md`](docs/segmentation-local.md).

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
