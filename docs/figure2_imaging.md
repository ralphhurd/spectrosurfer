# Figure-2 Imaging — Quick Guide

Rendering panels **A, B, D** (and per-voxel phase statistics) from a single study
directory, in the GUI or from the CLI.

> This is the text version. A fully illustrated manual with screenshots and
> rendered panels can be generated locally; it is kept out of the repository
> because it embeds brain images.

## Overview

The application has two tabs: **Segmentation** (per-ROI metabolite analysis) and
**Figure 2 (imaging)**. This guide covers the imaging tab, which reproduces
Figure 2 of the AC/DC proposal from one study folder.

For a chosen study directory the tool auto-discovers three inputs — the **T1**
(`<exam>_*.dicom`, "T1w …"), the **HOS phase map** (`<exam>_*.dicom`, "GE
HOSpatch"), and the **P-file** (`<exam>_*pfile.7/P*.7`) — and produces:

- **Panel A** — sagittal and axial T1 localizers with the PRESS prescription box.
- **Panel B** — the higher-order-shim (HOS) B0 phase map in the 16-color LUT
  (±219 Hz), brain-masked, on sagittal and axial T1.
- **Panel C** — the analyzed sub-voxel spectra, one small plot per sub-voxel,
  laid out as the grid sits. **Produced** by the **Recon + fit** tab
  (`mrsi-recon`), because it needs the FIDs rather than the images, but
  **collected** by this tool: run the recon into the same `--out-dir` and it is
  copied in as `<exam>_panelC.png` beside A/B/D. See below.
- **Panel D** — the analyzed voxel grid over the anatomical T1 slice, with a
  central 3×3 color-coded macro grid (labelled `UL … BR`) and RAS orientation
  markers.
- **Phase stats** — a sortable table of per-voxel field-map statistics (Hz), also
  exported to `phase_stats.csv`.

All MRSI geometry (plane, FOV, grid size, PRESS box, oblique angle) comes from the
P-file header, so oblique and orthogonal acquisitions are handled automatically.

### Where the panels go

**Every panel is written to `<out-dir>/<exam>_figures/`**, whichever tool draws
it. The exam number is detected from the study directory by both the recon and
the imaging step, so the two cannot file the same study's panels in two places:

```
out/32599_figures/32599_panelA.png    imaging   T1, three planes
out/32599_figures/32599_panelB.png    imaging   B0 phase map
out/32599_figures/32599_panelC.png    recon     spectral array
out/32599_figures/32599_panelD.png    imaging   MRSI plane + grid
out/32599_figures/32599_panelE.png    segment   subcortical segmentation
out/32599_figures/editable/           imaging   TIFFs + ImageJ ROIs
```

A study whose directories carry no exam number falls back to
`<scan_id>_figures`, and one with neither to a bare `figures`.

⚠️ The **per-fit LCModel plots stay out of this directory** — they live in
`<scan>_regions/` and `<scan>_fits/` beside the `.RAW`/`.COORD` they came from.
That pairing is what makes them interpretable, and a dozen diagnostic pages
would swamp the five panels that are the actual figure.

### Panel E — the subcortical segmentation

Drawn by `mrsi-segment`, for the same reason panel C is drawn by the recon: that
is the step that has the labelled volume. It shows the segmentation on the
prescribed MRSI plane with the PRESS box and the analysed sub-voxel grid over
it — the check that the anatomy the tissue fractions count is where the spectra
are actually sampled, which on an oblique prescription is not what an axial view
would tell you.

It is written as part of the projection it checks, not left to the imaging step:
a figure that only appears if someone thinks to go and look is not evidence for
anything. `--no-panel-e` skips it, and a failure to draw it (no matplotlib, no
readable T1) prints a note and leaves the `.txt` files — those are the
deliverable; the figure is the evidence for them.

The imaging tab re-renders it live from the same volume, so it also appears
there as a panel and in an imaging export.

### Panel C — the spectral array

Panels A, B, D and E need images; panel C needs spectra, so it comes out of a
recon run rather than the imaging step. It is written straight into the figures
directory as `<exam>_panelC.png` — a user who never opens the imaging page would
otherwise find one panel loose at the output root and the rest filed. In the GUI
it is picked up automatically after the Recon tab finishes. Disable it with
`mrsi-recon --no-spectra-png`.

```bash
mrsi-recon   --data-dir ~/Desktop/mrsi_data/testcsi_test --out-dir ~/Desktop/out
mrsi-figures --data-dir ~/Desktop/mrsi_data/testcsi_test --out-dir ~/Desktop/out
# -> out/32599_figures/{32599_panelA,32599_panelB,32599_panelC,32599_panelD}.png
```

`mrsi-figures` finds it already in place and copies nothing. The scan id is
detected from `--data-dir`, so a batch writing every study into one `--out-dir`
still collects the right panel C per study without an extra flag; `--scan-id`
overrides it, `--panel-c` names a file explicitly, `--no-panel-c` skips the step.
Running `mrsi-figures` before any recon simply prints a note and writes the rest.

⚠️ A study fitted **before** this change has panel C at the output root as
`<scan_id>_panelC_spectra.png`. That location is still read — re-running a recon
to relocate one PNG would cost an hour of LCModel — but never written.

Each sub-voxel is divided by **its own** measured noise SD, so the y axis is in
units of noise and the shared scale compares SNR across the grid directly. On a
common arbitrary scale the central voxels merely look bigger, which tells you
nothing the geometry did not. The title records the recon settings, so two
panels can be compared:

```bash
mrsi-recon --data-dir ~/Desktop/mrsi_data/testcsi_test --no-fermi --ecc --no-ecc-zf
```

Two caveats worth knowing when reading it:

- Noise is **not** uniform across a reconned grid — Fermi apodisation and
  post-zerofill ECC both reshape it (see `recon/neff.py`) — and per-voxel
  normalisation deliberately hides that structure.
- The trace is the real part **after the recon's own phasing**, i.e. exactly what
  LCModel is handed in the `.RAW` files, not a re-phased-for-display version.

## Launching the GUI

```bash
uv sync --extra imaging          # once, to install the imaging dependencies
uv run python -m mrsi_pipeline.ui.app
```

Click the **Figure 2 (imaging)** tab.

## Selecting a study

1. Click **Browse…** (or type a path) and choose the study folder. The **Exam
   number** (imaging) and the Segmentation tab's **Scan id** auto-fill from the
   folder's contents, and the two tabs share the directory.
2. Click **Discover inputs** to confirm the detected T1, P-file, and phase series.
   If a study has more than one HOS map, pick one from **Phase series** (default =
   highest series number = final focal shim).
3. Click **Render A/B/D**. Panels appear as sub-tabs (A, B, D, Phase stats).

### Example 1 — ACPC-plane data (`~/Desktop/mrsi_data/testcsi_test`)

Exam **32599** / scan id **testcsi53**. An **ACPC-oblique** acquisition:

- Panel D is a **reformatted** oblique slice; orientation markers read
  **A/S** (top) · **P/I** (bottom) · **R** (left) · **L** (right).
- Grid is **9×9**; the central 3×3 macro voxels are color-coded `UL … BR`.

### Example 2 — Legacy data (`~/Desktop/mrsi_data/testcsi_legacy`)

Exam **25364** / scan id **testcsi25**. A 140-FOV **orthogonal-axial** acquisition:

- No oblique reslice is needed; markers read **A** (top) · **P** (bottom) ·
  **R** (left) · **L** (right).
- Grid is **9×11** (AP indices 11–21 vs. 12–20 for the square case). The central
  3×3 macro is still color-coded.

The grid size is derived per axis as `round(PRESS_size / voxel)` to the nearest
odd number — 9×9 for the 5 mm ACPC case, 9×11 for the 4.375 mm 140-FOV case.

## Controls

| Control | Effect |
|---|---|
| **T1 level / T1 window** sliders (in Render options) | Live grayscale adjustment on all panels; **Auto** restores the default. |
| **Grid outlines in D** | Toggle the native full grid (9×9 or 9×11). On by default. |
| **3×3 boxes in D** | Toggle the 9 colour-coded macro boxes + labels independently. **Off by default.** Toggling re-renders quickly and stays on the current panel. |
| **Brain-mask fraction** | Threshold (fraction of the magnitude's 95th percentile) hiding out-of-brain phase in Panel B. `0` disables. |
| **Phase range ±Hz** | LUT range for Panel B (default 219). |
| **Oblique / Orthogonal FOV** | Display fields of view (mm) for D and A/B. |
| **A/B second view** | Show the second view of panels A and B as the prescribed **MRSI plane** (default) or the native **axial**. For an ACPC study the MRSI plane is oblique: the T1 is 1 mm isotropic so its reformat is essentially lossless, while the phase map (2.19 mm in-plane × 3.29 mm slice) is interpolated — mild at typical tilts of ~13°. For an orthogonal (e.g. legacy axial) study the MRSI plane *is* the axial plane, so both options are identical. |
| **Export…** | Writes everything into an `<exam>_figures/` subdirectory of the folder you pick, with the ImageJ-editable rasters/ROIs in `editable/` inside it (see below). |

## Command line

The same panels can be produced headlessly:

```bash
uv run mrsi-figures --data-dir ~/Desktop/mrsi_data/testcsi_test --exam 32599 \
    --out-dir out/ --export-editable
```

Use `--pfile/--t1/--phase` to point at inputs explicitly instead of discovery,
`--phase-range`, `--mask-frac`, `--t1-level/--t1-window`, and `--no-subvoxels`
to adjust; see `uv run mrsi-figures --help`.

`--exam` is optional — it is detected from the `<exam>_*.dicom` / `*pfile.7`
subdirectories when omitted, and each study writes its own `<exam>_figures/`
folder, so batching is a plain loop:

```bash
for d in ~/mrsi_data/*/ ; do uv run mrsi-figures --data-dir "$d" --out-dir ~/out || true ; done
```

## Export layout

Exports are grouped per study and every file carries the exam prefix:

```
GUI_out/                              ← the chosen folder
├── testcsi53_core_results.csv        ← Segmentation tab exports here, beside the figures
└── 32599_figures/
    ├── 32599_panelA.png
    ├── 32599_panelB.png
    ├── 32599_panelD.png
    ├── 32599_phase_stats.csv
    └── editable/
        ├── 32599_A_sagittal_t1.tif     16-bit T1
        ├── 32599_A_mrsi_t1.tif
        ├── 32599_B_sagittal_phase.tif  32-bit float, Hz
        ├── 32599_B_mrsi_phase.tif
        ├── 32599_D_mrsi_t1.tif
        ├── 32599_D_grid_RoiSet.zip     ImageJ ROI set (grid + PRESS box)
        └── 32599_D_grid.json           same polygons as JSON
```

The second-view files are tagged `_mrsi_` or `_axial_` to match the **A/B second
view** setting. If no exam number is known the folder is simply `figures/` and the
prefix is omitted.

The **Export…** dialog opens by default in a **`GUI_out`** folder beside your input
tree — for a study at `~/…/mrsi_data/<study>` that is `~/…/GUI_out` (created on
first use), keeping `mrsi_data` for inputs only, next to the CLI `out` /
`server_out` folders. The Segmentation tab defaults to that same folder and writes
`<scan_id>_<metabolites>_results.csv` as a **sibling** of `<exam>_figures/`.

## Phase statistics

`phase_stats.csv` (and the **Phase stats** tab) report per-voxel B0 field-map
statistics in Hz — `mean_hz, sd_hz, min_hz, max_hz, median_hz, n_samples` — for
the 9 macro voxels (`level = 3x3`, labels `UL … BR`) and every sub-voxel
(`level = sub`, labels `col,row`), with each voxel's RAS center (`R, A, S`).

Each voxel is sampled over its **full 3-D volume** — the in-plane extent *and*
the complete slice thickness from the P-file (e.g. 10 mm) — not just a plane.
Samples sit at sub-interval midpoints (strictly inside the voxel, never on its
faces) at a fixed density of ~1 mm in-plane and ~2 mm through-plane, so a 5×5×10 mm
sub-voxel yields 125 samples and a 15×15×10 mm macro voxel 1125. `n_samples`
reports how many survived the brain mask.

Orientation labels on the panels are derived from each plane's own axes, so they
follow whichever view is displayed (axial → A/P, sagittal → S/I and A/P,
ACPC-oblique → A/S over P/I, with R/L left-right in radiological convention).
