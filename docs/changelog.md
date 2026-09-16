# Changelog

Versions are single-sourced from `src/mrsi_pipeline/__init__.py`;
`pyproject.toml` reads it through hatch's dynamic version.

---

## 0.9.2 — 2026-09-16

### Added

- **Absolute water-referenced SVS concentrations** (on by default for single
  voxels with an unsuppressed water reference; `--no-water-scale` to disable).
  The fit turns on LCModel water scaling (`DOWS`) against the **CSDE-free**
  acquired water we already reconstruct, with a **tissue-weighted** `WCONC`/
  `ATTH2O` derived per voxel from the segmentation composition and **3T literature
  relaxation** (Gasparovic 2006 tissue-water model; water T1/T2 Stanisz 2005 /
  Wansapura 1999; metabolite T1/T2 Mlynárik 2001 / Träber 2004 / Wyss 2018). The
  metabolite side is left at `ATTMET=1` and corrected **per metabolite** on the
  output, so inter-metabolite ratios are not biased by a single `ATTMET`. The SVS
  results CSV gains two columns: `conc_af` (LCModel's apparent, T2-uncorrected
  concentration) and `conc_mM_af` (fully relaxed, CSF-corrected). Metabolites with
  no literature T2 (macromolecules, lipids, the LCModel sum rows) are left blank
  rather than divided by 1. New module `mrsi_pipeline.quant.relaxation`.

### Unchanged

- **No existing number moves.** Water scaling only *adds* the two concentration
  columns; the `ratio_af`/CRLB/FWHM/SNR columns are as before. MRSI regional and
  per-voxel output, and SPF (no water reference), are byte-identical. `MRSIGeometry`
  now carries `te_ms`/`tr_ms` (read from `rhi_te`/`rhi_tr`) for the attenuation.

---

## 0.9.1 — 2026-09-15

### ⚠️ This release re-baselines single-voxel numbers (MRSI untouched)

Single-voxel ECC now references the **acquired unsuppressed water coherently** —
the same phase applied to both the metabolite and the water frames — instead of
phasing each suppressed frame to its *own* residual water. That per-frame path
gave the metabolite FID and the water reference different corrections, which
**de-cohered the mechanical gradient sidebands** (symmetric about water, scaling
with water) between them, so pure water subtraction (`metab − β·water`) could no
longer cancel them; on a strongly-suppressed train it also fit phase to noise and
**amplified** them. They surfaced as an echo-like beat near 4.0–4.1 ppm on the
modified-VAPOR single voxel — one SAGE does not show, because SAGE references the
water coherently.

The fix lets PWS cancel the sidebands and narrows the lines (NAA FWHM
0.096 → 0.076 ppm on the modified test, 0.096 → 0.086 default) — strictly better,
no drift regression. Reproduce pre-fix single-voxel numbers with
`mrsi-svs --ecc-per-frame`. **MRSI numbers do not move.**

### Added

- **HSVD residual-water removal** (`--remove-water` on `mrsi-recon`/`mrsi-svs`, a
  GUI checkbox), on both the MRSI and single-voxel paths. **Off by default** — the
  pipeline's own ECC already removes most of the residual-water dispersion (a
  one-sided FID's 1/Δf dispersive wing), so this is an opt-in extra that trims the
  remaining wing near the myo/Glx band, useful on the higher-residual suppression
  designs. Default runs are bit-for-bit unchanged; the manifest records the
  setting when on.
- **`mrsi-residual-water`** — measure the residual water a suppression train
  leaves (single voxel: absolute Mz/M0; MRSI: institutional units + ÷NAA, with a
  CSF-vs-parenchyma tissue split), for evaluating the CSF-null VAPOR designs.

### Fixed

- Single-voxel gradient-sideband echo near 4.0–4.1 ppm (see the re-baseline note).

---

## 0.9.0 — 2026-08-25 — release candidate

Functionally complete: one study directory holding a T1, a phase map and a
P-file goes to per-ROI metabolite summaries, for MRSI, single-voxel and
SIAM/SPF acquisitions, from the CLIs or the GUI.

**Not 1.0**, and the reason is specific: two measured differences against the
SAGE reference are understood but unresolved (see *Known differences*). Neither
affects reported ratios, and both are recorded in the code where they live.

### ⚠️ This release re-baselines every published number

Do not pool results across this boundary without re-running. Four changes each
move fitted values, and they compound:

| | effect |
|---|---|
| **anatomy pairing off-by-one** (`b062ec7`) | every CSV row previously paired a voxel's anatomy with its **neighbour's spectrum**, by one zero-filled voxel — 5 mm on the ACPC studies |
| **per-coil ECC is now the default** (`968dd6a`) | ~3 % median on every study |
| **pre-FFT origin shift** (`92cd98b`) | phase-only; magnitudes unchanged |
| **`press_mask` centring** (`b016d16`) | QC ratio only; no fitted number moves |

Measured on the gate-passing sub-voxel counts:

```
testcsi30 s8   125 -> 136      testcsi51 s6   138 -> 149
testcsi50 s8   107 -> 113      testcsi53       135 -> 142
```

The gates are tissue-based, so correct anatomy means correct selection and yield
rises. ⚠️ `testcsi50`'s `acc` falls 20 → 14 while `rmidfront` gains 36 → 44 —
the expected signature of a one-voxel misregistration being removed, a region
no longer borrowing its neighbour's voxels.

The reference tree was re-run and promoted; the previous one is kept beside it.

### Added

- **SIAM/SPF acquisitions** (`14b5b6c`) — phase-encoded files whose PRESS box is
  smaller than one acquired voxel. Per-coil ECC, average, 1D spectral FFT only;
  no Fermi and no zerofill. Detected automatically, labelled `spf<series>`, run
  from the existing **Single voxels** button and saved with the single-voxel
  results. ⚠️ ECC must be applied **per encode before averaging**: a sub-voxel
  source does *not* give flat k-space (247° phase spread measured), so averaging
  first cancels the signal — NAA S/N 3 against 76.
- **Per-coil ECC for single-voxel data** (`356cda3`), from the acquired
  unsuppressed water. Off by default; a checkbox on the Single voxels button
  (`8bd2bbb`). Mixed on testcsi30 — judge per voxel, and read the `.PS`.
- **`--ecc-lipid-limit`** (`437f3e1`, `aaaf809`) — refuses a sub-voxel's own
  residual water as the ECC phase reference where out-of-band lipid exceeds it,
  filling from a fitted surface. Off by default: it helps one study of three.
- **Multi-series studies** — `--series` on `mrsi-recon`, `mrsi-segment` and
  `mrsi-figures`, plus a GUI dropdown shared by Anatomy and Recon.
- Cortical and medial-temporal vocabulary: `hippo`, `amyg`, `acc`, `pcc`,
  `rmidfront`, `cmidfront`, `supfront`.

### Changed

- **`--ecc-per-coil` is the default** (`968dd6a`); `--no-ecc-per-coil`
  reproduces earlier runs byte-identically.
- Composition CSVs list only structures above 1 %, behind a fixed
  `gm`/`wm`/`csf`/`subcort` four-row prefix. Only that prefix is indexable by
  row; match everything below it by name.

### Fixed

- The anatomy pairing off-by-one (above). Labels are array indices;
  **16,16 is isocenter**, matching SAGE. The MATLAB's `_16_16.out` is our
  `voxel(15,15)` because it numbers 1–32 — a naming difference, not a
  disagreement.
- `press_mask` centred on the array midpoint `(n-1)/2` rather than `n/2`. k=0 is
  sampled and an even phase-encode count is asymmetric about it.
- A sub-voxel LCModel refuses to fit is written as a **blank row**, never
  dropped: the grid must stay a complete rectangle or every later row pairs with
  the wrong anatomy.

### Known differences from the SAGE reference

Neither affects reported ratios.

- **ky origin.** Reversing an even-length axis moves k=0 by one sample. Rolling
  it back reproduces SAGE's phase to 0.01° and improves Fermi agreement, but
  re-centres the Fermi window and breaks five sub-voxels in the out-of-band
  lipid corner (Cre+PCr %SD 5→21, 9→28). Not applied; reasoning recorded at the
  reversal in `recon/pfile_data.py`.
- **Coil combination weighting.** Spectra match SAGE in shape (median |corr|
  0.985 on strong voxels) with a smooth per-voxel intensity factor remaining.
  Eight candidate weightings excluded, including sum-of-squares. A real positive
  scalar per voxel, so metabolite ratios are untouched.

---

## Earlier

Development history predates this file; see the git log. The
`legacy-csv-2026-07` tag marks the last state before the recon was brought into
this repository.
