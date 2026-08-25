# Changelog

Versions are single-sourced from `src/mrsi_pipeline/__init__.py`;
`pyproject.toml` reads it through hatch's dynamic version.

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
