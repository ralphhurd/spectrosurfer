# Changelog

Versions are single-sourced from `src/mrsi_pipeline/__init__.py`;
`pyproject.toml` reads it through hatch's dynamic version.

---

## Unreleased

**No change to default results for GE data.**

- **New: Siemens twix (`.dat`) single voxels.** The `.dat` files in a Siemens session
  folder, or one folder below it (e.g. `dat_file/`), are read with pymapvbvd. This
  covers Syngo XB10, which spec2nii refuses. Each file becomes voxel `svsmid<MID>`
  (`svsmid155` from `meas_MID00155_...`), listed beside the scanner DICOM of the same
  scan.
  - Coils are combined here: noise-whitened SVD, or water first-point weights when the
    file has a water reference.
  - The averages are frequency/phase registered.
  - `--exclude-coils` works for these voxels.
  - Checked against the scanner DICOM on 7T phantom data (svs_se, svs_st): the spectra
    match (|r| 0.997 and 0.9996), with the same peak frequency and voxel geometry.
  - Adjustment scans, localizers and scouts are skipped by filename. CSI and stub files
    are skipped with a message.
  - The run warns when the basis does not match the acquisition's field, TE or sequence.
- **Fix:** a Siemens DICOM holding spectroscopic imaging (CSI) was read as one long
  single voxel. It is now refused, and skipped in discovery.
- **Fix:** single voxels with different dwell times or point counts in one run (Siemens
  svs_se and svs_st in one session) were all fitted with the first voxel's LCModel
  DELTAT/NUNFIL. Each timing now gets its own control.

## 0.12.2 — 2026-12-17

**No change to default results.**

- **Fix:** manual ROIs and the chosen reference image were ignored for studies with two
  MRSI acquisitions of one series (scan ids `<base>_<series>_<n>`, e.g. `..._8_1`): the
  fit ran without the ROI regions although the Figures tab drew them. Re-run Recon + fit
  for such studies. The MRSinMRS single-voxel row now reports the version that made the
  fits (recorded per voxel in the SVS manifest), not the version writing the checklist.

## 0.12.1 — 2026-12-14

**No change to default results.** New tools for lesion (tumor) studies, plus the
basis-name change.

- **Manual ROIs:** "Draw ROI…" on the Anatomy tab paints up to three user-named ROIs on the
  reference series (brush, erase, polygon, undo, NIfTI import with BraTS value mapping).
  Each is its own region `roi_<name>`, overriding the FastSurfer labels underneath so the
  fractions still partition, and gets its own regional fit shown in Results and on the web
  regional and study pages. Water content per ROI is unset by default (the FastSurfer tissue
  underneath is used for water scaling). ROI regions get no tCr-anchored mM. Stored as
  `<scan>_seg/manual_roi.nii.gz` + `.json` (`segmentation/manual_roi.py`).
- **Editor navigation:** slice stepping (◀ ▶, arrow keys) with an "MRSI box slice k / N"
  readout and Go to box; FastSurfer outlines and MRSI box contours.
- **Reference image:** the segmentation page can pick any same-exam series (e.g. T2/FLAIR)
  for display and drawing (`reference.json`; a different frame of reference is refused).
  FastSurfer still runs on the T1. `mrsi-figures --reference-series`.
- **2HG basis:** `slaser_30ms_37c_2HG.basis` (simulated sLASER 2HG matched to the measured
  basis) is offered in the basis picker; the default stays `_std`.
- **Basis names:** the standard sets are `slaser_30ms_37c_std` and `slaser_30ms_37c_GSSG`.
- **Fixes:** web single-voxel and prescription links keep the workspace prefix; the GUI no
  longer sets an override cursor (it crashed Qt on macOS).

## 0.12.0 — 2026-12-12

**No change to default results; changes which basis is the default.** The basis now decides
which metabolites are fitted (RH 2026-12-12). Before, `basis_omits()` silently wrote
`CHOMIT='GSSG'` for any basis that held GSH as well (0.11.4–0.11.7); that rule is gone.

- **Standard basis:** `slaser_30ms_37c_std.basis`, the stock set without GSSG,
  is the new default (`recon/cli.py:DEFAULT_BASIS`; set `$MRSI_BASIS` to it on servers). It
  was written with `scripts/basis_sim/strip_basis_metabolite.py --drop GSSG`, which removes
  exactly that block, so every other line is unchanged.
- **Alternate basis:** `slaser_30ms_37c_GSSG.basis`, a byte copy of the old
  default, sits beside it and is offered in the GUI basis picker.
- **Glutathione sum:** any basis with both glutathione forms (ours or foreign) adds the
  reported sum `GSH+GSSG` beside GSH and GSSG (`basis_names.extra_combinations`). A caller's
  own `combinations` are left alone.
- **Equivalence:** the old basis with `CHOMIT='GSSG'` and the `_std` basis give identical
  concentrations and %SD in every row (testcsi35_8 acc, wm75 and pcc; sim_cortical_9 acc and
  wm75). Existing fits stay valid, and only FILBAS differs.
- **Using the `_GSSG` basis:** GSH+GSSG reads close to `_std` GSH, with a larger SD where GSSG
  takes signal (sim acc: `_std` GSH 0.116 ± 0.019; `_GSSG` GSH+GSSG 0.126 ± 0.023 per tCr).
- **Stopband simulator:** not extended. FID-A has no GSSG spin system, and the simulated PRESS
  stopband basis never had GSSG.

## 0.11.7 — 2026-12-11

**CHANGES DEFAULT RESULTS.** LCModel's metabolite ratio priors (Asp, GABA, Glc, Scyllo, Tau
over Big3; GSH/(Gln+GSH) = 0.286 ± 0.126; NAAG/NAA) are now **off by default**
(`LCModelControl.ratio_priors=False`; `mrsi-recon`/`mrsi-svs` default `--no-ratio-priors`;
GUI box unticked). The Lip/MM and -CrCH2/totCr priors stay on. Reason (RH 2026-12-11): with
them on, GSH partly follows Gln (+0.007–0.020 GSH/tCr for Gln ×0.5→×1.5 in noisy sims); off,
it does not. V3–V8 test-retest within-subject SD is unchanged (GSH 1.02×, GABA 1.02×, tNAA
1.00×, Glu 1.01×) except Gln 1.15× and Glx 1.08×; GSH reads 0.004–0.014 higher in vivo
(`scripts/benchmark/priors_metab_off.py`). `--ratio-priors` restores the old fit. Existing
fits are not poolable with new ones for GSH, GABA or Gln: refit without `--reuse`.
cpb-mrs builds its controls with this class and inherits the default.

## 0.11.6 — 2026-12-10

**No change to default results.** `--no-ratio-priors` (and the Recon & fit page box, now
"LCModel metabolite soft constraints") drops only LCModel's *metabolite* ratio priors —
Asp, GABA, Glc, Scyllo, Tau (each /Big3), GSH/(Gln+GSH), NAAG/NAA — via
`NNORAT`/`NORATO` (`lcmodel/control.py:METABOLITE_PRIORS`). The six Lip/MM priors and
-CrCH2/totCr always stay on (a CH2 lost to the water stopband is the stopband basis's
job, not a freed prior). In 0.11.5 it wrote `NRATIO=0`, which also freed the Lip/MM terms.
LCModel's manual lists older defaults (12 priors, no GSH); the 6.3-1N/1R code has 13,
the last GSH/(Gln+GSH) = 0.286 ± 0.126. Checked in LCModel's printout: switched off,
only the six Lip/MM priors (and -CrCH2/totCr) are used. Fits made with 0.11.5's `--no-ratio-priors` are
all-priors-off; refit them without `--reuse`.

## 0.11.5 — 2026-12-10

**No change to default results.** LCModel's built-in ratio priors (soft constraints)
can now be switched off.

- `mrsi-recon` and `mrsi-svs` take `--ratio-priors` / `--no-ratio-priors` (default on).
  Off writes `NRATIO=0` into every sub-voxel, regional and single-voxel control
  (`LCModelControl.ratio_priors`).
- Recon & fit page: an "LCModel soft constraints (ratio priors)" box, ticked by default,
  passing the flag explicitly either way to the grid and single-voxel runs. Untick Reuse
  when changing it.
- Recorded in the recon manifest (`lcmodel.ratio_priors`) and the MRSinMRS fitting-model
  text ("LCModel ratio priors off (NRATIO=0)").
- Benchmark: `recon_benchmark_draws.py --skip-arms`; Figures 2-3 draw-aligned scoring
  (`fit_decomposition_noisy.py --align draws`, `paper_tables.py`).

## 0.11.4 — 2026-12-09

**Changes fit results: GSSG is omitted from the LCModel basis by default** (RH,
2026-12-09). Outputs fitted before and after should not be pooled for GSH; other
metabolites move little (in vivo, within ~0.01 / tCr).

- Every control now carries `NOMIT`/`CHOMIT 'GSSG'` when the basis has both GSH and
  GSSG (`lcmodel/basis_names.basis_omits`); `omit=()` restores the old behaviour.
  GSSG can't be told apart from GSH at 3 T and has no prior, while LCModel's built-in
  `GSH/Gln+GSH = .286 +- .126` prior pulls GSH down, so it collected that glutathione:
  0.007–0.012 / tCr in the simulations (truth 0), 0.012–0.024 in vivo with a
  test-retest CV of 130–180 %. GSH now reads about that much higher.
- Evidence (V3–V8 test-retest, ACC/WM/frontal MRSI regions and the ACC SVS voxel,
  `scripts/benchmark/priors_invivo_testretest.py`): within-subject SD of GSH 15 % lower,
  Glx 8 % lower, the rest unchanged.
- LCModel's built-in ratio priors stay on. Turning them all off (`NRATIO=0`) made the
  same test-retest about 10 % worse for most metabolites, although in the simulations it
  cost little; an explicit `CHRATO` list does not reproduce the built-in priors, so
  "drop only the GSH prior" is not offered.
- GABA no-MM refit (`lcmodel/gaba_nomm`) now keeps the control's own omissions (GSSG,
  and `-CrCH2` for a stopband basis) instead of replacing them.
- Benchmark scripts: noise-free GSH truth sweep, priors on/off and prior/basis-variant
  refits of the 50 noise draws, and the in vivo check above.

## 0.11.3 — 2026-12-08

**No change to any pipeline result:** outputs from 0.11.2 and 0.11.3 can be pooled.

- Synthetic P-files: the de-identified header keeps the layout fields other GE readers
  need (`csi_dims`, `nechoes`, `zcsi`, `rh_user19`, receiver ranges 1–3), so spant reads
  the sims; `scripts/synthetic/refresh_sim_headers.py` patches sims built before this
  (header bytes only, data checked by sha256). Our own reader never used these fields.
- Benchmark scripts: the recon benchmark against spant (recon only, and spant's full
  pipeline with ABfit; Table 1, calibration and example-fit figures), the ACC MRSI vs SVS
  test-retest repeatability, and Gly+MYO labelling in the fitter figures.

## 0.11.2 — 2026-12-04

**Fix: a multi-echo QSM series was taken as the T1.** 0.11.0 added BRAVO/SPGR names to
T1 detection (`imaging/discover.py`), and "FSPGR ME QSM 1x1x1.6" matched. For the 12
sessions with one (testcsi25–40), Figure 2 (desktop Figures tab, `mrsi-figures`, the
browser) failed with "multiple components per slice position", and a new segmentation
would have started from the QSM series. QSM/SWI/multi-echo series are now excluded and
those sessions get the T1 they had before 0.11.0. No existing segmentation was
affected (all were made before the change). Among real T1s the order is unchanged, so
testcsi28/32/46 keep the series their 2026-09 segmentations were made from.

- Study page: the Reference selector opens on the reference in use, not "ideal sim truth".
- `scripts/manual/`: the 2026-12-04 manual (0.11.1/0.11.2: workspaces and promotion,
  cnivoxel, every testcsi study as an example) and its build fixes.

## 0.11.1 — 2026-12-04

The first release deployed with the new `sudo /opt/spectrosurfer/bin/deploy` on
cnivoxel. **No change to any pipeline result:** outputs from 0.11.0 and 0.11.1 can be
pooled. What it adds:

- `deploy/{build.sh,test.sh,known-failures.txt}`: the cnivoxel build and test recipe,
  kept in the repo so it can change without an admin.
- `scripts/benchmark/`: the in vivo test-retest benchmark of the four fitters
  (`invivo_testretest_set.py`, `testretest_decomposition_figure.py`,
  `background_between_subjects_figure.py`). Analysis scripts only.
- **cnivoxel cutover (2026-12-04, CNI admins):** SpectroSurfer runs from the root-owned
  `/opt/spectrosurfer` as system services `mrsi-web@<login>`, with the common trees in
  `/home/spectrosurfer` (group `mrs`). Docs follow: `deploy_web_server.md` §9 (layout,
  the system unit, deploying with `sudo /opt/spectrosurfer/bin/deploy <v>`, backup) and
  `cnivoxel_web.md` (access comes from an admin; no user unit to install).

## 0.11.0 — 2026-12-04

Cut for the root-owned cnivoxel install (CNI admins, 2026-12-04). It collects **every
"Unreleased" entry below, back to 0.10.0** (2026-09-28). Outputs made before this
still record `pipeline_version` 0.10.0 even when the code had moved on: check their
dates against those entries before pooling them with 0.11.0 fits. Recon defaults
changed twice in that span: joint HSVD has been off by default since 2026-10-13 and
per-coil ECC since 2026-10-18.

Also: the test suite runs on a server install without Qt (no `gui` extra):
`pytest -p no:pytest-qt` skips the desktop-GUI tests instead of erroring.

## 2026-12-03

From the CNI admins' multi-user review of cnivoxel (2026-12-03) and testcsi57.

**Fixed: a Flywheel session named `unknown` was not a study** (testcsi57). Flywheel
exports a session with no exam label as `<subject>/unknown/<acquisition>/`. Discovery only
took an all-digit exam folder, so testcsi57 was missing from the study list. An `unknown`
session is now that subject's study, with the exam (34812) read from the zip names.

**Fixed: promoting over a common file another user owns stopped half done.** The copy
wrote the contents, then failed setting the file times, which only the owner may do. The
remaining files weren't copied and the promotion wasn't logged. Promotion now writes a
temporary file beside each target and renames it into place, which needs only write
access to the folder.

**Changed: Scratch and Private have separate output folders,** `<private>/scratch/GUI_output`
and `<private>/private/GUI_output`. A study is keyed by its folder name, so a Private study
named like a Common one mixed its fits, segmentation and SVS anchor with the Scratch
experiments, and promotion could carry Private-data results into Common. An older shared
`<private>/GUI_output` moves to `scratch/` on the next start (an empty one is removed).

**New: one writer per common study.** A Common job, or a promotion, holds
`GUI_output/.locks/<study>.lock`. A second person's job on that study doesn't start, and its
log names who holds the lock and since when.

**New: one FastSurfer on the GPU at a time, across users.** A `cuda` segmentation waits on
`/run/lock/spectrosurfer-gpu.lock` (or `$SPECTROSURFER_GPU_LOCK`), and the job log says
"Waiting for the GPU". It only applies if an admin has created the file; without it nothing
waits.

**New: the study list warns when two raw folders share a study name.** Only the first is
used, and both would write the same outputs.

---

## Unreleased — 2026-12-02

**Fixed: the imaging tab exported one series' panels A/B/D/E under another series' name**
(RH: testcsi56_16).
- **The bug:** choosing another completed fit in the tab's picker swapped only panel C.
  Panels A (Rx), B (phase), D (grid) and E (segmentation) stayed drawn from the acquisition
  first discovered, and Export filed them under the newly selected scan id. testcsi56_16, a
  bilateral 90 × 50 mm box, was exported with series 10's single 45 × 50 mm box.
- **The fix:** picking a fit of another acquisition (or grid) now redraws from that fit's own
  P-file. Export checks again and redraws first if the selection has moved.
- testcsi56_16's panels were redrawn; the wrong ones are kept in
  `_backup_2026-12-02_testcsi56_16_panels/`.

**Changed: panel D's 3 × 3 macro boxes are off by default everywhere.** This already applied
to the imaging tab (2026-10-05); it now also covers the recon's own A/B/D/E and
`mrsi-figures`. `mrsi-figures --macro` draws them.

**New: workspaces — Common, Scratch and Private** (RH: everyone needs to switch between a
login-specific area and the common input/output; experiments shouldn't be synced).
- **Common:** the shared raw data and the agreed outputs, as before.
- **Scratch:** the shared raw data, written to your private outputs.
- **Private:** your own raw data and outputs.
- **Web:** `mrsi-web --private-root DIR` serves them at `/w/common/`, `/w/scratch/` and
  `/w/private/`, with header buttons and one job queue. Without the flag the app is unchanged
  (svid3).
  - A scratch study page shows the common fits read-only.
  - "the common (agreed) fit" can be the reference, giving a delta in mM.
  - Scratch fits reuse the common segmentation and seed the SVS tCr anchor from the common
    tables.
  - **Promote to common** copies a scratch study into the common tree: it backs up what it
    replaces (`_backup_<date>_promote_<study>/`), logs `<study>_promotions.json`, and never
    deletes.
- **Desktop:** a Workspace selector beside the version. Scratch and Private write to
  `~/Desktop/MRS_scratch/GUI_output`, which is outside every sync. Browse results opens the
  same workspaces.
- **Docs:** user guide `docs/cnivoxel_web.md`. Code: `workspaces.py`, `web/app.create_root_app`.

**Fixed: panel edge labels missed moderate AC-PC tilts** (RH: testcsi56 read "A" at the top
where testcsi53 reads "A/S"). The images were already resliced along the true plane; only the
label was wrong. A secondary direction is now named once its component reaches 0.1 (about
5.7 degrees of tilt); the cutoff was 0.2 (11.5 degrees). testcsi56 is tilted 9.8 degrees,
testcsi53 13.5. Of 89 fits checked, only testcsi54_5/7/9 and testcsi56_10/12/16 change (top
A -> A/S).

**Docs: `deploy_web_server.md` §9 now describes cnivoxel as it was installed.** The install is
shared under `/home/ralphh/spectrosurfer`, made without sudo. Access goes to named users
through ACLs (`grant_access.sh`), `GUI_output` is common to everyone, and each person runs
their own web app on a socket. The section also covers the system-Python venvs and the
rsync/ACL-mask gotcha.

## Unreleased — 2026-11-30

**Benchmark: ABfit (spant 4.5.0, R) added to the six-ways comparison** (RH; scripts only,
outputs in `<set>/abfit/`).
- `scripts/benchmark/abfit_six_ways.R` fits the six-ways NIfTI-MRS draws with ABfit in two arms:
  - our LCModel basis plus spant's simulated MM/lipid set;
  - spant's default (a simulated PRESS basis).

  spant's `read_basis` takes names from the blank `ID` fields, so the names are taken from
  `METABO`, and the 10 kHz basis is resampled to the data.
- `abfit_curves.R` exports each fit's baseline, MM/lipid and metabolite curves.
- `background_residual_figure.py` gains `abf_*` arms.
- `score_six_ways.py`'s palette now covers 8 fitters (it raised IndexError beyond 4).

Results (FWHM 0.045, ratio to tCr):
- **Measured backgrounds:** ABfit with our basis comes nearest SpectroSurfer.
  - Background error 0.018–0.029, against 0.014–0.025.
  - Glx −0.15 to +0.10, against −0.10 to +0.09.
- **Two-Gaussian background:** it misses the 3.85 ppm Gaussian (Glx −0.50, mI −0.34).
- **ABfit's default basis:** GABA +0.5, mI +0.3 on every background.

**Benchmark: MRSpecLAB with our basis and control, from per-coil data** (RH; scripts only,
outputs in `~/Desktop/ideal_ref/sim_cortical_nifti/mrspeclab_coils/`).
- `scripts/benchmark/mrspeclab_grid_from_coils.py` writes the centre 5 × 5 acquired voxels of the
  sim_cortical P-files per coil (our spatial FT only) as single-voxel NIfTI-MRS, with each voxel's
  footprint and tissue fractions. Acquired voxel a is zero-filled sub-voxel 2a exactly.
- `mrspeclab_run.py coils` runs MRSpecLAB's default 1H chain headless (adaptive coil combination,
  alignment, ECC, bad-average removal, averaging), then LCModel. `--zero-pad` appends its
  ZeroPadding node. `--self-wref` gives the voxel's own suppressed signal as the water reference
  (off label: its ECC then removes metabolite phase too, tNAA/tCr +0.32 on sim_cortical_8).
- `spectrosurfer_box5.sh` runs SpectroSurfer (default and `--prewhiten`) on the same P-files, with
  a `box5` region over the 5 × 5 footprint. Outputs stay out of GUI_output.
- `score_mrspeclab_grid.py` and `mrspeclab_grid_figure.py` score per-voxel bias, scatter and CRLB
  honesty against truth, and the region.
- `mrsinmrs_compare.py` compares MRSpecLAB's GE MRSinMRS table with our checklist, item by item.

Results (ratio to tCr):
- **Per voxel, our basis and control:** MRSpecLAB's bias matches SpectroSurfer's (tNAA −0.08 vs −0.07,
  Glx +0.08 vs +0.04, mI −0.19 vs −0.17), with larger scatter. Its default arm reaches Glx +0.75.
- **ZeroPadding:** reported %SD is 0.4–0.6 of the true scatter.
- **Region:** the mean of its 25 fits reaches a Glx error of 0.25, against 0.07 for our single fit
  of the summed footprint.
- **MRSinMRS:** its GE reader fills 8 of 22 items for testcsi35_8, several wrong (the field
  strength is the frequency in 0.1 Hz), and none for slaser_cni.
- **Six-ways set:** the matched arm agrees with SpectroSurfer to within 0.005. Its `.RAW` keeps
  7 significant digits.

## 2026-11-29

**Added: a warning for subcortical MRSI acquired with the phase/frequency swap**
(`rhi_freq_dir` 1; RH). `analysis/gates.freq_dir_warning`. It appears in three places:
- printed by `mrsi-recon` as `# acquisition WARNING: ...`;
- recorded in the manifest (`acquisition_warnings`, and `acquisition.freq_dir`);
- shown beside the scan on the web study page (`web/discovery.scan_warnings`). For outputs made
  before this release it is rechecked from the P-file header when that file is reachable.

Swapping the axes changes which axis each refocusing pulse and its crushers act on, and so how
well out-of-band water from transition-band intersections is spoiled. The swapped subcortical
scans carry a long-lived, noise-like 3–4 ppm artifact. On the final sub-voxels, late (200–700 ms)
high-passed 3–4 ppm power over noise (worst quarter):
- testcsi46_4/5/6 score 9–11, against 2 for the same session's unswapped 46_12–14;
- testcsi48_4 scores 6.6, against 2.0 for 48_6;
- unswapped subcortical scans have a median of 2.0.

ACDC-shimmed scans (much of testcsi56) push less water out of band and score low regardless.

The subcortical protocol should use freq_dir 2. The recon is orientation-correct either way;
this is about the acquisition, and it is never fatal.

## 2026-11-28

**Added: water-centred ECC (`--ecc-water-centred`, off by default)** (RH; `recon/ecc.py`
`ECCSettings.water_centred`, `water_frequency`). Centres every ECC stage's water low-pass on
each voxel's own water frequency (peak within ±80 Hz) instead of the carrier, as SAGE does.
Measured on testcsi56 s16 against SAGE's exports:
- coil 14, no ZF/Fermi, ECC off ≡ our channel-14 image exactly (ky rolled +1, freq_dir
  reorientation). SAGE's ECC phase follows a −48 Hz off-resonance water (+48 Hz slope); the
  carrier-centred ±40 Hz filter gets +32 Hz. Water-centred, first 10 ms (water-weighted wrapped
  rms vs SAGE): box 0.66 → 0.14 rad, top-centre 1.18 → 0.02–0.07 rad.
- against SAGE's combined export (Fermi 75/40, ZF 32, ECC; residual |SAGE − s·ours|/|SAGE|,
  s fitted over 0.2–4.2 ppm), per-coil brick + water-centred, no post-ZF, is the closest:
  metabolites 0.087 (default 0.108); top-centre out-of-band 0.091 (default 0.183). On the
  post-ZF smooth stage water-centring rings — not recommended there.
- The bottom-left 4.3–4.0 ppm oscillation differs from SAGE (0.29–0.40) in every ECC arm: not ECC.
Panel C captions now name the per-coil ECC stage (they read "ECC OFF" when only it ran).

**Fix: MRSI acquired with the phase/frequency swap was reconstructed rotated 90°** (RH;
`recon/spatial.py::reorient_freq_dir`). GE's `rhi_freq_dir` is 2 on every study validated
against SAGE; with 1 the image lands on the grid rotated by 90° while the header corners,
and so the geometry and segmentation, do not change. Found on testcsi56 s16 (90 × 50 mm
bilateral box: signal 18 cells down the rows, 10 across, against SAGE's 17-column grid).
Near-square 45 × 50 boxes hid it, but their spectra were paired with rotated anatomy.
- Mapping `out[r, c] = image[(-c) mod n, r]`, measured from per-coil sensitivity centroids
  against freq_dir 2 scans with the same coil and box (AP = +axis 1, r 0.93–0.97; RL =
  −axis 0, r −0.84 to −0.96) and matching SAGE's grid. Applied per coil right after the
  spatial FFT, before the PRESS mask, nulling and QC. `PfileLayout.freq_dir` (0/absent → 2).
- `sim.pfile_writer.write_pfile` refuses a freq_dir 1 template.
- Affected: testcsi54_5, 54_7, 54_9, 56_10, 56_12, 56_16 (re-run 2026-11-28; old outputs in
  `GUI_output/_backup_2026-11-28_freqdir_rotation`). testcsi53, 55 and slaser_cni unaffected.

## Unreleased — 2026-11-27

**Fit decomposition vs truth: complete fit, background alone, metabolites alone** (RH;
`scripts/benchmark/fit_decomposition_figure.py`). One row per fitter, all with our basis:
SpectroSurfer, MRSpecLAB (its control), Osprey forced to 0.2–4.3 ppm, Osprey in its own
1.8–4.0 ppm window. Each part is drawn over the truth, with fitted − true below. Drawn for a
two-Gaussian background and for the three measured backgrounds (one figure each).
- New neutral background: `background_six_ways.py --gauss 3.85:25,2.10:50` (25 Hz at 3.85 +
  50 Hz at 2.10 ppm, each peak-matched; `--gauss` now takes `C:W` terms). This removes the
  measured backgrounds' LCModel home advantage.
- rms of fitted − true, 1.8–4.0 ppm, tCr heights (complete / background / metabolites):

  | Fitter | Two Gaussians | Measured backgrounds |
  |---|---|---|
  | SpectroSurfer | 0.023 / 0.041 / 0.036 (Glx −0.03) | 0.010–0.020 / 0.014–0.025 / 0.015–0.023 |
  | MRSpecLAB | 0.064 / 0.149 / 0.138 (Glx +0.48) | 0.008–0.011 / 0.034–0.039 / 0.032–0.037 |
  | Osprey, 1.8–4.0 ppm | 0.015 / 0.095 / 0.095 (Glx +1.02) | 0.014–0.019 / 0.10–0.15 / 0.10–0.15 |

- Every fitter fits the data; they differ in how they split it. Osprey hands broad background to
  the metabolites in its own window too, so its fit window is not the cause. MRSpecLAB does
  this only when the background is not LCModel-shaped.

**Fixes and checks in `background_residual_figure.py`:**
- The truth is now mapped into each fitter's frame by scale, ppm shift AND phase. LCModel writes
  `.COORD` after its own fitted phase (MRSpecLAB −24°, −7.8°/ppm on the 3.85 ppm set). The
  unphased truth had shown dispersion tails as background error; the match misfit fell from 2 %
  to 0.01 %. Measured-set numbers barely change.
- A closure check that fit = metabolites + background per fitter. It holds: Osprey 0.0000,
  LCModel ≤ 0.0006 tCr height.
- A companion `metabolite_fit_fitters*.png` (fitted vs true metabolites, error, residual). Rows
  keep a fixed order, and single-background sets are labelled by linewidth.

**Osprey export** (`osprey_six_ways_components.m`): the metabolite sum, the included basis names,
the fitted line broadening (lorentzLB, gaussLB) and the phases (ph0, ph1).
- Osprey's metabolite Lorentzians are ordinary (NAA and Glu about 2.5 Hz); only MM/lipid sit at
  their 50 Hz bound.
- Its default MRSI procedure has no MM or lipid between 0.9 and 1.7 ppm. It ties MM20/MM37/MM40
  to the metabolites and holds the Gaussian broadening near 5.11 Hz.

## Unreleased — 2026-11-18

**Basis picker in the GUI** (RH). The Recon tab's Basis field is now a list of the `.basis`
files in the standard folder plus a Browse… button. The folder is `$MRSI_BASIS_DIR`, else the
default basis's own folder (`~/Desktop/local_lcmodel/basis-sets` here; `~/basis-sets` on svid3).
Editor and backup files are hidden. It always starts on the default basis, which passes no
`--basis` (RH: a PRESS basis must not carry over to the next study). The choice goes to both the
grid and the single-voxel runs. Helpers: `recon.cli.basis_dir()`, `list_basis_sets()`.

**Spline-only test: one 25 Hz Gaussian at 3.85 ppm as the whole background** (RH; Hurd et al.
MRM 2026;95:1896). `background_six_ways.py --gauss 3.85` builds the set (ACC metabolites, two
linewidths, S/N 35, 100 draws) in `background_six_ways_G3.85/`. `SIX_WAYS_SET` points
`export_six_ways`, `mrspeclab_run`, `score_six_ways`, `crlb_honesty` and the background figure
at it. The figure gains `--metric mI` and a single-background layout (rows = linewidths).
- With our basis in every fitter, SpectroSurfer and Osprey (0.2–4.3 ppm) both follow the
  Gaussian: mI −0.11 and −0.06. MRSpecLAB's spline swings negative: mI −0.41 to −0.46.
- Osprey default invents about 0.2 × tCr of background at 2.0–2.6 ppm even here (mI +1.0,
  GABA +0.2). MRSpecLAB default runs negative everywhere (mI −0.44).
- So Osprey's misses on the measured backgrounds come from its MM/lipid modelling, not its
  spline. MRSpecLAB's come from its control (DKNTMN 0.25, no simulated MM/lipid).

Known failure, pre-existing (fails on c749418 too): `test_water_removal.py::
test_grid_shape_is_preserved_and_rows_are_independent` (linearity of the HSVD fit, rtol 1e-6).

## Unreleased — 2026-11-17

**Where the fitters' Glx bias comes from: the non-metabolite background** (RH;
`scripts/benchmark/background_residual_figure.py`). The six-ways background is known exactly,
so each fitter's fitted non-metabolite signal (spline + its own MM/lipid components) is drawn
against the truth, with the background error and the mean residual (30 draws, FWHM 0.045),
and Glx bias plotted against the mean background error in the Glu/Gln bands. The truth is
mapped into each fitter's frame by a scale + ppm-shift match of its noiseless data.
- The sign and size of the Glu/Gln background error predict the Glx bias across every arm:
  SpectroSurfer within ±0.01 tCr height (Glx −0.10 to +0.09); MRSpecLAB default (no MM/lipid
  model) −0.17 (Glx +0.4 to +0.6); Osprey default +0.12 (Glx −0.34 to −0.56); Osprey with our
  basis −0.16 to −0.21 (Glx +1.0 to +1.4).
- Osprey's default MRSI procedure fits only 1.8–4.0 ppm (spline knots 0.067 ppm). Forcing
  0.2–4.3 ppm (`osprey_procedures/3Step_Spline_invivo_Reg_Optim_MRSI_0p2-4p3.json`) does not
  fix it: default Glx −0.50 to −0.55 (wm75 −0.14); our basis +0.6 to +1.7, with the ACC
  background collapsing below 2 ppm. With basis and window matched to LCModel, the remaining
  difference is Osprey's background model.
- `osprey_six_ways_components.m` keeps Osprey's fitted spectra (data, fit, baseline, MM +
  lipid). Run one call per MATLAB session: a second call in the same session crashes
  (`std::exception`) after the first saves.
- `--fitters`/`--suffix` give the four-fitter version (SpectroSurfer, Osprey default, Osprey
  our basis 0.2–4.3 ppm, MRSpecLAB default).

## Unreleased — 2026-11-16

**MRSpecLAB benchmark on our sims** (RH; Xiao et al., Front. Neuroimaging 2025; an EPFL
wxPython GUI around LCModel 6.3). `scripts/benchmark/mrspeclab_run.py` drives its fitting
stage headless (its NIfTI loader, its default-control merge, its `save_raw`/`save_control`,
our LCModel); `crlb_honesty.py` scores reported absolute SD against the SD over the 100
draws; `fitters_bias_crlb_figure.py` draws bias and honesty for all fitters.
- Harness check: MRSpecLAB with our basis and our control reproduces SpectroSurfer exactly.
- Six-ways bias (ratio to tCr): MRSpecLAB default (its only 3 T basis, PRESS TE 35 by its
  own header, plus `DKNTMN 0.25`, `NSIMUL 0`) Glx +0.48, Glu +0.33, PE +0.29, tNAA +0.15;
  with our basis Glx +0.15. Grids (per-voxel, tissue-weighted): Glx +0.64 / +0.39.
- CRLB honesty: LCModel 1.1–1.8 (conservative), MRSpecLAB default 1.6–2.9, Osprey default
  0.45–1.0, Osprey matched 0.24–1.4 (overconfident). Osprey's `Model.CRLB` is in percent.
- Gaps: no GE P-files, no ¹H MRSI from NIfTI (multi-voxel refused), no sLASER sequence,
  7 T-only basis library, axis-aligned tissue box and one water concentration for MRSI.

**Regional sums: binary mask vs fraction weighting** (`scripts/benchmark/binary_vs_weighted_regions.py`,
`binary_vs_weighted_figure.py`). Prior art for pre-fit regional summing is MIDAS (Goryawala et
al. 2016, 2018). On the six sim grids, with the same sub-voxel spectra, phase alignment,
Cre+PCr gate and CONTROL (our rule reproduces the pipeline's regional FIDs to 1e-14):
- binary (region ≥ 50 %, CSF ≤ 20 %, equal weights): 8 voxels, purity 0.78, S/N 26.5;
- the same voxels fraction-weighted: purity 0.79, S/N 26.5, errors marginally smallest;
- ours (every sub-voxel > 0.1, fraction-weighted): 36.5 voxels, purity 0.75, S/N 34
  (+30–45 % cortical), and the only rule that fits pcc; tNAA error +0.10 vs +0.09.
So fraction weighting over all voxels buys S/N and coverage, not purity.

---

## Unreleased — 2026-11-14

- **`mrsi-svs` skips a P-file whose layout it cannot read** instead of stopping the study
  (`svs/cli.discover_svs`): the voxel is named in the log (`# skipped …`) and the others are
  fitted. Found on an outside study's SVS sessions, where `nfl_press_v1` PRESS files store 73 frames
  against 128 suppressed averages in the header, a split the reader does not know yet.

---

## Unreleased — 2026-11-11

**Foreign LCModel bases and older GE P-files** (RH: an outside PRESSCSI study, PRESSCSI 16x16 TE 35,
2010–2015, fitted with that lab's `press_te35_3t_01a.basis`).
- **Basis names mapped to ours** (`lcmodel/basis_names.py`, RH's choice). The basis has one
  total creatine `Cre` (no PCr), `PCh`, `mI` and no glycine, so LCModel silently dropped
  `Cre+PCr`, `GPC+Pch` and `Gly+MYO` and labelled its ratios `/Cre`; the regional tables
  then failed. Now the CONTROL builds the sums the basis can form (`GPC+PCh`; `Gly+<myo>`
  only with glycine; shift priors only for names it has), and every reader (`read_tab`,
  the per-voxel CSV) reports `Cre`→`Cre+PCr` (only without PCr), `PCh`→`Pch`,
  `GPC+PCh`→`GPC+Pch`, `mI`→`MYO`, ratio denominators alike. LCModel's files are left as
  written; our own basis maps to itself. Without glycine there is no Gly+MYO (MYO stays).
- **rdbm rev 20 headers** (software release 21): spec2nii's map has no `da_yres`, so frames
  per coil come from `raw_pass_size` (`recon/pfile_data.frames_per_coil`, also the SVS
  reader); the matrix and file-size checks still apply.
- **T1 series names** without "T1" (`COR FSPGR 3D BRAVO`, MPRAGE, MP2RAGE, SPGR) are found
  as the T1 (`imaging/discover._is_t1`).
- the outside study's one session with a T1 (copied to MRS_data with its P-file and BRAVO only): segmented and
  fitted end to end; 187 sub-voxels, FWHM 0.048 ppm, S/N 23; 11 regions.
- **A simulated GE PRESS TE 35 basis with the water-suppression stopband**
  (`scripts/basis_sim/press_stopband_basis.py`; RH: the large -CrCH2, 0.25–0.45 of tCr with
  the stock basis and ~0 in our sLASER studies, is a too-broad CHESS band, not J evolution).
  FID-A spin systems, ideal-pulse PRESS density matrix per spin (³¹P passive), the stopband
  as a per-spin saturation before excitation (50 % at |Δ| = W/2), our metabolite names.
  A TE1 × W grid on that session's regions picks **TE1 17.5 ms, W 185 Hz**: the 3.6–4.2 ppm residual
  falls to the clean-band level (0.011/0.014 vs 0.020/0.018), S/N 37.5 → 46, tNAA and Glu
  stable to cutting the fit at 3.85 ppm. TE1 is fitted, not known: Glu/tCr moves 1.24–1.75
  over TE1 11–17.5 and Gln trades with it, so report Glx until the PRESSCSI timing is known.
  Saved as `local_lcmodel/basis-sets/ge_press_te35_sim_te1_17.5_stop185.basis`.
- **`LCModelControl.omit`** (`NOMIT`/`CHOMIT`): by default from the basis, `-CrCH2` for a
  basis whose IDBASI says it models the stopband, nothing otherwise (our CONTROL unchanged).
  that session is refit with the simulated basis (stock-basis fit kept as a backup).

---

## Unreleased — 2026-11-10

**Single-voxel manifest** (`<study>_svs_manifest.json`, written by `mrsi-svs`): the source
folder as given (not the staging copy), the exam whose `<exam>_figures` holds the box and
segmentation views, and per voxel the receive channels excluded (merged per voxel, so a
`--series` rerun keeps the others' record). A study run from outside the data root (RH: a
downloaded outside study on the desktop) was listed output-only with no exam, so its box /
seg views were not found and the MRSinMRS checklist read no header or DICOM. The web app
and the checklist now fall back to the manifest.

**Prescription screenshots on the study page:** images left directly in a study's source
folder (`.jpg` / `.png` / `.tif[f]`, e.g. the scanner screenshots `<study>_Bilat_ACC.jpg`,
troy's `csi_prescription.jpg`) form a "Prescription" row above the figure gallery. They are
served by `/study/<study>/source-image?name=` (only listed files; a TIFF is sent as PNG; a
TIFF with a same-name JPEG/PNG is listed once).

---

## Unreleased — 2026-11-02

**MRSinMRS builder in the browser** (`/study/<study>/mrsinmrs`, [docs/mrsinmrs.md](mrsinmrs.md)).
The page has the shape of the document:
- choose the columns;
- edit cells in place, with edits saved to the study profile and tagged E, and an
  optional "site" box that writes the value to the site profile;
- tick figures under 2b / 4a / 4d (the cell cites "Fig. n");
- add a methods paragraph and the single-voxel composition table (Table 2).

"Generate .docx" downloads the document and writes a new file to the output root.
`mrsi-mrsinmrs --use-selection` does the same from the CLI.

Other changes:
- **MRSinMRS 1c (model):** the scanner model and full software release now come from the
  exam's DICOM series (e.g. "SIGNA Premier, software MR30.1_R01B_2430.c"), not the
  P-file's system ID (a site name such as "No2"); the site profile's model is the fallback.
  A manifest whose staged P-file has gone is matched by file name in the study, so every
  MRSI column gets its header facts (troy's `_4_1` lost them and split into its own column).
  Single-voxel columns fall back to the header coil name (1d) and psd (2a) like MRSI.
- **GUI "Browse results":** on macOS the browser is opened with `open`, so it comes to
  the front instead of a background tab; the address stays in the header as a link; a web
  server that fails to start now says why (its log tail) instead of opening a dead tab.
- **Layered profile:** the study profile now lays over the site profile instead of
  replacing it.
- **From RH's comments on the first output:**
  - American spelling (localized, analyzed, center);
  - single-voxel 2e reports "1 average per frame";
  - CNI template defaults: GE UHP, CHESS (3 pulses, 75 Hz bandwidth),
    "GE research psd slaser_cni".

**Osprey-MRSI without its water/lipid removal vs SpectroSurfer**
(`run_osprey_no_removal.sh`, `osprey_no_removal_figure.py` →
`ideal_ref/sim_cortical_nifti/nonuis_figure/osprey_no_removal_vs_spectrosurfer.{png,pdf}`).
All three Osprey arms ran on the six sim grids (34 region estimates each); error is the
ratio to tCr.

- **SpectroSurfer:** within ±0.12 everywhere.
- **Osprey, matched, no removal:** its best case. tNAA −0.18, Glu −0.14, Glx −0.07
  (+2.14 as shipped), Gly+mI +0.14.
- **Osprey, our basis, no removal:** Gln +1.17, GABA +0.61, GSH +0.38. With removal
  off, these point to the default fit range and spline.
- **Osprey default, no removal:** mI +0.95, PE +1.82, its GE basis.

The figure states the LCModel home advantage (the truth is LCModel's decomposition of
measured spectra).

**Short FIDs: the N_independent noise window adapts** (`recon/cli.py`). The noise
covariance is measured from 500 ms. When a FID is shorter, it is now measured from the
last quarter of the FID instead (Philips TE 15 example: 512 points at 2 kHz = 256 ms,
which used to crash the recon). A warning is printed and the manifest records
`n_independent.tail_start_ms`. Any signal left that late is spatially smooth and can only
lower N_independent, i.e. errs conservative.

**Osprey's Philips TE 15 example through the comparison** (`osprey_example_run.m` can now
fit one slice, `zSlice`; `siemens_example_compare.py` is generalised with `--name`,
`--acquired-matrix` and slice extraction):
- Osprey's own job was run unchanged; we fitted slice 4 of 5 (Osprey's z = 1) from its
  NIfTI-MRS export.
- 93 voxels inside the scalp-lipid ring (the data carry no PRESS box).
- The data are poor per voxel: phase-inverted console spectra, LCModel S/N 6–16,
  FWHM 0.08–0.14 ppm, NAA %SD 23.
- The fitters disagree even on the same processed spectra (Spearman r: Glu 0.12,
  mI 0.02, tNAA 0.44). Osprey gives GABA/tCr 0.96 and Gln 0; LCModel gives
  tNAA/tCr 1.9–2.7.
- So this example cannot rank the fitters; the ground-truth simulations remain the
  benchmark.
- Open question: LCModel warns `MYBASI 8` on every fit with a converted Osprey basis
  (Siemens too).
- Fixed: a loop variable in the generalised script overwrote the scan name.

**NIfTI-MRS studies in the web app; a per-file basis; two example studies**
([docs/nifti-mrs.md](nifti-mrs.md)).

- **Basis** (`io/nifti_mrs.resolve_basis`): `--basis`, else the sidecar's new `basis`
  key (`mrsi-nifti-geometry FILE --basis …`), else the default only when the header's
  sequence and TE fit it, else refused.
  - MRSI grids had **no** such check: a PRESS TE 35 grid was fitted with the sLASER
    TE 30 basis without a word. Grids now get the check that single voxels had.
  - The sLASER pattern now includes GE's `probe-sl` / `PROBE-sL3`, which it did not
    match before.
  - SpectroSurfer's own exports are trusted.
  - The manifest records `basis_source`.
  - `mrsi-svs` fits one basis per run and stops if voxels need different ones.
- **Discovery** (`io/sources.py`): a folder of NIfTI-MRS files is a `nifti_mrs` study.
  - Detection is non-recursive, so a folder of studies isn't taken for one.
  - An `<exam>_*.dicom` T1 beside the files keeps the exam.
  - Grids are listed as acquisitions with the file stem as ident (`nifti_mrsi_grids`).
  - `mrsi-segment` also finds a NIfTI T1 named `*t1*` (`nifti_t1`).
- **Web app:**
  - lists and fits NIfTI-MRS studies;
  - the study page shows each file's basis and whether there is a T1;
  - single-voxel results with `nii_<stem>` ids are listed.
- **Osprey basis converter** moved to `io/osprey_basis.py` (from the benchmark
  script); its output is byte-identical.
- **Examples** in MRS_data (`scripts/examples/make_nifti_examples.py`):
  - `nifti-mrs sim example` and `nifti-mrs Siemens Osprey example` (header fields
    stripped);
  - both run in the web app. The sim example's regions match its P-file study; the
    Siemens example gives median tNAA/tCr 1.48 over 49 voxels with its own basis.

**Osprey's matched-arm Glx +2.1 on the grids comes from its L2 water removal**
(sim_cortical_8 ablation; `osprey_mrsi_grids.m` takes a new `extraOpts` argument of
job lines).

| Matched-arm processing | Glx | tNAA | PE |
|---|---|---|---|
| As shipped (water + lipid removal) | +1.91 | +0.64 | −0.27 |
| Lipid removal off | +1.88 | +0.66 | −0.27 |
| Lipid and water removal off | −0.04 | −0.18 | +0.02 |

- Errors are ratios to tCr; LCModel's regional fit gives Glx −0.04.
- Mechanism: the subtraction over 4.2–5.1 ppm spills into the 3.6–4.3 ppm edge. Osprey's
  CrCH2 term (3.93 ppm) then runs away (median amplitude 58, against 0), tCr collapses
  and every ratio inflates.
- The matched fit range (to 4.33 ppm) takes in more of the damaged edge than the
  default 1.8–4.0 ppm.
- The six-ways single voxels ran without Osprey's processing, so they didn't show it.
- This water removal is the default in Osprey's GE MRSI example.

**Also added:**
- `philips_mm_vs_backgrounds.py`: Osprey's measured Philips MM (PRESS TE 20, PCC/CSO)
  against our ACC, wm75 and putamen non-metabolite backgrounds. The measured MM has
  broad 2.2–2.4, 3.0 and 3.9 ppm components that LCModel's simulated set lacks; our
  spline carries them.
- `osprey_fit_pdf.py`: representative Osprey fits beside LCModel refits of the same
  testcsi35 sub-voxels, as a PDF. Osprey's default model fits Gln as 0, Glu low (WM
  voxel 0.02 vs 0.72 per tCr) and mI at 1.2–1.8 vs 0.6.

**Osprey-MRSI benchmark, phase 2: speed, S/N/FWHM definitions, a foreign example**
(`scripts/benchmark/`; outputs in `~/Desktop/benchmark_speed/`, not in git).

- **Speed** (`speed_benchmark.py`, `osprey_speed.m`; 10 cores each, segmentation included):

  | Study | SpectroSurfer | Osprey-MRSI |
  |---|---|---|
  | testcsi53, 81 voxels | 207 s | 296 s |
  | testcsi35 cortical, 165 voxels | 252 s | 418 s |

  - Segmentation: FastSurfer 169–180 s vs SPM 52–53 s.
  - Fitting per voxel: LCModel 0.30–0.38 s vs Osprey 1.65–1.88 s.
  - Osprey runs in `OspreyMRSI.m`'s own stage order (`osprey_pipeline.m`). Its HTML
    report needs a Java runtime (not installed), so the report isn't timed.
- **The GE P-file route into Osprey is spec2nii's bare FFT:**
  - its psd whitelist rejects `PROBE-sL3` (testcsi53);
  - on testcsi35 the affine gives 180 mm voxels;
  - the grid is our grid flipped on both in-plane axes and shifted one voxel;
  - so Osprey's brain mask kept 4 voxels.
- **S/N and FWHM** (`osprey_qm.m`, `score_snr_fwhm.py`), on the same voxels:
  - Osprey's NAA S/N is 2–3× LCModel's;
  - its NAA FWHM is 1.7–2.1× LCModel's and grows with noise;
  - LCModel's FWHM matches the sims' set linewidth (3.7 / 6.1 Hz).
- **Sim grids, three Osprey arms** (`score_sim_grids.py`): matched settings make Glx
  worse on grids (+2.1 per tCr), the reverse of the six-ways result. Not yet explained.
- **Osprey's Siemens TE 35 example** (`osprey_example_run.m`, `siemens_example_compare.py`):
  - both fitters use Osprey's PRESS TE 35 basis, which FID-A's `io_writelcmBASIS`
    converts wrongly (it selects by position and drops PCr, PCh and mI), so it is
    converted here;
  - over the 49 voxels of the excited block, tNAA and Glu medians agree;
  - the r for Glu rises from 0.62 to 0.83 when LCModel fits Osprey's processed spectra;
  - Osprey fits Gln as 0 in most voxels; GABA and Gln don't agree.
- **Osprey patch 0003** (`osprey_patches/`): on R2026b, `nii_tool`'s Java ProcessBuilder
  call breaks the next `addpath`, so SPM crashes with C++ "std::exception vector". It
  now uses `system()`. Osprey also needs `GUI/SPMpath.mat` to run headless.
- **NIfTI-MRS export records `Manufacturer`** (`io/nifti_mrs.py`, the recon's
  `--nifti-mrs`). Osprey picks its coregistration route from it and refused our files
  without it.

**MRSinMRS checklist per study: `mrsi-mrsinmrs`** (`reporting/mrsinmrs.py`, `docs/mrsinmrs.md`).
- Writes a Word table of Lin 2021 Table 1, with one column per acquisition type and
  repeats merged as ranges.
- Each value is tagged with its source: header / SpectroSurfer / site profile / not recorded.
- Site-only items come from a YAML site profile (`docs/mrsinmrs/site_template.yaml`,
  CNI defaults marked CHECK).
- `imaging/pfile.read_acquisition_info`: field, frequency, system ID, software, coil
  name, NEX, flip angle and psd. It never reads the exam date, institution or serial.
- The recon manifest now records TR, FOV, slab, PRESS box and centre, the series
  description, that header info, and `lcmodel_control` (from the fit's `.CONTROL`).
- Older fits work through the P-file header and `.CONTROL` fallbacks.
- New optional extra `report` (python-docx, pyyaml).
- Checked on testcsi35 (cortical + two subcortical MRSI + 12 SVS) and testcsi53.

**⚠️ NIfTI-MRS convention corrected: our FIDs are stored unconjugated.** The 11-01
writer and readers conjugated, copying spec2nii's LCModel `raw` converter, so every file
was frequency-mirrored for other tools (Osprey read our NAA at 7.35 ppm).
- spec2nii's conversion of a real Siemens SVS DICOM stores exactly our Siemens reader's
  FID: correlation 1.0000 as stored, 0.35 conjugated, NAA at +328 Hz in both.
- In Osprey's shipped Siemens MRSI examples (spec2nii from RDA), NAA is on the same side.
- Fixed in `io/nifti_mrs.py` (writer, `read_svs`, `read_mrsi`, `NiftiMRS`). Osprey now
  reads NAA at 2.02 ppm.
- Tests:
  - the convention itself (+340 Hz stays +340 Hz);
  - spec2nii's `raw` converter recorded as the conjugate;
  - the real Siemens DICOM cross-check, which runs when the data are on the machine.
- Self-consistent results (round trips, sim_cortical_8 re-imports) are unaffected.
- The six-ways NIfTI set is re-exported; earlier NIfTI exports should be regenerated.

**Phase 1 result (six-ways, 600 draws):** `six_ways_lcmodel_vs_osprey.{png,csv}`, mean bias as ratio to tCr.
- LCModel is near truth everywhere; its largest error is mI −0.11.
- Osprey default (its GE basis): mI +1.1, PE +1.9, Asp/Asc +0.8, Glx −0.4.
- Osprey with our basis: mI, PE, Asc and tCho within ±0.1, but Glu +0.47, Gln +0.74,
  GABA/GSH +0.28, Asp +0.35. This is noise-dependent (much smaller noiseless): its
  regularised baseline under noise hands the ACC background to the metabolites.
- Osprey's SD is similar to LCModel's.
- Caveat: the truth comes from LCModel's own decomposition.

**Osprey "matched" arm (RH):** our measured 37 °C basis (not simulated, apart from a few
singlet-only spectra), with `scripts/benchmark/osprey_procedures/3Step_Spline_LCModelMatched.json`.
- This is Osprey's 3-step procedure with our fit range (0.1–4.3 ppm, 0.13–4.33 on its
  4.68 axis), spline DKNTMN 0.02, LCModel's default MM/lipid set (MM09/12/14/17/20,
  Lip09/13a/13b/20) and Gly. Osprey's fitter and regularisation are unchanged.
- `osprey_six_ways.m` takes a procedure file.
- The scorer's Gly+mI uses Osprey's Gly when it is fitted.
- **Result** (600 draws; mean bias, ratio to tCr; LCModel / our basis / matched):
  - Glu −0.01 / +0.47 / +0.09; Glx −0.01 / +1.21 / +0.45; GSH 0.00 / +0.28 / +0.14;
    Tau −0.07 / +0.37 / +0.03. Matching largely fixes Osprey's glutamate-region error.
  - But Gly+mI −0.05 / +0.04 / +0.38, PE −0.01 / −0.01 / +0.48, Asc −0.05 / +0.06 /
    +0.31: the background moves to Gly, PE and Asc.
  - The mI/Gly split depends on the background (ACC −0.4, wm75/putamen +0.25 to +0.5).
  - Osprey's SD stays near LCModel's.
  - With basis, range, spline and MM matched, what remains is the fitter: the
    regularised spline and the lineshape model.

**Phase 2 tooling:**
- `mrsi-recon --nifti-mrs --nifti-only` exports grids without fitting.
- `scripts/benchmark/osprey_mrsi_grids.m` runs Osprey-MRSI's native MRSI path
  (OspreyJob/Load/Process + `MRSI_gLCM_wrapper`, from its GE TE 30 example job) on a
  PRESS-box grid, without coreg/seg, and writes per-voxel amplitudes and CRLBs. Run it
  with stdin closed. sim_cortical_8: 165 voxels in 376 s.

**Osprey-MRSI phase 1 tooling** (`scripts/benchmark/`): `osprey_six_ways.m`,
`osprey_basis_from_lcmodel.m`, `score_six_ways.py`, `osprey_patches/` (two R2026b fixes to
the pinned Osprey clone) and `matlab_shims/`. See the plan, §6b.

**NIfTI-MRS import, MRSI grids (`recon/nifti_grid.py`).** `read_mrsi_geometry`,
`read_layout` and `reconstruct` accept a `.nii` / `.nii.gz` grid. So
`mrsi-recon --pfile grid.nii.gz` runs the whole chain (per-voxel fits, regional fits
from region files, quality gate, manifest), and `mrsi-segment --pfile grid.nii.gz`
projects a segmentation onto it.
- **Our own exports** (they carry `SpectroSurfer_geometry`) round-trip the geometry
  exactly: PRESS box, zero-fill, acquired matrix and cell numbering. A PRESS-box crop
  goes back at its cells, and no further processing is applied.
  - Check: sim_cortical_8 from its exported box gives the original region files
    byte-identical, and the original regional fits (252 rows: %SD, S/N, FWHM,
    voxel counts and tissue fractions identical; 4 ratios differ by 0.001, the
    original fits' `.RAW` text precision).
- **Foreign grids:** geometry from the affine (verified against the cell centres).
  - The acquired matrix is taken as the grid (zero-fill factor 1, said in a note).
  - The analysed region is the largest centred odd block, since there is no PRESS
    box.
  - Our post-zero-fill ECC is applied when the recon asks for it.
- **Limits:** 2D single-slice grids; coil-combined only (`DIM_COIL` refused); `DIM_DYN`
  averaged; `--exclude-coils` refused.

**Acquired matrix and PRESS box for foreign grids (`mrsi-nifti-geometry`).** NIfTI-MRS
carries neither, so they go into a sidecar, `<stem>.geometry.json`, beside the grid.
Every tool reads it, and the NIfTI file itself is not modified.
- `--acquired-matrix NX NY` sets the zero-fill factor, and with it `N_independent`.
  The factor is now per axis (`MRSIGeometry.grid_shape`) for non-square grids.
- The PRESS box is given either as `--press-cells COL0 COL1 ROW0 ROW1` (the file's
  voxel indices) or as `--press-size` + `--press-center` (mm, RAS).
  - An off-centre box is analysed about its own cell: `MRSIGeometry.box_cell` /
    `analysis_center`, used by `analyzed_indices`, `ReconResult.physical_grid` and
    `mrsi-region`. P-file geometries are unchanged (`box_cell` None = the grid
    centre).
  - A block that would run off the data, or a centre outside the grid, is refused.
- Without a sidecar, a non-square foreign grid's default block is centred on the
  data's own centre cell.
- **Check:** sim_cortical_8's full 32×32 export, stripped of its SpectroSurfer record
  (same data and affine), was given `--acquired-matrix 16 16 --press-cells 9 23 11 21`.
  It reproduces the original analysis exactly: the same 15×11 cells, five region
  files byte-identical, 252 regional fits identical (4 ratios ±0.001), and the same
  N_independent.

## Unreleased — 2026-11-01

**NIfTI-MRS, single voxel (`mrsi_pipeline.io.nifti_mrs`).** This is the first step
of the Osprey-MRSI benchmark (`docs/osprey-mrsi-benchmark-plan.md`).
- `write_svs` / `svs_image` take LCModel-convention FIDs, `(n,)` or `(n_dyn, n)` along
  `DIM_DYN`, plus TE/TR, spectrometer frequency, an optional affine and user header keys.
- `read_svs` reads them back.
- ~~The data on disk equal spec2nii's own LCModel `.RAW` conversion; NAA at 1.99 ppm in
  FSL-MRS~~ wrong; corrected 2026-11-02 (see that entry).
- `scripts/benchmark/export_six_ways.py` exports the ACC background six-ways
  simulation (6 conditions × 100 draws + noiseless).

**NIfTI-MRS import, single voxel (`mrsi-svs`).** RH's choices (2026-11-01) are
our own processing, a water reference when given, and a basis that must match.
- `io/nifti_mrs.NiftiMRS` loads any NIfTI-MRS file, in the LCModel convention, with
  its dimension tags and header fields.
- `svs/nifti.py` does the rest:
  - `reconstruct_nifti`: with a reference, `svs.recon.reconstruct` (coherent ECC +
    PWS); without one, `combine_without_reference`;
  - box geometry from the affine;
  - `basis_mismatch` refuses the default GE sLASER TE 30 basis for other sequences or
    TEs unless `--basis` is given;
  - `discover_nifti_svs` pairs water references.
- `io/sources` recognises a NIfTI-MRS folder (layout `nifti_mrs`).
- `combine_without_reference` is factored out of `reconstruct_preaveraged`. It gives
  identical results on three real on-scanner-averaged voxels.
- Writers now record `SequenceName`: the P-file psd for MRSI, `slaser_cni` for the
  six-ways export.
- An exported noiseless ACC simulation, fitted through `mrsi-svs`, reproduces the
  original LCModel fit exactly.

**NIfTI-MRS, MRSI grid.**
- `write_mrsi` / `write_recon` / `read_mrsi` (`io/nifti_mrs.py`) store
  `[col, row, 1, t]` with the RAS affine from the P-file geometry: voxel (i, j) sits at
  `cell_center(i + col0, j + row0)`, and the slab is the third axis.
  - The header carries a `SpectroSurfer_geometry` record (PRESS box, zero-fill, the
    voxel ↔ cell mapping) and the recon settings.
- `mrsi-recon --nifti-mrs` writes the whole zero-filled grid (`<scan>_mrsi.nii.gz`) and
  the analysed PRESS-box cells (`<scan>_mrsi_box.nii.gz`).
- `scripts/benchmark/check_nifti_orientation.py` checks an export against the
  pipeline's own region fractions. On sim_cortical_8 the correlation is r = 0.995
  (columns flipped 0.76), and the FIDs equal the fit's `.RAW` files.

## Unreleased — 2026-10-30

**Every in vivo testcsi MRSI fit is now on the current recon defaults (data fix, no
code change).** 40 scans in `GUI_output` were still September fits (HSVD on,
per-coil ECC on) and had only been touched for Gly+MYO. All are refit from
scratch (no `--reuse`): the cortical and subcortical series of testcsi25–47 and
51, including the six V3–V8 cortical test-retest pairs. The old outputs and
per-voxel fits are in `GUI_output/_backup_2026-10-30_pooled_regions/` (seven
test-retest scans) and `_backup_2026-10-30_old_default_refit/` (the other 33).
Rejected studies, troy, the piglet and the sims were left as they were.
- `--reuse` after a default change is not a refit. It keeps the old per-voxel
  fits, which also decide which sub-voxels enter a region, but rebuilds the
  regional sums under the new recon, so the scan ends up mixed.
- testcsi47_3_2 had lost its forced subcortical gate in the 10-27 regrid and is
  re-gated (`--quality-gate subcortical`).
- The region workbooks and `Regional_fit_montage_10302026` are rebuilt. The
  workbook notes now state the recon defaults. The small thalamus and pallidum
  regions of several subcortical scans now fail on S/N.
- Pooled-region test-retest (6 pairs) against an edited DEW-MEGA-PRESS paper:
  - GSH repeatability scales with volume (ACC 11.5 %, all cortical GM 8.6 %, GM+WM
    5.3 %, against 7.4 % edited in 24 mL).
  - PE stays at about 19 %, against 9 %: it is limited by fitting at 3.2 ppm, not by
    noise.
  - Results are in `~/Desktop/pooled_test_retest/`; the pooled regions are not in
    `GUI_output`.

## Unreleased — 2026-10-27

- **testcsi49 rejected (RH).** Its MRSI FOV was set to 240 mm instead of 140 mm
  (14x14, series 8_1 / 8_2) or 160 mm (16x16, series 6).
  - It is added to the rejected-study lists in `scripts/regional_tables/region_sheets.py`,
    `scripts/csf_null/svs_shot_phase.py` and `scripts/ideal_ref/ideal_reference.py`.
  - An audit of every testcsi MRSI series found no other FOV / matrix mismatch.
- **testcsi47's outputs were on stale grids.** 47_3_1 and 47_3_2 had been
  zero-filled to 64 (483 sub-voxels) and 47_5 to 16 (25). They are re-segmented and
  refit at 32, giving 9x11 = 99 sub-voxels; this is a data fix, not a code change.

## Unreleased — 2026-10-24

**`mrsi-recon --exclude-coils N ...`** drops the given receive channels (0-based)
everywhere in the recon: the combination, the noise statistics and the water QC.
Water-QC flags keep the real channel numbers. The manifest records
`recon.exclude_coils` and `acquisition.coils_combined`.

Why it was added: to test whether testcsi52's fit artefact (RH: an "echo" giving a
high-frequency artefact that lowers the quality-gate S/N) sits on particular
receive channels. Excluding channels 13, 14, 17, 18, 19 and 20 (an A/B in
`~/Desktop/coil_exclusion_test`) changed regional S/N by at most 1, and no region
changed quality pass/fail.

**Correction (same day).** The per-coil analysis that picked those channels was
**misregistered**: it made images with its own FFT convention, so `press_mask`
did not mark the PRESS box. Its claims are withdrawn:
- an in-box component on channels 13–20 with a coil profile unlike the tissue's;
- off-resonance water at 4.1 / 3.5 ppm;
- "present in every channel".

On the pipeline's own `kspace_to_image`, the in-box early signal of all three scans
(52_4, 52_11, 53) is one coil-space component, the tissue's own (overlap 1.00);
the second is at noise. The artefact is not yet characterised.

**`mrsi-recon --null-early-component [THRESHOLD]`** (with `--null-window-ms`;
`recon/coil_null.py`) is coil-space nulling inside the PRESS box. Per acquired
voxel, it projects out the early window's leading coil vector where:
- that component exceeds THRESHOLD × noise (default 5), and
- its overlap with the tissue window's (30–150 ms) coil vector is below 0.8, so a
  voxel's own tissue is never removed.

The manifest records `recon.null_early_component`. On testcsi52_4, 52_11 and 53 it
nulled 0 of 25 in-box voxels, because every early component was the tissue's.

**testcsi52's artefact, characterised from the LCModel residuals.** The analyses
were scratch scripts and are not in the repo.

- **Band:** it is a fast ripple confined to 4.3–3.6 ppm. The residual there is 2.4–2.7×
  the 2.6–1.6 ppm residual per sub-voxel (median), against 1.13× in testcsi53.
- **Not caused by:** residual water (HSVD removes it, ripple unchanged), lipid,
  zero-fill ECC, or water sidebands.
- **Where:** a focus at the anterior-medial corner of the box (R18 A17; cols 17–20,
  rows 11–15), up to 6.5×.
- **Which coils:** per single-coil recon, coil 1 carries most of it, then 2 and 5,
  then 14, 17 and 18. This does not track their sensitivity to that corner.
- **Excluding coils 1, 2, 5, 14, 17 and 18:**
  - halves the corner block's excess (5.4–5.9 → 2.6–2.7) and raises its S/N (6 → 10,
    7 → 13);
  - lets the caudate, 52_11 UR3x3 and 52_4 svs7 pass the quality gate;
  - lowers Glu/Gln: the artefact band overlaps Glx at 3.75 ppm;
  - costs thalamus S/N (12 → 9, 18 → 14).
- **The single voxels (`mrsi-svs --exclude-coils`, GE only):**
  - excluding the same six coils leaves the testcsi52 single voxels' S/N (3–6) and
    quality-gate results unchanged;
  - it largely repairs **svs9**, the failed top-right voxel at the MRSI hot spot:
    FWHM 0.215 → 0.129, Glu 5.5 → 0.99 × tCr, MYO 8.3 → 0.99;
  - its identical repeat, svs7, barely moves.
  - A single voxel has no phase encoding, so the coil-borne corruption at that
    corner does not need MRSI fold-back to explain it.
- **Mechanism (RH, 2026-10-26), supported by the HOS field map:** unsuppressed
  off-resonance water entering through the transition bands of the sLASER
  refocusing pulses.
  - **The source:** where the non-180° transition bands (each straddling its box
    edge, which is the half-height point) intersect, they form columns along the
    slab normal. Those columns run into tissue the shim leaves far off resonance.
    Above testcsi52's slab the median field is −50 to −85 Hz, with 20–43 % of the
    tissue beyond −100 Hz, against ±20 Hz in the slab and within 10 mm of the box.
  - **Why it lands in the band:** that water sits near 3.2–4.3 ppm, outside the
    CHESS stop band.
  - **testcsi52 against testcsi53:** testcsi52's transition-band columns are 1.3–2×
    more out of band than testcsi53's, most clearly along the RL edges (below the
    slab: median −57 against −22 Hz). But testcsi53's are not clean, so crushing and
    coil sensitivity must also matter.
  - **Protocol:** the clean testcsi53 is therefore not evidence that the AC-PC
    protocol avoids the artefact (RH).
  - **Figure:** `scripts/regional_tables/coil_layout_figure.py` draws the PRESS box,
    the MRSI FOV and the excluded coils on panels A and B. The coil positions are
    ASSUMED: the Nova 32-channel manual's Appendix I layout, with channel c taken as
    P1-(c+1) or P2-(c-15), mirrored left-right so that coil 1 sits anterior-right.
- **Possible cause:** RH suggests fold-back of pickup from beyond the 140 mm FOV;
  testcsi53 (160 mm, AC-PC) has no artefact. That is unproven: the hot spot's exact
  ±FOV alias positions are outside the head.

New scripts:
- `scripts/regional_tables/svs_on_panel_e.py`: SVS boxes on panel E, and `--sagittal`.
- `compare_3x3_svs.py`: MRSI 3x3 regions against the matched single voxels, from
  the ungated tables, leaving out failed single-voxel fits (FWHM ≥ 0.15 ppm).
- `svs_mrsi_fit_array.py`: the matched SVS / MRSI fit pages side by side.

## Unreleased — 2026-10-23

**A subcortical simulated study, `sim_subcort` (left basal ganglia, putamen).**
It is the putamen analogue of `sim_cortical`: exam 9907, MRSI series 8–13 and an
SV L BG anchor in series 15. It is built by
`scripts/synthetic/build_sim_subcort.py`.

- **Third tissue truth.** `session_kspace` and `voxel_frames` take an optional
  subcortical-GM truth for the subcortical-GM fraction. Without one,
  subcortical GM keeps the GM truth, so every earlier study is unchanged.
  `synthetic.study.load_truth_set("subcort")` provides:
  - cortical GM from the ACC set;
  - subcortical GM and the slab's WM, unmixed from the five-session putamen and
    slab-wm75 truths (`ideal_put.COORD`, `ideal_wm75_subslab.COORD`). These come
    from testcsi26_6, 28_6, 29_10, 35_6 and 39_6 via
    `scripts/ideal_ref/ideal_reference.py --set subcort`.
- **Putamen tCr: 10.0 mM** (RH). It starts from the three water-referenced L-BG
  voxels (26 svs12, 29 svs16, 35 svs12), carried by the anchor's GM/WM 1.3 rule
  (`scripts/ideal_ref/subcort_tcr.py`): 10.61 mM uncorrected; the voxels' plain
  mean is 10.09 mM.
  - The putamen's shorter water T2 is then corrected, bounded by its R2\* excess
    over ACC (+4.4 to +8.1 s⁻¹ per session). With water R2 = 1/99 ms + k·ΔR2\*,
    k = 0.3–1 gives 9.4–10.2 mM; 10.0 mM is the k = 0.5 middle.
  - The slab wm75 gets the same factor: 8.82 → 8.31 mM (the cortical wm75 is
    8.36 mM).
  - The unmixed subcortical GM is 10.40 mM tCr and the slab WM 7.99 mM.
- **Putamen background-split sensitivity** (`scripts/ideal_ref/background_swap_put.py`).
  The putamen metabolites were fitted under five backgrounds: their own, the ACC
  truth's, the cortical wm75's, the slab wm75's, and none. At S/N 17 the biases
  span:
  - Glu −0.13 to +0.08 and Gln −0.10 to +0.02 (ratio to tCr): these follow the
    background;
  - NAA+NAAG −0.05 to +0.06 and MYO −0.01 to +0.06;
  - Gly+MYO −0.01 to +0.06 and tCho −0.02 to −0.01: robust.
  The ACC split does not reduce the putamen biases. The MYO over-estimate
  appears under the putamen's own and the ACC background alike (noiseless
  +0.05 / +0.08), and also under the slab wm75's, so it is not specific to the
  putamen fit's split.
- **Scoring and the "ideal sim truth" reference.** Both score put, pal, caud,
  thal and nacc against the subcortical truth when the study has one. That truth
  is putamen-derived chemistry for every subcortical GM label.
- **Anchoring a simulated subcortical scan.** A subcortical scan is anchored only
  when its series description holds the word `sim`, which the sim builders add.
  It uses only simulated subcortical voxels: put is matched at ≥ 25 %, otherwise
  the voxels' mean. The voxel tissue factor comes from its gm/wm, since
  subcortical GM is part of gm. In vivo subcortical scans stay unanchored.
- **Re-reconstruction.** testcsi26_6, 28_6, 35_6 and 39_6 were re-reconstructed
  with the current defaults (per-coil ECC off, HSVD off); they had been fitted
  with the September defaults. The earlier outputs are in
  `GUI_output/_backup_2026-10-23_subcort_rerecon/`.
- **testcsi47_3_1 / _3_2 re-gated as subcortical (forced).** No refit was needed.
  Their P-file carries a reused single-voxel protocol name, `SV_rACC_sLASER_30`.
- **`mrsi-refresh` now adds a later Core metabolite.** If one joined the Core set
  after a scan was fitted (Gly+MYO, 2026-10-17), it enters that scan's core table
  in Core order. The older testcsi fits were re-run on their own spectra to
  report Gly+MYO, using `scripts/regional_tables/add_gly_myo.py`.
- **Regional spreadsheets and fit montages.** `scripts/regional_tables/`
  (`region_sheets.py`, `fit_montage.py`) builds them.

## Unreleased — 2026-10-22

**Compute in the browser for the simulated studies.** A study one level inside a
container folder (``MRS_data/mrsi_sims/sim_cortical``) is now discovered with its
raw source, so the study page offers Compute instead of listing it output-only.
A sim's ground-truth labels (``<container>/truth/<study>/labels.nii.gz``, mask
beside them) count as its segmentation: fits project them and the single-voxel
step gets them (``--labels``); Segment is replaced by a note, and a segment
request for a sim is refused.

- The ideal truths are found on a server too: ``default_truth_dir()`` takes
  ``$MRSI_TRUTH_DIR``, else ``~/Desktop/truth``, else
  ``~/MRS_data/mrsi_sims/truth/ideal``. A stored "ideal sim truth" reference had
  failed a browser fit on svid3, where the Desktop path does not exist.
- Re-applying a stored reference after a fit is **no longer fatal**: one that cannot
  be resolved logs a warning and the fit keeps its results.

## Unreleased — 2026-10-20

**GE `slaser_cni` single voxels** (ACDC exam 34502, series 25/26) now read. The
scanner sums the averages into `rh_nframes` frames of `rhi_nex` each (2 x 32 =
`rhi_user4` 64) and stores **no unsuppressed water reference**; the reader had
taken the PRESS layout (water frames, then single averages) and refused the
file ("-62 water frames"). The new layout is recognised only when the header's
frame, NEX and average counts agree (`SVSLayout.pre_averaged`), and is
reconstructed like SPF (`reconstruct_preaveraged`): ECC per frame from residual
water, then t=0-aligned, |s|^2-weighted coil combination. No PWS and no water
scaling, so ratios to tCr only (as a Siemens voxel without a reference).

- P-file exam numbers are read **unsigned** (`rhe_ex_no` is an unsigned short on
  the scanner; exam 34502 read as -31034 and did not match its DICOM StudyID),
  also in the PHI scan.
- Scanner-export staging is **rebuilt fresh** each run (it is only symlinks); a
  stale staged folder from an earlier run had been discovered as a second voxel.

## Unreleased — 2026-10-18

⚠️ **Re-baselines MRSI numbers.** Per-coil ECC (`--ecc-per-coil`) is now **off by
default** for the MRSI grid recon and the Recon tab (on since 2026-09; the
single-voxel path has its own setting and is unchanged). The Recon tab now passes
`--ecc-per-coil` / `--no-ecc-per-coil` explicitly either way.

- **Why (RH, 2026-10-18):** the multi-coil simulations found no true gain from
  per-coil ECC (and with ECC at 64 it failed at S/N 16), the ground-truth and
  synthetic-study tests were all run with it off, and RH chose it as the default.
- **Reproducing earlier runs:** pass `--ecc-per-coil` (2026-09 to 10-18), plus
  `--remove-water` for runs before 2026-10-13. `scripts/test_retest/test_retest.py`
  now pins both flags in every configuration and adds `fermi_pcoff_nohsvd` (the new
  default).

## Unreleased — 2026-10-17

- **`Gly+MYO` is a new reported sum** (`lcmodel/control.DEFAULT_COMBINATIONS`;
  RH, 2026-10-18). Gly sits under the MYO singlet at 3.55 ppm and takes MYO
  signal as S/N falls and lines broaden: in the ideal ACC six-condition
  simulation fitted Gly rose 0.81 → 1.63 mM (truth 0.54) while MYO fell
  7.19 → 6.30 (truth 7.94); in white matter, with no Gly in the truth, 0.20–0.68
  mM of Gly appeared. The sum held at 7.80–8.00 mM (truth 8.48) with a smaller
  SD, so **use `Gly+MYO` for myo-inositol**. A sum only — no fitted value
  changes, the tables just gain a row (`scripts/mm_basis/ideal_conditions_mm.py`,
  model `nogly`).
- **`Gly+MYO` joins the core reported set** (`io/config.CORE_METABOLITES`),
  beside `MYO`. Studies fitted before this change lack the column and are
  reported without it (with the core-set warning) until they are refitted;
  `mrsi-refresh` does not refit.

- **`mrsi-recon --gaba-fit nomm`** (default `default`, no change): also refits
  every region with LCModel's simulated MM and lipid terms omitted and reports
  that fit's **GABA only** in new columns on the GABA rows, `gaba_nomm_ratio`,
  `gaba_nomm_crlb` and `gaba_nomm_mM_est` (the default fit's anchored scale,
  rebuilt by `quant.anchor` whenever a study is re-anchored). Files
  `<scan>_regions/<scan>_<region>_nomm.*`; `mrsi-refresh` re-merges them; the
  recon manifest records `lcmodel.gaba_fit`. Module `lcmodel/gaba_nomm.py`.
  - **Why (RH, 2026-10-17):** against ground truth, dropping the MM/lipid basis
    cut the GABA overestimate 60–70 % (8-subject synthetic study mean |bias|
    0.035 → 0.013 ratio to tCr; ideal ACC/wm75 six conditions 0.27 → 0.18 and
    0.52 → 0.41 mM) and in vivo improved ACC GABA test-retest (within-subject
    SD 0.029 → 0.018, V2–V8). It made Glu/Gln worse in grey matter (synthetic
    Glu 0.023 → 0.048), so it does not replace the default fit. A split MM20
    and a measured inversion-nulled MM basis (Landheer 2020) were tested and
    rejected (`scripts/mm_basis/`).

## Unreleased — 2026-10-13

⚠️ **Re-baselines MRSI numbers.** HSVD residual-water removal (`--remove-water`)
is now **off by default** for the MRSI recon and the GUI (the single-voxel path
was already off). `--remove-water` / the Recon tab box reproduces the
2026-09-24 to 10-13 runs.

- **Why (RH, 2026-10-13):**
  - Simulation: fitted on noisy data, HSVD removes a broad negative tail with
    the water (about −4 % of the NAA peak at 4.1–4.3 ppm at 0.05 ppm, −9 % at
    0.03 ppm, −1 % at 1 ppm; absent before HSVD). With it off, GABA bias fell
    about 40 % at 0.05 ppm and Gln/Glx and GSH bias fell slightly; PE moved
    0.1–0.2 mM more negative; precision was unchanged.
  - V2–V8 cortical test-retest (`fermi_pcon_nohsvd`): GABA within-subject SD
    0.87× default [0.83, 0.95] (V3–V8 0.86× [0.82, 0.93]). GSH 1.12×
    [0.99, 1.24] (n.s.; RH: acceptable, below the GABA-editing penalty without
    its T2 weighting and low S/N). Everything else ≈ 1. SVS agreement unchanged.
- **Simulation:** `mrsi-bias calibration --no-hsvd`; `--composite-from COORD`
  (one metabolite set, another fit's spline + MM + lipid); a failed LCModel fit
  is dropped, not fatal. The sim's own default is still HSVD on, to stay
  comparable with the lock-down runs; pass `--no-hsvd` to match the new recon
  default.
- **Figures:** `scripts/multicoil/method_boxplot.py` (bias and precision in mM
  by method, every metabolite, common −3 to 4 mM axis, regional-fit LCModel
  S/N), `scripts/multicoil/truth_spectra.py` (`--matched`, `--no-hsvd`),
  `scripts/test_retest/retest_figure.py`.
- **Test-retest:** `scripts/test_retest/extended.py` scores any metabolite
  (GABA, GSH, Glu+Gln, …) from the full tables; configs `fermi_pcpoly2e`
  (Coello order-2 eddy-only: test-retest SD 1.43× [1.19, 1.65], rejected) and
  `fermi_pcon_nohsvd`; a subcortical pair set (`TEST_RETEST_SET=subcortical`).

## Unreleased — 2026-10-12

- **`mrsi-web --device {cpu,cuda,auto}`** (default cpu, unchanged): the
  FastSurfer device for segmentations started from the browser. `auto` picks
  cuda when `nvidia-smi` lists a GPU. Job titles show the device.
- **`mrsi-web --workers N`:** concurrent LCModel fits for browser MRSI jobs
  (default: mrsi-recon's 6).
- The desktop Anatomy tab preselects cuda when a GPU is visible.
- `docs/deploy_web_server.md` covers the GPU check (Blackwell needs a PyTorch
  built for CUDA 12.8+), memory and storage sizing, and the CNI collaborator
  server's settings (`--device cuda --workers 18`).

- **Tissue motion in the multi-coil sim:**
  - `mrsi-bias calibration --motion-map PERCENTAGES --deep-jitter RAD
    --global-jitter RAD` splits the tissue into a moving compartment (e.g. the
    subcortical map; Greitz 1992) and a static one. Each draw rotates their
    encodes independently, plus a global per-encode phase.
  - Defaults come from the measured SVS (`multicoil.GLOBAL_JITTER_RAD`,
    `DEEP_JITTER_RAD`).
  - `scripts/multicoil/stage_b.py run_motion` adds moving/static groups. The
    CSF-null effect is still null.
- **`scripts/csf_null/svs_shot_phase.py`:** shot-to-shot residual-water phase in
  the existing GE SVS (all 196 averages stored).
  - Thalamus and insula scatter more than ACC/PCC/DLPFC (5.7 vs 4.2°,
    p = 1e-4), unrelated to voxel CSF.
  - troy CSF-null lowers it in 3/3 pairs.
- **`scripts/paper1/fig2_sum_order.py`:** a draft Fig. 2 for Paper 1 (before vs
  after a sum), drawn from the sum-order runs and test–retest.

## Unreleased — 2026-10-11

- **Coello-style spatio-temporal polynomial ECC reference** (Coello et al., MRM
  2020;84:11), here fitted to each sub-voxel's own residual water with no
  reference scan.
  - **How it works:** `--ecc-reference poly` (or `--od-ecc-reference poly` on
    the Kirchner path) fits the smooth reference's time-varying phase across
    space with a 2-D polynomial (`--ecc-poly-order`, default 4). Each sub-voxel
    keeps its own zero-order phase.
  - **`poly_eddy`** smooths the eddy terms only, so every sub-voxel keeps its
    own B0 frequency.
  - **Where:** `recon.ecc.spatiotemporal_phase`. Per-coil ECC uses taper for
    both, as it does for smooth.
  - **Recon tab:** two new water-reference choices and an order control
    (extrapolation is locked to linear).
  - **Records:** the manifest records `ecc_poly_order` and
    `od_ecc_reference`; fit titles read `zfecc(poly4)` / `+poly4eddyecc`.
  - **Simulation:** arms `mc_poly{2,4,6}[_eddy]` and
    `mc_ecc64_poly{2,4,6}[_eddy]`.
- **`--ecc-per-coil-reference {auto,brick,taper,smooth,poly,poly_eddy}`.** `auto`
  (the default) keeps the old rule. The Recon tab has a "per-coil reference"
  combo, the manifest records `ecc_per_coil_reference`, and fit titles read
  `+percoil(poly4eddy)` when it is set.
- **Simulation, before vs after a sum** (`sim/sum_order.py`, arms `bs_*`): the
  same correction after zero-fill, before interpolation, or before the coil
  sum, each with an estimated or an oracle phase. Applied after the last sum,
  ECC leaves per-voxel %SD exactly as without ECC.
- **Default recon decided: unchanged** (`docs/multicoil-study.md`). The
  polynomial references stay off by default: they look better in simulation,
  but are 17–24 % less reproducible on test–retest.
- The panel caption names the post-zero-fill ECC reference, and no longer
  calls every Kirchner output ECC "brick".
- `scripts/multicoil/default_lockdown.py run --tag NAME ARM ...` adds an arm set
  beside the first (same seeds); `score` merges them.

## Unreleased — 2026-10-10

- **`mrsi-recon --od-ecc-reference {brick,smooth}`** (Kirchner path): the
  reference for the output ECC and for `--b0-source ecc`'s fine-grid ECC.
  Default brick, unchanged; smooth avoids the brick-wall phase discontinuity.
  The manifest records `fine_ecc_reference` / `output_ecc_reference`.
- **Multi-coil sim:**
  - `--coil-freq-sd-hz`: per-coil frequency disagreement beyond sensitivity
    weighting, measured at most ~0.25 Hz on four cortical scans;
  - arms `mc_ecc64_smooth`, `mc_ecc64_smooth_pcoff`, `mc_kirchner_smooth`;
  - Stage B (CSF-null) results;
  - the default lock-down on overall absolute bias.

  See `docs/multicoil-study.md`.
- **Real-data scripts:**
  - `scripts/test_retest/svs_agreement.py`: MRSI region vs session SVS, an
    overall-bias proxy;
  - `scripts/test_retest/pooled.py`: pooled within-subject SD relative to the
    default, bootstrapped over volunteers;
  - `TEST_RETEST_EXCLUDE`;
  - configs `ecc64s_pcoff` / `ecc64s_pcon`;
  - `scripts/multicoil/default_lockdown.py`.

## Unreleased — 2026-10-09

- **🐛 Prewhitened coil combination normalised every voxel to its own NAA.**
  `recon._combine_prewhitened` took the per-coil sensitivity from the NAA peak
  (coil × object) and divided by sᴴΨ⁻¹s, so each voxel's NAA came out at
  exactly 1. Per-voxel S/N was unaffected, but regional sums weighted voxels by
  1/NAA and absolute scale was lost. The sensitivity is now unit-RSS per voxel,
  and the output is object × RSS(coil). `--prewhiten` is not a default; any
  prewhitened result, including the 2026-10-09 coil grid, predates the fix.
- **`mrsi-sim-pfile --target-snr` calibrated on a high-pass recon.** A
  leftover fftshift/ifftshift around the Fermi filter (from the 2026-08-09 bug)
  turned it into a high-pass after the 2026-08-25 DC change. Fixed.
- **Multi-coil Monte Carlo** (`mrsi-bias calibration --multicoil TEMPLATE`).
  The phantom is built per channel from a template's water-derived
  sensitivities, applied on the fine object grid, and its measured noise
  covariance (Cholesky-coloured, per phase encode). It runs the real coil stage
  through `recon.reconstruct_coils`, the new in-memory seam that
  `reconstruct(pfile)` now wraps (bit-identical). There are eight `mc_*` arms.
  `--csf-fraction` / `--suppression` / `--csf-jitter` add a CSF water pool with
  troy's measured residual doses and per-encode pulsation. See
  `docs/multicoil-study.md`.
- `calibration_summary.csv` gains `reported_sd_tcr` / `empirical_sd_tcr`, the
  SDs in units of each arm's noiseless tCr. Arms differ in global signal scale
  (Roemer vs magnitude-weighted combination, Gaussian SRF vs Fermi), which
  absolute units carry.

## 2026-10-08

- **Each MRSI now gets the field map acquired just before it.** A session's
  HOS maps are shim iterations run before each MRSI, each recording the field
  at its own shim state. Discovery used to take the finest map. On testcsi39
  that was a HOSpatch map acquired 18 minutes AFTER the cortical MRSI, which
  correlated −0.27 with that MRSI's own residual-water frequency; the last
  iteration before each MRSI correlates +0.38 to +0.47.
  - `imaging.discover.phase_before` / `phase_for` choose the last map at or
    before the P-file's acquisition minute, falling back to the finest map when
    times are missing.
  - Used by the Figures tab (default of the map combo), `mrsi-figures`, the
    recon's panels and Kirchner `--b0-source map`.
  - ⚠️ Panel B and the field statistics already in GUI_output were made with the
    old choice; re-render to update.
  - The HOS maps are registered correctly (head-mask Dice vs T1 0.86 / 0.91 as
    sampled); there was no orientation bug.
- **`mrsi-recon --spatial kirchner`**: overdiscrete B0-corrected reconstruction
  (Kirchner MRM 2017) as an alternative to Fermi + post-ZF ECC. See
  `docs/overdiscrete.md`. Not the default.

- **`mrsi-bias calibration`: Monte Carlo LCModel %SD calibration.** Measures,
  against known truth and 200 independent noise draws, whether LCModel's %SD
  stays honest after each processing arm:
  - no ECC, nominal-grid ECC, post-zero-fill ECC (brick or smooth reference);
  - Lorentzian or Gaussian apodisation, and truncation (experiment arms only;
    the recon still never apodizes).

  Results are in `docs/calibration-study.md`. **Headline:** per voxel every ECC
  arm is harmless, but in summed regions the smooth reference understates %SD
  about 1.6× relative to no-ECC while slightly worsening real precision. The
  brick reference does not.
- **Simulated studies resolve again.** `io.sources._is_standard` required the
  canonical `<exam>_<series>_<n>_pfile.7/` name, so every `mrsi-sim-pfile` cell
  (`sim_pfile.7/`) failed with "no P-files found". It now also accepts a
  `*pfile.7/` directory holding a `P*.7`, as `io.config` always has.
- **Sim regions gain a centred 7×7** (`middle7x7`), in `mrsi-sim-pfile` and in
  `scripts/check_sim_truth.py`. The reprocessed 60-cell matrix passes
  (worst |bias| 17.3 %).

## Unreleased — 2026-10-07

- **The recon grid is 32 x 32 for every study; `--zerofill N` to choose
  otherwise.** The grid size was read from the P-file's `rhr_rh_user4`, a
  reconstruction parameter the sequence writes for the scanner's own CSI recon.
  testcsi23 says 64 there and every later study 32, for byte-identical k-space
  (same matrix, FOV and file size), so testcsi23 alone was reconstructed on a 4x
  finer, 4x more correlated grid (interp 4.57 / 4, 483 and 713 sub-voxels) that
  no other study and not the legacy MATLAB used. `read_mrsi_geometry` now
  defaults to `DEFAULT_ZEROFILL` = 32 and keeps the header's value as
  `header_zerofill`, recorded in the recon manifest. Measured signal over the
  whole FOV confirms the header's FOV and box were always read correctly.
  - `mrsi-recon`, `mrsi-segment` and `mrsi-figures` take `--zerofill`; the Recon
    tab has a Zero-fill control that feeds both the projection and the fit.
  - Steps on an existing fit (Results, the Figures tab, `mrsi-figures`, megre)
    use that fit's grid from its manifest, so a fit made at 64 stays consistent
    until it is refitted. Every other study already said 32: unchanged.
  - testcsi23 s9 at 32: 165 sub-voxels (15 x 11, as testcsi39_8), header 64
    recorded.

## Unreleased — 2026-10-06

- **Results tab: the shown fit's own P-file.** It took the Recon tab's
  `current_pfile()`, which searched the raw study folder for an unzipped
  `*pfile.7` -- a Flywheel download holds only zips, so every Flywheel study had
  no interpolation factor and blank `weighted_se`, `n_independent` and
  `snr_roi_effective` in the desktop app (the command line stages first and was
  fine) -- and which returned the Recon tab's first ticked series rather than the
  fit on the page. `MainWindow.fit_pfile` now stages the study and takes the P-file
  the fit's recon manifest records, else the one its scan id names, else the only
  MRSI. testcsi39: series 8 now reads interp 2, series 6 interp 2.286.
- **Panels E and CE are titled for any scan** ("E  segmentation, MRSI plane",
  "C+E  spectra over the segmentation"): a cortical grid shows cortical parcels,
  and the old "subcortical segmentation" title was wrong there.

## Unreleased — 2026-10-05: GUI cleanup

- **MRSI megre figure in the single-voxel layout.** `<scan>_megre.png` shows an
  MRSI scan as `<exam>_svs<N>_megre.png` shows a voxel: rows T1 / R2* / QSM /
  SWI minIP | SWI, columns the PRESS box's three planes, the box in yellow, SWI
  dark spots in the box (same threshold), plus the analysed grid in cyan -- the
  cells in the MRSI plane, the cell boundaries across the slab in the two
  through-slice planes. It replaces `<scan>_megre_grid.png` (R2* and QSM only)
  and the short-lived `<scan>_swi_grid.png`; the browser lists it as **megre**
  and shows it in the scan's thumbnail row. Its SWI dark spots (red) use each
  sub-voxel's own threshold, exactly as the regional `swi_dark_fraction` does,
  rather than one threshold for the whole PRESS box. Regenerated for testcsi25–40 from
  the cached maps (the measured tables are byte-identical); the 80 old images
  are in `GUI_output/_backup_2026-10-05_megre_grid/`.
- **One acquisition, one name.** testcsi53's one MRSI was fitted as
  `testcsi53_5` while Series to fit still listed its single voxels, then as
  `testcsi53` after the fix: the same acquisition twice, shown twice. Runs now
  keep the name an acquisition was already fitted under (matched by the P-file
  its recon manifest records; `io.sources.acquisition_scan_id`), and only a
  study never fitted gets the default. The browser's Fit selected used the same
  rule: it always added the series suffix, so a browser fit and a desktop fit of
  a one-MRSI study had different names. The fit pickers and the browser also
  list an acquisition once: an older fit of the same P-file under the study's
  other name is hidden. GUI_output's `testcsi53_5` set (identical results) is in
  `_excluded/`.

- **Series to fit no longer lists single voxels for protocol-named Flywheel
  studies.** The MRSI/SVS split read only the acquisition folder name, which works
  for CNI's cortical labels (`MRSI …` / `SV …`) but not the subcortical ones:
  testcsi53 names its grid `R_Subcort_sLASER_30` and its voxels `…_SVS`, `…_C13`,
  `…_R13`, so five single voxels were listed. The matrix is now read from each
  zipped P-file's header (the first megabyte, streamed; nothing is extracted), with
  the label as the fallback.
- **Figures: panel A drew a single voxel's box** for a fit named by the bare base
  (`testcsi53`), which has no series ident to match: it fell back to the Recon
  tab's first ticked series, here a single voxel. The tab now asks the fit's recon
  manifest for the P-file it was made from.
- **Figures tab no longer stretches the window after Render panels.** The panel
  pages' matplotlib toolbar is gone, window/level moved into Render options, and
  paired settings share rows; the window's minimum height after rendering went
  from 1076 to below the other tabs'. The 3×3 boxes in D are **off by default**.
- **Panels A and B: the two views sit side by side.** Each square image was
  centred in its own half of the figure, so the extra width -- large in the GUI,
  and in an export made after viewing -- became a gap between sagittal and MRSI
  plane. They are anchored to the middle now, panel B's colour bar rides on the
  right-hand view, and both export with a tight bounding box.
- **A long output root no longer widens the desktop window.** The Anatomy tab's
  "Output root" and "T1 series" labels were plain QLabels, whose minimum width is the
  whole path; a ~190-character root forced the window to ~1,900 px. They now elide
  the middle of the path, with the full path in the tooltip.
- **Form fields fill their rows** (Inputs on every tab). macOS's default kept the
  Data directory boxes about 22 characters wide and squeezed the Recon tab's
  source line (`flywheel · testcsi53 · exam 32599 · …`) into an unreadable sliver.

## Unreleased — 2026-09-29: collaborator feedback

- **Study page laid out per series** (web). Each MRSI scan gets one line:
  - sub-voxel results, regional results and the region PDFs;
  - its own figures: Rx (A), phase (B), spectral grid (C), grid (D), grid seg (E),
    spectra on seg (CE), megre grid.

  Each single voxel gets one line too: fit, composition, box, seg. and megre. The
  gallery is one row of thumbnails per series (MRSI: A, CE and megre grid; SVS: each
  voxel's seg. view), instead of one flat grid.
- **Study page lists SPF fits** (web). The SVS path writes an SPF series' fit as
  `<base>_spf<id>.pdf`, but its box view stays `<exam>_svs<id>_box.png`. Discovery
  only matched `_svs<id>`, so SPF voxels had a box and no fit. Fits and composition
  CSVs now match `_svs<id>` or `_spf<id>`, and SPF rows are labelled `<base>_SPF<id>`.
- **Panels A/B/D/E per MRSI series.** `mrsi-recon` now draws them after each fit, as
  `<scan>_panelA.png` etc. beside panel C/CE. `mrsi-figures` and the imaging tab's
  export also name them by scan id. Before this they were exam-named and existed once
  per study, so a second series overwrote the first.
- **Default T1 window/level:** black at 0, white at 1.55 × the white-matter
  intensity, estimated as the median above an Otsu threshold. The old window ran
  from the 1st to the 99th percentile of all nonzero voxels. On a GE T1 that put
  white at scalp fat, so the brain rendered dark (WM at about a third of the grey
  scale). Panel E, CE, the SVS box and seg. views and the megre T1 row now share it.
  `--t1-clip` and window/level still override.
- **Regional tables:** `quality_class` / `quality_pass` / `quality_note` are kept
  as the last columns. The tCr anchor and the R2*/QSM/SWI merge used to append after
  them.

- **`mrsi-megre`: R2*/T2*, QSM and SWI in the MRS boxes and MRSI regions**, from the
  multi-echo GRE in testcsi25–40 (`docs/megre.md`).
  - Maps are written as NIfTI to `<study>_megre/`.
  - New columns in the SVS and regional tables, measured on the composition lattice,
    regions pooled with the fit weights. The SWI dark-spot measure follows cpb-mrs.
  - Figures per single voxel and per MRSI scan.
  - QSM is in-house (V-SHARP + early-stopped LSQR, lateral-ventricle reference) and
    reads about 30 % low in absolute ppb: use it for comparisons.
  - `mrsi-svs`, `mrsi-recon` and `mrsi-refresh` keep the columns current.
  - nibabel is now declared in the `imaging` extra.
- **CI:** `.github/workflows/tests.yml` runs the test suite on every push to main
  and every pull request, on Python 3.11 and 3.14. mrs-core is checked out beside
  the repo through a read-only deploy key (secret `MRS_CORE_DEPLOY_KEY`). Tests that
  need LCModel, FastSurfer, the basis set or study data skip on the runner; the five
  panel-E tests now skip when FreeSurfer's colour table is absent.
- **`mrsi-web --socket PATH`** serves on a unix socket instead of a TCP port, for a
  server shared by several logins. The app has no login, and a localhost port is
  reachable by every local user. The socket's folder must be private (created 0700,
  refused otherwise), the socket file is owner-only (0600), and a stale socket is
  replaced. It prints the `ssh -L 8888:PATH` tunnel command. See
  `docs/multiuser_server.md` (draft).
- **Anchored MRSI PDFs now show estimated mM.** Each anchored region is re-run with
  LCModel `FCALIB` so its Conc. column reads the apparent estimate: the new
  `conc_af_est` column, whose T2-corrected form is `conc_mM_est`. The title notes the
  scale; unanchored regions stay in arbitrary units. It runs wherever the anchor runs,
  only when the factor changes. The 76 regional fits of the 14 anchored scans were
  refitted (backup `GUI_output/_backup_2026-09-30_pre_fcalib/`).
- **SVS water scaling counts labelled CSF only; the sulcal remainder counts as grey
  matter** (`compose.scaling_fractions`). This reverses 0.10.0's sulcal-CSF correction
  for the water scaling: tested on the single voxels, the in-mask unlabelled voxels did
  not dilute the metabolites as CSF must, and correcting for them inflated tCr in
  CSF-rich voxels. The cohort tCr spread fell from 17 % to 11 %. All local SVS studies
  were re-run and the MRSI re-anchored (backup
  `GUI_output/_backup_2026-09-30_pre_labelled_csf/`).
- **Creatine T2 from Deelchand 2018 (LASER, matching our sLASER):** CH3 195 ms and
  CH2 161 ms, proton-weighted (`METAB_T2_GROUPS`), replacing a pooled 152 ms. Every
  Cre/PCr/Cre+PCr `conc_mM_af` and `conc_mM_est` is ×0.970. Other metabolites and the
  assumed T2 (202 ms) are unchanged. Existing SVS tables were recomputed in place
  from `conc_af`, and the MRSI tables re-anchored (backup
  `GUI_output/_backup_2026-09-30_pre_deelchand_t2/`).
- **Siemens single-voxel MRS DICOM** (`svs/siemens.py`, moved from cpb-mrs, which now
  imports it). `mrsi-svs`, the desktop "Single voxels" button and mrsi-web accept a
  Siemens session. Each repeat is fitted, plus a registered average of each group.
  The data are conjugated, with HZPPPM = the transmitter frequency and the GE sLASER
  basis. There is no water reference, so results are tCr ratios, and a new
  `sequence` column flags "Siemens PRESS (sLASER basis)". The box-on-T1 figure uses
  the session's T1 NIfTI. Repeats are grouped by SeriesDescription: folder-suffix
  grouping split `svs_se_30` from `svs_se_30_1…`, a bug also present in cpb-mrs.
  A study folder above the session works too: sessions are found up to three levels
  down, with a picker in the desktop app when there are several.
- **The spectral-quality gate flags, never blanks.** A regional or single-voxel fit
  whose FWHM or S/N fails keeps every value; `quality_pass` / `quality_note` mark it
  and the browser shows ⚑ on the row. `--quality-gate off` is unchanged.
- **`<scan>_regional_results_all.csv`**: the regional table with every metabolite
  (the Core table is unchanged). Written by `mrsi-recon`; existing studies get it
  from **`mrsi-refresh`**, which rebuilds both regional tables from the fits on disk
  (no refit, no raw data) and restores values the old gate had blanked. Single-voxel
  tables are restored by re-running `mrsi-svs`.
- **Browser regional page** (`/regional/<scan>`): Core / Alternate (typed,
  case-insensitive) / All metabolites, and a CSV of what is shown.
- **Local browser**: `mrsi-web --open` (data root defaults to `~/Desktop/MRS_data`
  when present; `--port 0` for any free port) and a **Browse results** button in the
  desktop app's header that starts a local server on the output root.
- testcsi23 and testcsi38 moved to `GUI_output/_excluded/` (not deleted).
- **SVS `conc_mM_af` to 2 decimals, for every metabolite.** Metabolites with no
  literature 3T T2 use an assumed T2 (`ASSUMED_T2_MS` = 202 ms, the table's median),
  LCModel sum rows are the sum of their parts, and macromolecules/lipids stay blank.
  A new `conc_mM_source` column says which (literature / assumed T2 / sum). The 10
  literature metabolites are unchanged apart from rounding.
- **Estimated mM for cortical MRSI from the session's SVS tCr** (`quant/anchor.py`).
  `conc_mM_est` = MRSI ratio × the water-scaled SVS apparent tCr, divided by the
  metabolite's T2 factor (same rules as SVS `conc_mM_af`). The MRSI `acc` region is
  anchored on the ACC voxel (the SVS voxel whose composition is >= 25 % `acc`); every other region, and `acc` without a usable ACC
  voxel, on the mean of the session's quality-passing cortical SVS. The TE must
  match. The `anchor` and `anchor_tCr_mM` columns say which. Subcortical scans stay
  blank. Written by `mrsi-recon`, `mrsi-svs` (which also writes
  `<study>_svs_voxels.csv`) and `mrsi-refresh`; the recon manifest records `te_ms`.
  Checked against the matched SVS voxels in `GUI_output/tcr_anchor_check/`.
  **Tissue-corrected** with a fixed GM/WM tCr ratio of 1.3 (the MRSI sub-voxels give
  1.29 once the receive profile is fitted out). The anchor tCr is carried from the
  SVS voxel's GM fraction to each region's, which cut the held-out tCr RMS error
  from 12.5 % to 9.0 %. The shift is wm75 about −12 % and GM regions +2 to +5 %.

---

## Unreleased — 2026-09-28: shared `mrs-core`

- **The recon and LCModel core moved to `mrs-core`** (a sibling repo,
  `../mrs-core`, v0.1.0), shared with bruker-mrs and cpb-mrs so a fix lands once.
  Moved: array ECC (`water_reference`, `phase_model`, `phase_from_water`,
  `ecc_phase`), HSVD water removal, per-shot alignment, PWS, water-line QC,
  `.RAW`/`.tab`/`.coord` I/O, the runner, PostScript plots, the `.BASIS` reader
  and lineshape helpers. The old import paths are aliases, so nothing else changed.
- **No numbers change**: testcsi35 (12 SVS voxels + the 165-sub-voxel R subcortical
  grid) reproduces every `.RAW`, `.H2O`, CONTROL and result CSV byte for byte, and
  every LCModel fit result.
- `Coord.residual` is now a property (was a method).
- The recon manifest records `mrs_core_version` next to `pipeline_version`.
- **Deploy**: rsync `mrs-core` to `~/mrs-core` beside the pipeline on svid3
  (`docs/server_install.md`).

---

## 0.10.0 — 2026-09-28

⚠️ **Re-baselines MRSI numbers.** The smooth-ECC + joint-HSVD recon defaults
(2026-09-24) change fitted values; `--ecc-reference brick --no-remove-water`
reproduces 0.9.3. New outputs (quality gate, regional tissue/CSF), a new CLI
(`mrsi-prescribe`), and a corrected SVS CSF fraction (2026-09-26) also change
what a re-fit writes. The day-by-day notes follow.

### 2026-09-28 — SpectroSurfer

- **SpectroSurfer is the display name.** The desktop window/dock and the web app
  now show the SpectroSurfer logo and icon (`docs/assets/logo/`).
  - The brain in the artwork is the public MNI152 ICBM 2009c template, segmented
    with FastSurfer (`MNI_LICENSE.txt`); the spectrum is synthetic. No subject data.
  - The artwork is regenerated by `docs/assets/logo/make_logo.py`, which also
    exports the icon sizes the software ships (`src/mrsi_pipeline/assets/`,
    `web/static/favicon.ico`).
  - Package, repository and console scripts keep their `mrsi-*` names.
  - The web footer no longer says "Read-only viewer"; the app has run jobs since
    Phase 2.

### 2026-09-26

#### Fixed (⚠️ changes SVS absolute concentrations)

- **SVS CSF correction now counts sulcal CSF.**
  - The single-voxel composition took CSF from the ventricle/CSF labels only.
    FastSurfer leaves sulcal CSF unlabelled, so cortical voxels read 0% CSF when
    they hold 9–13% (insula 17–23%).
  - `f_csf` in the Gasparovic water scaling was therefore under-counted.
  - The CSF fraction now also includes unlabelled voxels inside FastSurfer's
    `mask.mgz`, the same definition as the MRSI `csf` token.
  - testcsi35: NAA `conc_mM_af` +17–20% for ACC/DLPFC/PCC, +27–40% for insula.
    Deep voxels and all tCr ratios are unchanged.
- **The composition CSV gains a fifth fixed row, `csf_ventricular`** (the labelled
  part), placed after `subcort` so the first four keep their positions.
  `CSF_WARN_FRACTION` is now keyed on it, so the warning keeps its calibrated meaning.
- The sulcal-CSF sentinel is now 99999, not FreeSurfer's label 24, so the two stay
  distinguishable. MRSI `csf` percentages are byte-identical.

#### Added

- **Regional tissue composition** in `<scan>_regional_results.csv`: `gm_frac`,
  `wm_frac` and `csf_frac` per regional fit.
  - Weighted exactly as the spectra were combined (`lcmodel.regional.region_tissue`).
  - Motivation: the volunteer-grouping analysis found the regional tissue mix is
    itself volunteer-specific (acc GM ICC 0.70) and explains much of the
    between-volunteer MM17 difference.
  - The estimator-comparison table and `svs_results.csv` are unchanged.
- **Reserved `csf` projection token**: ventricle/CSF labels plus unlabelled voxels
  inside FastSurfer's brain mask (sulcal CSF is label 0 in FastSurfer).
  - `mrsi-segment` writes `<scan>_percentages_csf.txt`.
  - The other tokens are byte-identical.
  - `PipelineConfig.csf_path` and `Segmentation.tissue` carry it.
  - Existing studies need re-projection for `csf_frac`.
  - `CSF_LABELS` now lives in `segmentation.project`, shared with the SVS
    composition.

### 2026-09-25

#### Changed (⚠️ new fits may carry blanked rows)

- **Spectral-quality gate on fitted spectra, on by default** (`mrsi-recon` regional
  results, `mrsi-svs` results; the GUI's "fitted-spectrum gate").
  - A fitted spectrum with FWHM ≥ max or S/N < min has every value blanked. The row
    stays, with `fwhm_af`/`snr_af` and new `quality_class`, `quality_pass` and
    `quality_note` columns saying why.
  - Thresholds by acquisition class, read from the P-file's series description
    (`rhs_se_desc`, now `MRSIGeometry.series_desc`):
    - cortical: 0.048 ppm / 25
    - subcortical: 0.10 ppm / 8
    - unrecognised descriptions get the subcortical thresholds, with a note.
  - Evidence: in the ACC SVS-vs-MRSI comparison, the two poorest spectra inflated
    GABA 2–3× in both methods.
  - Flags: `--quality-gate {auto,cortical,subcortical,off}`, `--max-fwhm`,
    `--min-snr`. `off` reproduces an ungated run byte for byte.
  - Recorded in the recon manifest as `quality_gate`. The estimator-comparison table
    stays ungated.
  - Existing outputs change only when re-fitted.

#### Added

- **`mrsi-prescribe`: ACC slab prescription at the scanner.**
  - What it does: segments the session's T1 (FastSurfer, about 3 min, cached),
    applies the ACC slab rule, and writes `<scan>_prescription.png` (a midline
    sagittal T1 with the slab to copy onto the localizer, plus the in-slab grid)
    and `<scan>_prescription.json`.
  - The rule: tilt to the ACC long axis +10°, centre 4 mm above the acc
    centroid, grid 5 mm posterior. It was derived on 18 subjects' own
    segmentations: acc N_eff 11.9 → 23.7 on average (worst 1.33×), wm75 1.6×.
  - It is ACC-dedicated: it gives up most superior-frontal coverage.
  - New modules: `segmentation/prescribe.py` (geometry and QC, using the
    pipeline's own lattice and region rules) and `imaging/prescribe_figure.py`.
  - Operator guide: `docs/prescribe.md`.

### 2026-09-24

#### Changed (⚠️ re-baselines MRSI numbers)

- **Defaults: `--ecc-reference smooth` and `--remove-water` (joint HSVD fit) are
  ON** in `mrsi-recon` and the GUI (Recon + fit). `--ecc-reference brick
  --no-remove-water` reproduces earlier runs. The GUI's HSVD box is also checked
  by default, so a GUI single-voxel run gets HSVD too; the `mrsi-svs` CLI default
  is unchanged (off). Recorded in the manifest as before.

#### Added

- **Panel CE everywhere.** `mrsi-recon` now draws panel CE — its own processed
  (ECC'd, water-removed) spectra over the segmentation — next to panel C whenever
  the study has been segmented (`<exam>_figures/<scan>_panelCE.png`); it was only
  ever written by `mrsi-figures`, which the GUI does not run, hence "no CE panel".
  The GUI Figures tab shows it as **Panel CE** (the recon's PNG for the chosen
  fit, else a live render from the P-file) and Export writes it
  (`<exam>_panelCE.png`). `mrsi-figures` keeps a recon-written CE rather than
  overwriting it. One implementation: `imaging.render.render_panel_ce`.
- **Web GUI.** Under each MRSI fit, the study page lists its **regional LCModel
  fit PDFs** (one per region, like the single-voxel PDFs) and a link to the
  regional results table; the single-voxel section lists the **tissue-composition
  CSVs**. A new `/table?path=` view renders any CSV in the output tree.

### 2026-09-23

#### Found: the ±40 Hz "sidebands" in MRSI are made by our ECC, not the gradients

The brick-wall 40 Hz low-pass that isolates residual water for ECC rings at its
edge. The ringing (~0.05 rad at 40 Hz in the reference phase) is applied to every
signal by `exp(-iφ)`, i.e. as phase modulation: symmetric sidebands at ±40 Hz,
~1.5–2 %, around water (5.0 and 4.4 ppm) **and every metabolite**. Evidence
(troy_3t2 8_2, testcsi35 s4/s6/s8, SAGE fixtures):

- present on both scanners at the same amplitude; absent with ECC off;
- the sideband frequency follows the cutoff: 25/40/60/80 Hz → 26/42/63/81 Hz;
- SAGE's own correction has ~0.003 rad at 25–100 Hz against our 0.050.

They are also what HSVD water removal was over-fitting at 4.2–4.4 ppm.

#### Added

- **`--ecc-reference {brick,smooth}`** (`mrsi-recon`; GUI: Recon → "water
  reference"). `smooth` = raised-cosine low-pass (flat to 24 Hz, zero by 60 Hz)
  everywhere; the combined-signal stages (post-zero-fill, acquired grid) use a
  per-voxel smooth phase model φ(t) = a₀ + a₁t + Σ bₖe^(−t/τₖ), τ = 1–100 ms,
  weighted by |W|² over each voxel's reliable stretch, and the **per-coil** stage
  keeps the raw tapered phase (`reference="taper"`). Applying the model per coil
  brought back the high-frequency ripple seen with CSF-nulled residual water
  (troy 8_2 voxel 17,17): a single coil's water is noisy and beats, the model
  misfits coil by coil, and the combination carries the disagreement. With the
  per-coil stage raw, 0 of 315 voxels show it on either troy series (edge voxels
  such as 23,17 also clean). No sidebands; against
  SAGE (zf fixture) <20 ms 0.052 vs 0.056 rad, 20–80 ms 0.22 vs 0.27; fixture
  N_eff 80 vs 68 (of 81). On troy 8_2: N_eff 230 vs 169, wm75 NAA SNR 84 vs 81,
  acc 55 vs 58. On testcsi35 s4: N_eff 81 vs 75, thal 49 vs 47, put 63 vs 63. **Default stays
  `brick`** until the LCModel comparison is in; `brick` reproduces previous
  recons bit-for-bit. Recorded in the manifest as `recon.ecc_reference`.
- **`--water-fit {joint,kept}`** (`mrsi-recon`, `mrsi-svs`). HSVD water
  amplitudes are now fitted jointly with every component (standard HSVD) and the
  kept band is centred on the water's own frequency. The old water-only fit
  (`kept`) projected nearby real signal — NAA 4.38 ppm, the ECC sidebands — onto
  the water and removed it: 4.2–4.4 ppm undershoot of −0.12 to −0.48 × NAA.
  With `joint` the 0.2–4.2 ppm minimum is at noise level (−0.1 to −3.8 σ,
  against −2.2 to −15.5 σ). ⚠️ This changes `--remove-water` output (opt-in, off
  by default); `--water-fit kept` reproduces it. Recorded as
  `recon.remove_water.fit`.

---

## 0.9.3 — 2026-09-16

### GUI: segment once, fit the set, pick which to view

A study can hold several MRSI acquisitions with different ROIs — distinct series,
or two passes of one series (e.g. a default and a modified prescription, both
series 4). The GUI now handles the whole set in one pass:

- **Panel 1 (Anatomy) is the overall segmentation only** — FastSurfer on the T1,
  once, series-independent (`mrsi-segment --segment-only`, new). It no longer
  projects onto a chosen series, so switching MRSI no longer re-runs the
  ~2-minute FastSurfer (its cache was keyed on the series-suffixed scan id).
- **Panel 2 (Recon + fit) fits the full set** — the MRSI acquisitions are a
  checkable list (all ticked by default); a run projects Panel 1's one labelled
  volume onto each acquisition's grid and reconstructs + fits it, keyed to
  `{base}_{ident}` so two passes of one series never collide.
- **Panels 3 (Results) & 4 (Figure 2) gain a "Completed fit" pull-down** listing
  the acquisitions actually fitted, to choose which one's table / panel C to view.

**Bug fix:** the MRSI list is now populated from any source *without staging*
(`io.sources.mrsi_acquisitions`), so an unstaged scanner-export / Flywheel
download lists its MRSI instead of showing nothing ("the UI isn't picking up mrsi
files"). Obliquity is unaffected: FastSurfer already runs on the raw T1 and each
acquisition's tilt is resolved at projection time from its own P-file.

Single-MRSI studies are unchanged — one acquisition runs exactly as before, and no
*MRSI* fitted number moves. Pipeline CLIs are unchanged apart from the additive
`--segment-only` flag.

### GUI: staged-source discovery, output location, and the series list

- **Staged-source discovery.** The anatomy T1 preview and the Figure-2 "Discover
  inputs" step ran on the *raw* directory, so a Flywheel / scanner-export source
  showed "T1 not found" and Figure 2 rendered nothing (the CLIs stage internally,
  so a *run* was fine). Now the anatomy T1 preview reports "found after staging"
  for a stageable source; Figure 2 stages first (`resolve_data_dir`) before
  discovering, finds the exam / T1 / P-file and renders A/C/D/E, and its exam number
  auto-fills on Browse (from the source header/zip names). Its A/D box and panel C
  follow the **selected completed fit's** acquisition (`_selected_pfile` by ident),
  and page 4 now finds a panel C left by an earlier session (resolved from the
  output root by exam), not only one produced this session.
- **Output location.** A defaulted run and the GUI exports now go to a single fixed
  `~/Desktop/GUI_output`, not a data-dir-relative `GUI_out` sibling (which landed
  *inside* a deep Flywheel `spectrowips` tree and varied by depth). One directory,
  keyed by scan id, keeps every study's output together and syncable (e.g. to a
  server).
- **"Series to fit" list.** The recon list is re-labelled "Series to fit" and now
  excludes single-voxel series on Flywheel sources too (by the CNI acquisition
  label — `MRSI …` kept, `SV …` dropped — since a Flywheel P-file header can't be
  read without extracting; standard/scanner sources already filtered by header).
  A CNI exam with 15 spectroscopy series now lists only its 3 MRSI.
- **No stale state across studies.** Because the output root is now shared, the
  Results and Figure-2 "completed fit" pickers are restricted to the study on
  screen (`completed_fits(base=…)`), not every study ever fitted there; when the
  base names no CSV (after a multi-run) the first real fit is auto-opened. Figure 2
  resets its exam / figures / selection whenever the study directory changes and
  re-resolves the exam for any source (so a study switch no longer left the old
  exam → "T1 not found"). A handed-over CSV from another study is dropped.

### ⚠️ SVS water-referenced concentrations re-calibrated (0.9.2 numbers move)

The absolute (water-scaled) SVS concentrations added in 0.9.2 read ~1.5× low. Two
changes, matching cpb-mrs's convention on the shared 37 °C sLASER basis:
- **`ATTH2O = 1`** — the acquired water reference is taken at face value rather than
  corrected back to a fully-relaxed signal. Applying an explicit water-relaxation
  attenuation double-counted what cpb's calibrated `WCONC` already holds.
- **metabolite correction is now T2-only** (`e^{-TE/T2}`, no T1-saturation term) —
  required for consistency with the uncorrected water; correcting metabolite T1
  against an uncorrected water over-boosted tNAA. At TE 30 ms this term is small.

The per-voxel CSF exclusion (`÷(1−f_csf)`) and the per-metabolite `conc_mM_af`
column are unchanged. On the troy CSF-null SVS this moves NAA/tCr/Glu/mI into normal
range (tNAA ~12, tCr ~8, Glu ~7, mI ~8 mM). MRSI concentrations are unaffected —
they remain institutional units (tCr ratios), not mM.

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
