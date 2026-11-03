# NIfTI-MRS in SpectroSurfer

SpectroSurfer reads and writes NIfTI-MRS:
- spec2nii conversions;
- other tools' exports (e.g. Osprey-MRSI);
- its own exports (`mrsi-recon --nifti-mrs`).

Our FIDs are stored **unconjugated**: NAA is at +f, ppm = 4.68 − f/MHz.

## What is read

| File | Command | Notes |
|---|---|---|
| Single voxel (1 × 1 × 1) | `mrsi-svs` | Coil/dynamic combination, ECC and water scaling are our own ([svs.md](svs.md)) |
| MRSI grid, our export | `mrsi-recon --pfile grid.nii.gz` | Geometry exact from `SpectroSurfer_geometry`; no reprocessing |
| MRSI grid, foreign | `mrsi-recon --pfile grid.nii.gz` | Geometry from the affine plus the sidecar; our post-zero-fill ECC applied. 2D, coil-combined, `DIM_DYN` averaged |

## The sidecar: `<stem>.geometry.json`

It sits beside the file and is written by `mrsi-nifti-geometry`. The NIfTI file itself is
never modified.

| Key | For | What |
|---|---|---|
| `acquired_matrix` | grids | The k-space matrix before zero-filling. It sets the interpolation factor, and with it `N_independent` |
| `press_size_mm`, `press_center_ras` | grids | The PRESS box, which sets the analysed block. `--press-cells c0 c1 r0 r1` gives it in file voxels |
| `basis` | grids and single voxels | The LCModel basis made for this file's sequence and TE; relative to the sidecar when it sits beside it |

```bash
mrsi-nifti-geometry grid.nii.gz --acquired-matrix 16 16 --press-cells 4 11 4 11 --basis press_te35.basis
mrsi-nifti-geometry grid.nii.gz      # show what will be used
```

## Which basis

`io/nifti_mrs.resolve_basis` decides, in this order:

1. `--basis` on the command line;
2. the sidecar's `basis`;
3. the default (`$MRSI_BASIS`, else the built-in GE sLASER TE 30 basis), but only when
   the header's sequence and TE fit it:
   - the sequence must be sLASER: `slaser`, `semi-LASER`, or the GE psds `slaser_cni`,
     `probe-sl` and `PROBE-sL3`;
   - the TE must be 30 ± 2 ms;
   - SpectroSurfer's own exports are always fitted with the default;
4. otherwise the file is **refused**, with the reason.

The recon manifest records the basis and where it came from (`lcmodel.basis_source`).

## In the web app

A folder holding NIfTI-MRS files (directly, not in subfolders) is a study with layout
`nifti_mrs`, read in place.
- **Fitting:** each grid is offered under "Fit selected"; single voxels go to "Fit
  single-voxel".
- **Basis:** the study page shows each file's basis, or why none fits.
- **T1:** an `<exam>_*.dicom` T1 series in the folder, or a NIfTI whose name contains
  "t1". With a T1 the study is segmented as usual. Without one there are per-voxel fits
  only and no regions.

## Examples (MRS_data)

Both are built by `scripts/examples/make_nifti_examples.py`. They are data and never in git.

| Folder | What | Expected |
|---|---|---|
| `nifti-mrs sim example` | sim_cortical series 8 as our full-grid export, plus the sim's synthetic T1 DICOM; no subject data | Segments and fits end to end: wm75 NAA/tCr 1.04, ACC 0.97 |
| `nifti-mrs Siemens Osprey example` | Osprey-MRSI's Siemens TE 35 MRSI (PRESS, console recon, RDA → spec2nii), with InstitutionName, PatientSex and PatientWeight removed; sidecar with matrix, block and Osprey's PRESS TE 35 basis converted for LCModel; T2w anatomy, so no segmentation | 49 voxels, median tNAA/tCr 1.48. Refused without the sidecar's basis |
