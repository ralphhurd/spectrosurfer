# CSF-null water suppression: analysis scripts

Tests whether a water-suppression train that nulls CSF (keeping a GM/WM residual
as the per-sub-voxel ECC phase reference) improves MRSI linewidth, and through
which mechanism. Each session pairs a default-suppression run with a CSF-null
run; every analysis compares the two with ECC on and off.

**troy is not cleared for figures.** Use these numbers for the method; figures
need the planned acquisitions in permitted volunteers. Background and results:
`reports/CSF nulling water suppression prior art.md`, and the 2026-09-23
session note on the ECC reference.

## Sessions (`_common.SESSIONS`)

| Session | Runs | Train |
|---|---|---|
| `troy_9_18` | 8_1 default, 8_2 CSF-null | final train; CSF residual about halved; oblique, ACC in the grid |
| `troy_9_14` | 4_1 default, 4_2 CSF-null | earlier train; CSF residual unchanged, its share halved; axial |

The CSF-null run was acquired second in both, so order is not counterbalanced.
Add a session by adding an entry: study folder, the two P-file stems, a note.

## Steps

Outputs go to `~/Desktop/csf_null_work/<session>/` (set `CSF_NULL_WORK` to change).
Run from this folder; GUI_output is only read (the session's segmentation).

1. Fit both runs with ECC on and off: four fits, about 5–10 minutes.
   ```bash
   uv run --extra imaging python refit.py troy_9_18
   ```
2. Linewidth: per sub-voxel by CSF type, the ECC interaction, the slope against
   CSF fraction, and the regional fits.
   ```bash
   uv run --extra imaging python linewidth.py troy_9_18
   ```
3. Alignment: spread of LCModel's per-voxel frequency shift and phase.
   ```bash
   uv run --extra imaging python alignment.py troy_9_18
   ```
   Name recon variants after the session to compare others (steps 1–3):
   `on` and `off` (the default pair), `kirchner` (`--spatial kirchner`,
   water B0) and `ecc64` (`--spatial kirchner --b0-source ecc`). For example, Kirchner beside the default recon:
   ```bash
   uv run --extra imaging python refit.py troy_9_18 on kirchner
   ```
   ```bash
   uv run --extra imaging python linewidth.py troy_9_18 on kirchner
   ```
   `linewidth.py` prints the `kirchner − on` interaction: how much more the
   CSF-null train helps Kirchner than the default recon. On troy 9/18 it was
   −0.56 ± 0.24 Hz in the ACC.
4. Dose: how much residual water each train left, tissue vs CSF.
   ```bash
   uv run --extra imaging python residual_dose.py troy_9_18
   ```

## Notes

- Statistics use N_eff = N / f² (f = 2 for 16 → 32): zero-filled sub-voxels are
  correlated. Naive SEs are printed beside them for comparison.
- Ventricular CSF is FastSurfer's CSF labels; sulcal CSF is unlabelled voxels
  inside the brain mask. They sum to the `csf` token (checked).
- Regional linewidth also reflects how well sub-voxels are aligned before
  summing, which is why it can change more than per-voxel linewidth does.
