# Prescribing the ACC slab at the scanner (`mrsi-prescribe`)

For studies that target the **anterior cingulate** (e.g. the ketamine study), a tilted
10 mm slab placed on the ACC collects about **twice** the acc signal of the flat cortical
slab: acc N_eff 11.9 → 23.7, worst subject 1.33×, across 18 subjects. wm75 also rises
about 1.6×, so an acc/wm75 ratio gains on both sides. `mrsi-prescribe` segments the
subject's T1 during the session and draws exactly where that slab goes.

⚠️ **This is an ACC-dedicated slab.** It gives up most of the superior-frontal coverage
(about −78%) and half of the rostral middle frontal coverage that the flat cortical slab
provides. Don't use it for a study that needs those regions.

## At the console

1. **Acquire the T1 first** (the protocol's `T1w 1mm`) and pull its DICOMs to the
   laptop: a folder, or the `.zip` of a scanner or Flywheel export.
2. Run:

   ```bash
   mrsi-prescribe --t1 ~/Desktop/incoming/T1w_1mm --out-dir ~/Desktop/rx --scan-id subj01
   ```

   FastSurfer takes about 3 minutes on the Mac CPU, with progress lines as it goes. The
   segmentation is cached in `--out-dir`, so running it again is instant.
3. Open **`subj01_prescription.png`**:
   - **Left: midline sagittal T1.** The ACC is shaded aqua and the **orange box is the
     slab** to prescribe. Axes are in scanner mm with A/P and S/I letters. Anterior is
     on the left, as on the console; use `--anterior right` if yours differs.
   - **Right: the slab plane**, showing the 15×11 grid. Cells that feed the acc region
     are shaded, which helps place the box R-L and A-P.
   - **Caption:**
     - the tilt from axial
     - the slab centre
     - the two ends of the slab's centre line, marked 1 and 2 on the image
     - the ACC centroid
     - the expected acc and wm75 N_eff against a flat slab at the same centre
4. On the **sagittal localizer**, tilt and move the MRSI slab onto the orange box. To
   check, hover the cursor over points 1 and 2 and the ACC centroid (+); the console
   readout should match the caption.

`subj01_prescription.json` holds the same numbers for the study log.

## Tolerances

| | keeps most of the gain | costs |
|---|---|---|
| **Height** (along the slab normal) | ±2 mm | 4 mm too low: about −20%; 8 mm too low: nothing gained |
| Tilt | ±5° (anything from 0° to +20° off the ACC axis gives at least 1.9×) | |
| Front-to-back | −10 to 0 mm | |

**Height is the one to get right.**

**Shim quality.** When the data are fitted, the pipeline's spectral-quality gate
(on by default; see `docs/svs.md`) blanks any cortical fit with FWHM ≥ 0.048 ppm or
S/N < 25. For the ACC this matters most for GABA: the two poorest spectra in the
derivation set inflated GABA 2–3×. With high-order shimming, cortical acquisitions stay
under it easily. If a pilot's ACC linewidth comes out at 0.048 ppm or more, re-shim
before acquiring.

## Warnings on the image

| Warning | Meaning |
|---|---|
| tilt outside the range seen | The ACC axis came out unusual. Look at the aqua outline: if the ACC isn't where it should be, the segmentation failed; don't use the prescription. |
| acc label size | The segmentation found far more or less ACC than expected (8.8k–13.3k voxels in the derivation set). Check the outline. |
| grid outside the brain > 15% | Lipid risk. Tighten the box or move it inward. |
| box past the T1 edge | The T1 doesn't cover the whole slab. Check positioning. |

## Other inputs

- `--data-dir STUDY`: find the T1 in a study folder of any layout the pipeline reads.
- `--labels …/mri/aparc.DKTatlas+aseg.deep.mgz`: use an existing segmentation. Its
  `orig.mgz` must sit beside it.
- `--template-pfile P12345.7`: take FOV, matrix, zero-fill and PRESS size from an earlier
  P-file of the protocol. The defaults are the protocol's: FOV 160 mm, 16×16 → 32, PRESS
  78×59×10 mm.

## To confirm on first use

The coordinates are scanner RAS (+R, +A, +S), the frame the P-file header and the
FastSurfer volume share. The pipeline's projections already rely on that. What hasn't
been checked is that the **console's cursor readout** uses the same R/L sign. Hover over
the printed ACC centroid on the first scan and confirm it reads the same.

## Where the rule comes from

The slab search was run on 18 subjects' own segmentations
(`GUI_output/cortical22_acc_wm75/slab_search/`, report section "A 10 mm slab plane that
increases acc N_eff"). The rule:
- tilt: the ACC's long axis +10° (anterior end up)
- height: centre 4 mm above the acc centroid
- front-to-back: grid 5 mm posterior

The constants and their provenance are in `src/mrsi_pipeline/segmentation/prescribe.py`.

⚠️ **The search modelled geometry, not B0.** The tilted slab reaches the pregenual ACC,
nearer the frontal sinus. Pilot-scan linewidth before relying on the expected gain for
GABA, which is the most linewidth-sensitive estimate.
