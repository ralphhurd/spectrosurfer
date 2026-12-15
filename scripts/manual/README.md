# Building the SpectroSurfer manual

These scripts regenerate the user manual (`SpectroSurfer_Manual_<date>.docx`) and
the SVS anchor schematic from real outputs. Everything they write goes to a work
folder **outside the repo**, `~/Desktop/manual_build` by default (set
`MANUAL_WORK` to change it). The screenshots and panels show subject brains, so
none of it may be committed. `.gitignore` already blocks `*.png`, `*.docx` and
`*.pdf`.

**Only testcsi volunteer sessions may appear** (RH, 2026-12-04: all of them have
full permission; until then only V2–V8). `_common.PERMITTED` lists every
`testcsi<N>` study under the data root, with its exam number. The examples are
testcsi35 (V4) and testcsi39 (V5).
The simulated study `sim_cortical` (`_common.SIMS`, synthetic, no subject) is the
example for the reference comparison and the simulated-studies section; its
outputs must carry the ideal-sim-truth reference (`mrsi-reference --scan
sim_cortical --truth`).

## Inputs

- `~/Desktop/MRS_data/cni/spectrowips/<study>`: raw studies, read only.
- `~/Desktop/GUI_output`: fitted outputs, read only. testcsi35 and testcsi39
  must have been segmented and fitted, with their SVS and megre outputs.
- The Word template: RH's draft `~/Desktop/MRSI_Pipeline_Manual_10012026reh.docx`
  (set `MANUAL_TEMPLATE` to use another). Only its styles, numbering and page
  setup are used; its text is discarded. That draft is gone; the 11-11 manual was
  built with `MANUAL_TEMPLATE` set to a copy of the previous manual.
- **Before rebuilding, diff the previous manual's text against a build of this
  script**: RH edits the delivered .docx (11-11: spelling, removed "What's new"),
  and those edits must go into `build_manual.py` first.

## Steps

Run from the repo root.

```bash
cd scripts/manual
```

1. Build the permitted-only roots. The data root is symlinks; the output root is
   APFS clones (`cp -c`), so no extra space and no write can reach GUI_output.
   ```bash
   uv run python make_roots.py
   ```
   Then fit testcsi35 series 8 in the Scratch workspace (`~/Desktop/manual_build/private`),
   with water-centred ECC, and compare it with the common fit: the example for
   sections 11.9 and 11.10 (about 5 minutes).
   ```bash
   uv run --extra imaging python scratch_fit.py
   ```
   Then the manual-ROI example (section 5.4): a demonstration ROI drawn on testcsi35's
   T1 and series 8 fitted with it, into its own root `~/Desktop/manual_build/roi_out`
   (about 3 minutes).
   ```bash
   uv run --extra imaging python roi_example.py
   ```
2. Serve those roots, with the private root so every page has the workspaces, in a
   second terminal, and leave it running for step 3.
   ```bash
   uv run --extra web mrsi-web --data-root ~/Desktop/manual_build/data --output-root ~/Desktop/manual_build/out --private-root ~/Desktop/manual_build/private --port 8902
   ```
   and the ROI example in a third (`MANUAL_WEB_ROI` overrides its address):
   ```bash
   uv run --extra web mrsi-web --data-root ~/Desktop/manual_build/data --output-root ~/Desktop/manual_build/roi_out --private-root ~/Desktop/manual_build/private --port 8903
   ```
3. Take the browser screenshots. Needs Playwright and an installed Chrome.
   ```bash
   uv run --with playwright python shoot_web.py
   ```
4. Take the desktop-app screenshots. Its window never takes keyboard focus, so
   you can keep typing elsewhere.
   ```bash
   uv run --extra gui --extra imaging python shoot_gui.py
   ```
5. Render the figure panels.
   ```bash
   uv run --extra gui --extra imaging python render_panels.py
   ```
6. Draw the SVS anchor schematic: the PNG for the manual and an editable PPTX.
   ```bash
   uv run --extra imaging python anchor_schematic.py
   ```
   ```bash
   uv run --extra imaging --with python-pptx python anchor_assemble.py
   ```
7. Write testcsi35's MRSinMRS document from its saved builder choices and render
   its first page (section 12.6). Word must be installed.
   ```bash
   uv run --with pymupdf python render_mrsinmrs.py
   ```
8. Build the manual.
   ```bash
   uv run --extra imaging --with python-docx python build_manual.py ~/Desktop/manual_build/SpectroSurfer_Manual_<date>.docx
   ```
9. Export the PDF through Microsoft Word, not LibreOffice, which substitutes
   fonts and repaginates. Open the .docx in Word and use **File → Save As → PDF**.

Copy the result to the Desktop as a **new** file. Never overwrite an earlier
manual.

## Files

| File | Does |
|---|---|
| `_common.py` | Paths, the permitted sessions, Qt helpers |
| `make_roots.py` | Permitted-only data and output roots |
| `scratch_fit.py` | The Scratch example: testcsi35_8 refitted, compared with the common fit |
| `roi_example.py` | The manual-ROI example: a demonstration ROI on testcsi35, series 8 fitted with it |
| `shoot_web.py` | Browser (mrsi-web) screenshots |
| `shoot_gui.py` | Desktop-app screenshots |
| `render_panels.py` | Figure panels A–E, C+E, megre |
| `render_mrsinmrs.py` | testcsi35's MRSinMRS document and its first page |
| `anchor_schematic.py` | Anchor panels and numbers (read from the tables) |
| `anchor_assemble.py` | Anchor schematic PNG and PPTX |
| `docbuild.py` | Markdown-ish blocks to python-docx |
| `build_manual.py` | The manual's text and layout |
