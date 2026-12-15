"""SpectroSurfer manual, first-time-user edition (2026-10-06; updated 2026-10-22 for
the simulated studies, the reference comparison and the defaults since), on RH's
draft styles.

Usage: build_manual.py OUT.docx. Run the other scripts first (README.md).
Examples are testcsi35 (V4) and testcsi39 (V5), two of the seven matched
volunteers with permission for figures.
"""
import json
import sys
from pathlib import Path

import docbuild
from docbuild import bullets, code, h1, h2, image, para, table, runs

from docbuild import new_document
from _common import ANCHOR as A, PANELS as P, PANELS39 as P39, ROOT_OUT, SHOTS as S

LOGO = Path(__file__).resolve().parents[2] / "docs/assets/logo/spectrosurfer_logo.png"
N = json.loads((A / "anchor_numbers.json").read_text())
OUT = Path(sys.argv[1])

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

doc = new_document()

# ---------------------------------------------------------------- cover
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run().add_picture(str(LOGO), width=Inches(4.0))
for text, size, color, bold in (
        ("SpectroSurfer", 24, None, True),
        ("User manual", 14, "444444", False),
        ("Integrates FastSurfer segmentation, optimal spectroscopic reconstruction, "
         "bias-reduced LCModel fitting and spectroscopy-centric multiparametric analysis.",
         11, "444444", False),
        ("Version 0.12.1 · December 2026", 10, "777777", False)):
    q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = q.add_run(text); r.font.size = Pt(size); r.bold = bold
    if color:
        r.font.color.rgb = RGBColor.from_string(color)

# ---------------------------------------------------------------- 1
h1(doc, "1. Overview", page_break=True)
para(doc, "SpectroSurfer reconstructs and analyzes MR studies that contain spectroscopy: "
     "single-voxel spectra (SVS), MRSI grids, or both. Besides the raw spectra, a study "
     "should contain a **T1** at 1 mm isotropic or better (for segmentation) and, "
     "ideally, a high-resolution **B0 phase map**. Other quantitative scans in the study "
     "(the multi-echo GRE, for R2*, QSM and SWI) are measured inside every voxel and "
     "region as well.")
para(doc, "The desktop application has four tabs; in the order a study moves through them:")
bullets(doc, [
    "**1 · Anatomy** — FastSurfer segmentation of the T1, once per study.",
    "**2 · Recon + fit** — reconstructs every MRSI and single-voxel acquisition and "
    "fits it with LCModel, using bias-reduced control parameters. The segmentation is "
    "projected onto each grid and voxel here, so every spectrum carries its tissue "
    "content. Single voxels with a water reference get water-referenced (mM) "
    "concentrations; cortical MRSI gets estimated mM from them (section 9).",
    "**3 · Results** — per-ROI, tissue-weighted metabolite ratios from the MRSI fits.",
    "**4 · Figures** — the figure panels: A (localizers), B (B0 phase map), C (sub-voxel "
    "spectra), D (voxel grid), E (segmentation under the grid) and CE (spectra over the "
    "segmentation).",
])
para(doc, "The **Browse results** button (top right of every tab) opens the same output in a "
     "web browser: every study, its tables, fit PDFs and figures, with downloads. The "
     "browser is also how you work on the group's server, cnivoxel (sections 4 and 11).")
para(doc, "The **Workspace** selector beside the version chooses where the app reads and "
     "writes: **Common** (the shared studies and agreed results), **Scratch** (experiments on "
     "the shared studies, kept apart) or **Private** (your own data). Section 11.9 describes "
     "them.")
para(doc, "This manual describes **SpectroSurfer 0.12.1** (archived on Zenodo, "
     "doi:10.5281/zenodo.25248076; all versions: doi:10.5281/zenodo.25107172). Every result "
     "records the `pipeline_version` that made it, and `docs/changelog.md` lists what changed "
     "between versions.")
image(doc, S / "gui_recon.png", 6.0,
      "The SpectroSurfer window: brand header with Browse results, the four tabs, and the "
      "version at the right of the tab bar.")

# ---------------------------------------------------------------- 2
h1(doc, "2. Loading studies")
para(doc, "Put each study in its own folder under a data root, `~/Desktop/MRS_data` by "
     "default. The folder can be any of these, exactly as it arrives:")
bullets(doc, [
    "**A Flywheel download** — `<subject>/<exam>/<acquisition>/*.zip`, zipped DICOM and "
    "zipped P-files. Nothing needs unpacking: the software stages it on its own.",
    "**A scanner export** — raw `P#####.7` files beside numbered DICOM folders.",
    "**A standard layout** — `<exam>_<series>_<n>_pfile.7/` and `<exam>_<series>_<n>.dicom/` "
    "folders.",
    "**A Siemens single-voxel session** — MRS DICOM plus the session's T1 (Appendix A5).",
    "**A NIfTI-MRS folder** — single voxels and MRSI grids as NIfTI-MRS files (`.nii.gz`), "
    "with the T1 as a DICOM series or a NIfTI whose name contains `t1` (Appendix A8).",
    "**A folder of studies** — e.g. `mrsi_sims/`, which holds the simulated studies beside "
    "their truth: each study inside it is found on its own (section 15).",
])
para(doc, "**Outside the data root.** A study can also be run straight from any folder, a "
     "download on the Desktop for example: choose it as the data directory. Its results go to "
     "the output root as usual. The single-voxel run records the folder in "
     "`<scan>_svs_manifest.json`, so the browser and the MRSinMRS checklist (section 12) "
     "still find its figures and scan headers.")
para(doc, "**Prescription screenshots.** Images left directly in the study folder (`.jpg`, "
     "`.png`, `.tif`), such as screenshots of the scanner's prescription, are shown on the "
     "study page (section 11.3).")
para(doc, "The study folder is **read-only** to SpectroSurfer: nothing is written into it, "
     "so it can sit on archive storage. Everything the software derives goes to one "
     "**output root**, `~/Desktop/GUI_output` by default (set on the Recon + fit tab). "
     "Every study shares it, keyed by scan id, and a run can be discarded by deleting "
     "its files.")
para(doc, "The **scan id** names everything a study writes. It is the study folder's "
     "subject name (e.g. `testcsi35`); each MRSI acquisition adds its series "
     "(`testcsi35_8` is series 8). The figures go to a folder named for the **exam "
     "number** (`25838_figures/`). Appendix A4 lists every file.")

# ---------------------------------------------------------------- 3
h1(doc, "3. Running on your own computer")
para(doc, "Install once (Appendix A6 covers prerequisites), then launch from the project "
     "folder:")
code(doc, """
cd ~/Desktop/mrsi-lcmodel-pipeline
uv run --extra gui --extra imaging --extra web python -m mrsi_pipeline.ui.app
""")
para(doc, "Choose the study folder on any tab; the others follow, and fill in the scan id "
     "and exam number. Then work left to right: **Anatomy → Recon + fit → Results → "
     "Figures**. The `web` extra is what makes **Browse results** work.")

# ---------------------------------------------------------------- 4
h1(doc, "4. Running remotely")
para(doc, "On a server, the same pipeline runs from the browser, with nothing installed on "
     "your own computer. The group's server is **cnivoxel** (`cnivoxel.stanford.edu`), a "
     "workstation with a GPU, shared by several people. Each person has their own copy of "
     "the web app, run as them: ask the CNI admins for a cnivoxel login and to be added to "
     "SpectroSurfer (the group `mrs`). Then, on the Stanford VPN, keep this tunnel open "
     "and browse http://localhost:8888/:")
code(doc, """
ssh -N -L 8888:/home/<login>/.spectrosurfer/web.sock \\
    <login>@cnivoxel.stanford.edu
""")
para(doc, "The tunnel reaches a private socket that only you can open; the app has no "
     "login of its own. On cnivoxel every page offers the three workspaces (section 11.9): "
     "experiment in **Scratch**, and promote a result to **Common** when it should become "
     "the agreed fit. Section 11 describes every page, and how to segment and fit from the "
     "browser.")
para(doc, "svid3, the older server, runs a single shared copy: "
     "`ssh -N -L 8888:localhost:8888 svid3`, then the same address.")

# ---------------------------------------------------------------- 5
h1(doc, "5. Anatomy", page_break=True)
para(doc, "**Anatomy comes first.** This tab turns the T1 into the study's one labeled "
     "volume with FastSurfer. Every MRSI grid and single voxel in the study uses that "
     "one volume; projecting it onto each acquisition's grid happens inside the Recon + "
     "fit run.")
image(doc, S / "gui_anatomy.png", 6.0,
      "Anatomy tab on testcsi35. The T1 series is found in the study; the labeled volume "
      "is cached under the output root, so a re-run only re-projects.")
h2(doc, "5.1 Two stages")
bullets(doc, [
    "**Segmentation (T1 → labeled volume), this tab.** FastSurfer, a neural network. "
    "It takes a few minutes on CPU and is cached in `<scan>_seg/` under the output root, "
    "so it runs once per study.",
    "**Projection (labeled volume → tissue fractions), in Recon + fit.** Fixed "
    "arithmetic on known geometry, in seconds. Each sub-voxel or voxel is sampled on a "
    "1 mm lattice over its full 3-D extent, so a fraction is a volume fraction, not a "
    "center-point label.",
])
h2(doc, "5.2 Controls")
bullets(doc, [
    "**Labelled volume** — leave empty in the normal case. A file here skips "
    "segmentation and uses that volume (e.g. to match another site's segmentation).",
    "**FastSurfer** — where FastSurfer is installed. Empty uses `$FASTSURFER_HOME`, "
    "else `~/Desktop/FastSurfer`.",
    "**Device** — cpu, or cuda on a machine that has one. Apple GPUs are not supported "
    "by FastSurfer; a 1 mm T1 takes about two minutes on CPU.",
    "**Threads** — blank uses FastSurfer's default.",
    "**Re-run even if a labeled volume is cached** — forces FastSurfer to run again.",
])
h2(doc, "5.3 Reference image")
para(doc, "**Reference image (display and drawing)** picks the series the figures show and the "
     "ROIs are drawn on: a T2, a FLAIR or a post-contrast T1 from the same exam, listed by its "
     "own series description. The default is the T1. **FastSurfer still runs on the T1**; the "
     "reference changes what is shown, not the segmentation.")
bullets(doc, [
    "**Alignment** is by scanner coordinates, with no registration, so the series must come "
    "from the same exam: a series with a different frame of reference (another session) is "
    "refused. Motion between the two series is not corrected.",
    "The choice is saved in `<scan>_seg/reference.json` and used by the Figures tab, "
    "`mrsi-figures` (`--reference-series`) and panel E. A non-T1 reference gets a percentile "
    "window (1–99.5 %) inside the brain.",
])
h2(doc, "5.4 Manual ROIs (Draw ROI)")
para(doc, "**Draw ROI…** opens a drawing window on the reference image for up to **three named "
     "ROIs**, a lesion and its edema for example. Each ROI becomes its own region, "
     "`roi_<name>`, with its own tissue-fraction file and its own regional fit, so it appears "
     "in the Results, the regional tables and on the browser's study and regional pages "
     "like any FastSurfer region.")
image(doc, S / "gui_roi_editor.png", 6.0,
      "The Draw ROI window on testcsi35 (a healthy volunteer: the two nested ROIs are a "
      "demonstration, not a lesion), at slice 5 of the 10 T1 slices that cut the series 8 "
      "MRSI box, with the box contour. The FastSurfer outlines can be switched on once the "
      "study's segmentation is in the same output root.")
bullets(doc, [
    "**Names** — lower-case letters, digits and `_` (up to 24). Renaming or erasing an ROI "
    "removes its old region files at the next fit.",
    "**Tools** — brush (with a radius), eraser and polygon fill on the current slice, Undo, "
    "and Clear ROI. The view switches between axial, coronal and sagittal.",
    "**Slices** — the slider and the mouse wheel move through the volume; **◀ ▶** (or the arrow "
    "keys) step one slice. The readout says where you are in the MRSI box (**MRSI box slice "
    "k / N**), and **Go to box** jumps to the first slice of the chosen series' box.",
    "**Import NIfTI…** — a mask drawn elsewhere (ITK-SNAP, 3D Slicer). A dialog maps its "
    "values to the three ROIs; BraTS values (1 necrotic, 2 edema, 3 or 4 enhancing) are "
    "pre-filled and can supply the names.",
    "**Water content** — unset (0) by default: the single-voxel water scaling then uses the "
    "FastSurfer tissue underneath the ROI. Give a value (0–1) only to treat the ROI as its "
    "own water class.",
    "**Save** writes `<scan>_seg/manual_roi.nii.gz` (in the reference series' own grid) and "
    "`manual_roi.json`. The ROI overrides the FastSurfer labels underneath it, so the tissue "
    "fractions still add to one. Re-run the fit (Recon + fit) to project and fit the ROIs.",
])
para(doc, "**No tCr-anchored mM for ROI regions.** The estimated mM of section 9 assume normal "
     "tCr, which a lesion need not have, so an ROI region reports ratios to tCr (and "
     "water-scaled mM where a single voxel has a water reference) with the anchor column "
     "saying why.")
image(doc, S / "web_regional_roi.png", 6.0,
      "The browser's regional page for testcsi35_8 after the fit: the two ROIs are fitted "
      "and listed beside the FastSurfer regions.")

# ---------------------------------------------------------------- 6
h1(doc, "6. Recon + fit", page_break=True)
para(doc, "This tab turns raw MRSI (a GE P-file) into LCModel fits: coil combination, "
     "k-space filtering, zero-fill to a 32 × 32 grid, eddy-current correction and "
     "residual-water removal, then one fit per sub-voxel plus regional "
     "(average-then-fit) spectra. The **Single voxels** button does the same for every "
     "single-voxel series (SVS and SPF) in the study. Both run the same code as the "
     "command-line tools `mrsi-recon` and `mrsi-svs`. **Reference…** compares the "
     "study's regional mM with a reference (section 14).")
image(doc, S / "gui_recon.png", 6.0,
      "Recon + fit on testcsi35: a Flywheel download with 15 P-files, three of them MRSI "
      "(series 4, 6 and 8) under Series to fit; the other 12 are single voxels.")
h2(doc, "6.1 Inputs")
bullets(doc, [
    "**Data directory** — the study folder. The line beneath says what was recognized: "
    "layout, subject, exam and number of P-files.",
    "**Scan id** — filled in from the study; a value you type is kept.",
    "**Output root** — shared by all four tabs.",
    "**Series to fit** — every MRSI acquisition in the study, ticked. Single voxels are "
    "never listed here (they are told apart by the P-file header's 1 × 1 matrix); "
    "they run from the **Single voxels** button. The row is hidden for a study with one "
    "MRSI.",
    "**Basis** — the LCModel basis set, from the folder of the default one; the standard set "
    "is the default (section 6.8).",
])
h2(doc, "6.2 Defaults, and why")
table(doc, [
    ["setting", "default", "why"],
    ["Fermi k-space filter", "on, 75 % / 40 %", "the SNR-versus-blur trade: point-spread "
     "FWHM 1.47 acquired voxels against 1.19 unfiltered"],
    ["ECC per coil, inside the combination", "off (since 18 Oct)", "the multi-coil "
     "simulations found no true gain from it, and the ground-truth and synthetic tests "
     "ran without it; tick the box to reproduce runs from September to 18 October"],
    ["Eddy-current correction after zero-filling", "on", "a noise correction: neighboring "
     "sub-voxels share noise after zero-fill, and the per-voxel phase breaks that "
     "correlation (adjacent-voxel correlation 0.76 → 0.29)"],
    ["Water reference", "smooth (taper + phase model)", "a raised-cosine low-pass and a "
     "smooth per-voxel phase model; it adds no sidebands"],
    ["Remove residual water (HSVD)", "off (since 13 Oct)", "on noisy data it takes a broad "
     "negative tail with the water (−4 to −9 % of the NAA peak near 4.1–4.3 ppm); with it "
     "off, GABA bias fell about 40 % in simulation and GABA test-retest SD fell"],
    ["ECC on the acquired grid", "off", "measured inert, and slightly harmful"],
    ["Prewhitened coil combination", "off", "it pre-empts the ECC gain rather than adding "
     "to it (effective N 8.3 against 10.2)"],
    ["Reject lipid-dominated water", "off", "helps only where lipid is truly out of band; "
     "hurts where it is inside the voxel"],
    ["Reuse fits already on disk", "off", "a reused fit carries the settings it was made "
     "with; turn on only to resume an interrupted run"],
    ["Extra GABA fit without MM/lipid basis", "off", "an extra estimate, reported beside "
     "the default (section 6.7)"],
    ["LCModel metabolite soft constraints (ratio priors)", "off (since 0.11.7, 11 Dec)",
     "with them on, GSH followed Gln through the GSH/(Gln+GSH) prior in simulation; off, "
     "test-retest SD was unchanged except Gln (1.15×) and Glx (1.08×). The Lip/MM and "
     "−CrCH2 priors stay on"],
], widths=[1.9, 1.3, 3.3])
para(doc, "Every setting that produced a result is written to "
     "`<scan>_recon_manifest.json`, with the software version, so any number or figure "
     "can be traced back to the run that made it.")
h2(doc, "6.3 LCModel control parameters")
para(doc, "SNR-dependent bias is limited by the LCModel control parameters (Table S2 of "
     "MRM 95:1896). They are the same for MRSI and single voxels and are written into "
     "each fit's `.CONTROL` file:")
table(doc, [
    ["parameter", "value", "effect"],
    ["PPMST / PPMEND", "4.3 / 0.1 ppm", "fit range"],
    ["DKNTMN", "0.02", "minimum spline-knot spacing: limits baseline flexibility"],
    ["SDDEGZ / SDDEGP", "3° / 3°", "priors on zero- and first-order phase"],
    ["CHSDSH / ALSDSH", "Cre, PCr: 0.001", "holds the Cre and PCr shifts together"],
    ["NCOMBI", "9 sums", "NAA+NAAG, Cre+PCr, GPC+Pch, Glu+Gln, Gly+MYO and the lipid/MM "
     "sums (plus GSH+GSSG with a basis that has both)"],
    ["NNORAT / NORATO", "7 metabolites", "switches off LCModel's metabolite ratio priors; "
     "the Lip/MM and −CrCH2 priors are kept"],
    ["HZPPPM", "the acquisition's own", "read from the P-file, not the basis"],
    ["FCALIB", "1, or the anchor factor", "scales the reported Conc. only (section 9)"],
], widths=[1.6, 1.6, 3.3])
para(doc, "Total choline is declared as **GPC+Pch** because LCModel's built-in "
     "combination is spelled GPC+PCh and does not resolve against this basis.")
h2(doc, "6.4 Fitted-spectrum quality gate")
para(doc, "Every regional and single-voxel fit is checked for linewidth and S/N against "
     "its acquisition class, read from the series description:")
table(doc, [
    ["class", "flagged when"],
    ["cortical", "FWHM ≥ 0.048 ppm or S/N < 25"],
    ["subcortical", "FWHM ≥ 0.10 ppm or S/N < 8"],
    ["unrecognized", "subcortical limits, with a note"],
], widths=[1.6, 4.0])
para(doc, "A flagged fit **keeps all its values**. The `quality_class`, `quality_pass` and "
     "`quality_note` columns say why, and the browser shades the row amber.")
h2(doc, "6.5 When LCModel declines a sub-voxel")
para(doc, "Occasionally LCModel abandons one sub-voxel's fit and says so in its "
     "diagnostics. The sub-voxel is written as a **blank row**, never omitted, because "
     "rows are matched to anatomy by position. It fails the gates like any other "
     "excluded voxel and appears in `<scan>_voxel_gates.csv` with `passed=False`.")
h2(doc, "6.6 From the browser")
para(doc, "Segmentation and fitting can also be started from the browser (section 11.4), "
     "with the defaults above.")
h2(doc, "6.7 Optional: GABA without the MM/lipid basis")
para(doc, "**Extra GABA fit without MM/lipid basis** (`mrsi-recon --gaba-fit nomm`) refits "
     "every region with LCModel's simulated macromolecule and lipid terms left out and "
     "reports that fit's **GABA only**, beside the default, in `gaba_nomm_ratio`, "
     "`gaba_nomm_crlb` and `gaba_nomm_mM_est` on the GABA rows. The fits are "
     "`<scan>_regions/<scan>_<region>_nomm.*`, and anchoring scales their PDFs too.")
para(doc, "Against ground truth it cut the GABA overestimate by 60–70 %, and in vivo it "
     "improved ACC GABA test-retest (within-subject SD 0.029 → 0.018 as a ratio to tCr, "
     "V2–V8). It made Glu and Gln worse in gray matter, so it is an extra estimate for "
     "GABA studies, not a replacement for the default fit.")
h2(doc, "6.8 Basis sets")
para(doc, "The basis decides which metabolites are fitted; nothing is omitted behind the "
     "scenes. Three sets for the sLASER TE 30 acquisition sit side by side, and the **Basis** "
     "pull-down offers every `.basis` file in the default basis's folder:")
table(doc, [
    ["basis", "contents", "use"],
    ["slaser_30ms_37c_std (default)", "the measured 37 °C phantom set, without GSSG",
     "every study"],
    ["slaser_30ms_37c_GSSG", "the same set plus GSSG", "glutathione studies: reports GSH, "
     "GSSG and GSH+GSSG"],
    ["slaser_30ms_37c_2HG", "the standard set plus a simulated 2HG, broadened to match the "
     "measured entries", "IDH-mutant glioma (2-hydroxyglutarate)"],
], widths=[2.0, 2.4, 2.1])
para(doc, "GSSG is out of the standard set because, with GSH in the basis, it gave GSH an "
     "unconstrained escape route (fitted at 0.012–0.024 of tCr in vivo with a within-subject "
     "CV of 130–180 %). Dropping it from the basis gives results identical to omitting it from "
     "the fit, so fits made before 0.12.0 stay valid.")
para(doc, "**Reading 2HG.** In simulation (ACC and white matter, 0–5 mM, healthy and "
     "glioma-like spectra, with and without tumor lipid/MM) 2HG is linear (slope 0.91–1.00), but "
     "at low S/N the whole line shifts up: about +1.5 mM at S/N 20 in white matter, "
     "about +0.5 mM or less at S/N 40 and above. Read 2HG only with its %SD (≤ 30 % gave no false "
     "positives at 0 mM); 2–3 mM needs regional or single-voxel S/N of about 40, not a single "
     "MRSI sub-voxel. Tumor lipid at 1.3 ppm can double LCModel's reported S/N without making "
     "2HG any easier to measure, so judge it by its own %SD, not by the S/N.")

# ---------------------------------------------------------------- 7
h1(doc, "7. Results — per-ROI metabolite ratios", page_break=True)
para(doc, "Choose the study; when it has several MRSI fits, the **Completed fit** "
     "pull-down picks one. Choose a metabolite set and the gates, then **Run**. The "
     "LCModel table and the tissue files are found in the output root.")
image(doc, S / "gui39_results.png", 6.0,
      "Results on testcsi39_8 (cortical MRSI, 16 × 16): 5 metabolites × 6 structures (it "
      "was fitted before Gly+MYO joined the Core set); "
      "the interpolation factor (2) is read from the P-file, so n_independent = "
      "effective_voxels / 4.")
h2(doc, "7.1 Metabolite set")
bullets(doc, [
    "**Core** — NAA, Gln, Glu, GPC+Pch, MYO and Gly+MYO, as ratios to Cre+PCr.",
    "**Alt** — your own comma-separated list, case-insensitive (e.g. `Lac, NAA+NAAG`). "
    "A name that is not in the table is an error, not a silent omission.",
    "**All** — every metabolite in the table except the Cre+PCr denominator.",
])
para(doc, "Choline is reported as the sum GPC+Pch, and glutamate as Glu rather than Glx: "
     "PCho fits to zero in these spectra, so the sum only re-absorbs leakage, whereas "
     "Gln is poorly determined and would add its own error to a Glx sum.")
para(doc, "**Use Gly+MYO for myo-inositol.** Glycine sits under the MYO singlet at 3.55 ppm "
     "and takes MYO's signal as S/N falls and lines broaden: in the six-condition "
     "simulation fitted Gly rose up to three times its truth while MYO fell up to 20 %, and in "
     "white matter, with no glycine in the truth, Gly appeared anyway. The sum held within "
     "6–8 % of the truth with a smaller SD. A study fitted before 17 October has no "
     "Gly+MYO row until it is refitted.")
h2(doc, "7.2 Gates (defaults shown)")
bullets(doc, [
    "**tissue% > 0.1** — a sub-voxel counts toward a structure when its fraction exceeds "
    "this; the fraction is also its weight.",
    "**metab %SD — off.** Gating on the metabolite under study selects on its own fit "
    "error and biases the mean the same way. LCModel's 999 (undefined fit) still fails.",
    "**Cre+PCr %SD < 10** — the denominator's precision, independent of the metabolite.",
    "**gm/(gm+wm) gate** — an optional gray-matter restriction (> 0.5 when enabled).",
    "**fitted-spectrum gate** — Auto (from the acquisition), Cortical, Subcortical or Off "
    "(section 6.4).",
    "**interp factor** — read from the P-file (zero-fill ÷ acquired matrix); set it only "
    "for a study without one.",
])
para(doc, "**wm75** is a high-purity white-matter reference: sub-voxels more than 75 % white "
     "matter, reported beside the partial-volume wm. Comparisons are strict, so a value "
     "exactly on a threshold is excluded. **Load config / Save config** use the same TOML "
     "as the command line's `--config`.")
h2(doc, "7.3 The results table")
bullets(doc, [
    "**weighted_mean / weighted_sd / weighted_se** — tissue-weighted mean, SD and "
    "standard error of the ratio. The SE uses the number of independent samples (below).",
    "**n_voxels / effective_voxels** — sub-voxels passing all gates, and the sum of their "
    "tissue weights.",
    "**n_in_structure / n_excluded_quality** — sub-voxels above the tissue threshold, and "
    "how many of them the quality gates removed. This is the reliability flag.",
    "**n_independent** — effective_voxels ÷ f², with f the interpolation factor.",
    "**fwhm_ppm, snr, snr_roi_effective** — linewidth and S/N over the same sub-voxels; "
    "the last is the S/N of the ROI average.",
])
para(doc, "**Sub-voxels are not independent.** The grid is zero-filled (16 × 16 → 32 × 32), "
     "so neighbors share signal and noise. A 3 × 3 block of a 2×-interpolated grid holds "
     "only about 2.25 independent samples, so averaging it raises S/N by about 1.5×, not "
     "the 3× a naïve √9 suggests. Every SE and S/N here uses the independent count.")
para(doc, "The **Sub-voxel gates** tab lists, for every sub-voxel, which gate it passed or "
     "failed. **Export…** saves the table.")
h2(doc, "7.4 Regional fits")
para(doc, "Beside the per-sub-voxel table, every region is also fitted as one averaged "
     "spectrum (`<scan>_regional_results.csv`, Core metabolites; "
     "`<scan>_regional_results_all.csv`, every metabolite). Each row carries the region's "
     "tissue mix (`gm_frac`, `wm_frac`, `csf_frac`), weighted exactly as the spectra were "
     "combined, and the quality columns. Cortical scans also carry estimated mM "
     "(section 9). Manual ROIs (section 5.4) are fitted the same way, as `roi_<name>` rows.")

# ---------------------------------------------------------------- 8
h1(doc, "8. Single-voxel spectroscopy (SVS)", page_break=True)
para(doc, "Single voxels arrive in the same study as the MRSI and share its sequence, TE "
     "and basis, so they belong to the same pipeline: one study, one segmentation, one "
     "output root. Click **Single voxels** on the Recon + fit tab, or run:")
code(doc, """
uv run mrsi-svs --data-dir ~/Desktop/MRS_data/cni/spectrowips/testcsi35 \\
    --out-dir ~/Desktop/GUI_output
""")
para(doc, "Voxels are recognized by the P-file's 1 × 1 acquisition matrix, not by name. "
     "testcsi35 has 12: ACC, PCC, left and right DLPFC, basal ganglia, insula and "
     "thalamus.")
h2(doc, "8.1 SPF (sensitive point filtered) acquisitions")
para(doc, "An SPF or SIAM acquisition looks like MRSI (it is phase encoded, typically "
     "8 × 8) but its PRESS box is smaller than one acquired voxel. The software "
     "recognizes this from the geometry and fits it as a single voxel, labeled "
     "`spf<series>`. Its reconstruction is short (coil combination, averaging, ECC, "
     "transform; no Fermi filter, no zero-fill), and with no unsuppressed water "
     "reference its eddy-current correction comes from residual water.")
h2(doc, "8.2 What the reconstruction does")
bullets(doc, [
    "**Coil combination from the water reference** — each channel's phase and weight come "
    "from the unsuppressed water, about 40× larger than the metabolite signal.",
    "**Eddy-current correction referenced coherently** — the phase is taken from the "
    "acquired water and the same phase is applied to the metabolite and water frames.",
    "**Pure water subtraction (PWS)** — the reference minus the suppressed spectrum is "
    "water only (the metabolites cancel), so subtracting a scaled copy removes the water "
    "line and the baseline artefacts that scale with it. The scale is complex, fitted "
    "over 55 Hz around the water line; by default the residual is removed completely.",
])
h2(doc, "8.3 Where the voxel is, and what is in it")
para(doc, "Each voxel gets the same tissue projection as an MRSI sub-voxel — same lattice, "
     "same labels — so the two are directly comparable. Two figures show it:")
image(doc, P / "svs11_box.png", 4.4, "testcsi35 series 11 (right basal ganglia): the box on "
      "the T1, in its three planes.")
image(doc, P / "svs11_seg.png", 4.4, "The same box on the segmentation: 27 % putamen, 19 % "
      "caudate, 10 % pallidum, 1 % CSF.")
h2(doc, "8.4 The composition file")
para(doc, "Every voxel gets `<scan>_svs<N>_composition.csv`. It is what makes a set of "
     "single-voxel scans analyzable across subjects: the fractions can be used as "
     "covariates, to weight group means, or to exclude voxels.")
table(doc, [
    ["region", "fraction", "meaning"],
    ["gm", "0.618", "all gray matter, subcortical included"],
    ["wm", "0.372", "white matter"],
    ["csf", "0.010", "ventricles plus unlabeled voxels in the brain mask (reported)"],
    ["subcort", "0.606", "the five subcortical structures"],
    ["csf_ventricular", "0.010", "labeled CSF: used for the water scaling"],
    ["caud / nacc / pal / put / thal", "0.190 / 0.025 / 0.101 / 0.274 / 0.016",
     "named structures above 1 %"],
    ["named_total", "0.616", "all named structures, trace ones included"],
    ["box_mm / volume_ml", "22×25×18 / 9.90", "prescribed size"],
], widths=[1.8, 2.0, 2.7])
para(doc, "The first five rows are always gm, wm, csf, subcort and csf_ventricular, in that "
     "order. Structures below 1 % are not listed; named_total still counts them. When "
     "named_total is below 5 % the run warns that no named structure covers the voxel. "
     "Cortical structures are reported too: hippocampus, amygdala, ACC, PCC and three "
     "frontal parcels (rmidfront, cmidfront, supfront). There is deliberately no DLPFC "
     "token: it is a functional region, not a parcel.")
image(doc, S / "web_composition.png", 6.0, "The same file in the browser: testcsi35 "
      "series 15 (ACC), 37 % acc.")
h2(doc, "8.5 Water-referenced concentrations (mM)")
para(doc, "LCModel scales each fit by the acquired unsuppressed water. The voxel's water "
     "content comes from its composition (Gasparovic 2006), and each metabolite is "
     "corrected for its own T2:")
code(doc, """
WCONC        = 55556 × Σ f_t·d_t / (1 − f_csf)   (d: GM .78, WM .65, CSF .97)
ATTH2O       = 1                                   (water at face value)
conc_af      = LCModel's water-scaled value        (apparent)
conc_mM_af   = conc_af / exp(−TE / T2_M)           (T2-corrected)
""")
bullets(doc, [
    "**CSF** — f_csf is the labeled CSF (csf_ventricular); unlabeled in-mask voxels "
    "count as gray matter.",
    "**Water relaxation** — ATTH2O = 1 matches the calibration of the 37 °C sLASER basis.",
    "**Metabolite T2 (3 T, ms)** — NAA/NAAG 295; Cre/PCr CH3 195 and CH2 161 (Deelchand "
    "2018); GPC/PCh 207; myo-inositol 197; Glu/Gln 180; Lac 250. Metabolites without a "
    "literature value use 202 ms, the median; at TE 30 ms an error of half moves the "
    "result about 7 %.",
])
table(doc, [
    ["conc_mM_source", "meaning"],
    ["literature", "its own 3 T T2"],
    ["assumed T2", "no literature T2; 202 ms used"],
    ["sum", "an LCModel sum row: the sum of its parts"],
    ["blank", "macromolecule/lipid terms, or a voxel without a water reference"],
], widths=[1.6, 4.4])
h2(doc, "8.6 Other imaging in the voxel")
para(doc, "When the study has a multi-echo GRE, `mrsi-megre` measures R2*, QSM and SWI "
     "inside every voxel (Appendix A2) and draws this figure:")
image(doc, P / "svs15_megre.png", 5.2, "testcsi35 series 15 (ACC): rows T1, R2*, QSM and "
      "SWI minIP | SWI; columns the box's three planes; the box in yellow, SWI dark spots "
      "in red.")
h2(doc, "8.7 What is written")
code(doc, """
<scan>_svs/                       per voxel: LCModel files and the fit PDF
<scan>_svs_results.csv            one row per voxel × metabolite
<scan>_svs<N>_composition.csv     the voxel's tissue composition
<scan>_svs_voxels.csv             one row per voxel: series, TE, class
<exam>_figures/<exam>_svs<N>_box.png, _seg.png, _megre.png
""")
h2(doc, "8.8 Voxels averaged on the scanner, without a water reference")
para(doc, "Some sequences (GE `slaser_cni`) sum the averages on the scanner and store no "
     "unsuppressed water reference: the P-file holds a few frames, each the sum of many "
     "averages. These are recognized only when the "
     "header's frame, NEX and average counts agree, and are reconstructed like SPF: "
     "eddy-current correction from each frame's residual water, then the same coil "
     "combination. With no reference there is no pure water subtraction and no water "
     "scaling, so the voxel reports **ratios to tCr only** and cannot anchor MRSI in mM. "
     "The run says so in its log.")

# ---------------------------------------------------------------- 9
h1(doc, "9. Estimated mM for cortical MRSI (SVS tCr anchor)", page_break=True)
para(doc, "MRSI has no water reference of its own, so its regional results are ratios to "
     "tCr. For cortical scans, SpectroSurfer turns them into **estimated** mM with the tCr "
     "of a water-referenced single voxel from the same session, carried to each region "
     "with a tissue correction.")
image(doc, A / "anchor_schematic.png", 6.5,
      f"The anchor on testcsi35. (1–2) The ACC voxel is {N['acc_pct']:.0f} % acc, "
      f"gm′ {N['svs_gm']:.2f}. (3) Its water-referenced tCr is {N['svs_tcr_af']:.2f} mM "
      f"apparent. (4) The MRSI acc region pools 36 sub-voxels, gm′ {N['reg_gm']:.2f}. "
      f"The tissue correction carries the tCr to {N['reg_tcr_af']:.2f} mM "
      f"({N['reg_tcr_mm']:.2f} mM T2-corrected), which (5) scales every ratio of the "
      "region's fit.")
code(doc, """
gm′             = gm / (gm + wm)
tCr(region)     = tCr(voxel) × (1 + 0.3·gm′_region) / (1 + 0.3·gm′_voxel)
                  (the 0.3 is GM tCr = 1.3 × WM tCr)
conc_af_est(M)  = ratio_af(M) × tCr(region)
conc_mM_est(M)  = conc_af_est(M) / exp(−TE / T2_M)     (same T2 as SVS)
""")
para(doc, f"For testcsi35: {N['svs_tcr_af']:.2f} × (1 + 0.3·{N['reg_gm']:.2f}) / "
     f"(1 + 0.3·{N['svs_gm']:.2f}) = {N['svs_tcr_af']:.2f} × {N['factor']:.3f} = "
     f"{N['reg_tcr_af']:.2f} mM. The region's NAA+NAAG is then {N['naa_mm']:.1f} mM and "
     f"its Glu {N['glu_mm']:.2f} mM (T2-corrected).")
h2(doc, "9.1 Which voxel anchors which region")
bullets(doc, [
    "The MRSI **acc** region uses the session's **ACC voxel**: the single voxel that is at "
    "least 25 % acc by its composition (ACC voxels run 27–39 %; every other voxel is "
    "under 3 %).",
    "Every other cortical region, and acc without a usable ACC voxel, uses the **mean** of "
    "the session's quality-passing cortical single voxels.",
    "Only SVS at the MRSI's TE count. Subcortical MRSI is not anchored due to poor SVS.",
])
h2(doc, "9.2 The tissue correction")
para(doc, "tCr is higher in gray matter. The MRSI sub-voxels themselves give a GM/WM tCr "
     "ratio of 1.29 (IQR 1.21–1.38 over 24 cortical scans) once the coil-sensitivity "
     "profile is fitted out, in line with the literature 1.2–1.3; the ratio is fixed at "
     "1.3. Carrying the anchor this way cut the tCr error on held-out single voxels from "
     "12.5 % to 9.0 % RMS.")
h2(doc, "9.3 What you get")
bullets(doc, [
    "**Columns** in both regional tables: `conc_af_est` (apparent), `conc_mM_est` "
    "(T2-corrected), `conc_mM_source`, `anchor` (which voxel or the mean) and "
    "`anchor_tCr_mM`.",
    "**Regional PDFs in estimated mM.** Each anchored region is re-fitted with LCModel's "
    "FCALIB set so that its Conc. column reads the estimated apparent mM; the title says "
    "“Conc: est. mM (SVS tCr anchor, apparent)”. FCALIB only scales the output: core "
    "metabolites, FWHM and S/N do not change.",
    "**Accuracy** — against a single voxel in the same place, about ±5–10 % for acc and "
    "±10 % elsewhere.",
    "**Kept current** — `mrsi-recon`, `mrsi-svs` and `mrsi-refresh` re-apply the anchor "
    "whenever its inputs change, together with any reference comparison (section 14). "
    "The no-MM GABA fits (section 6.7) are scaled the same way.",
])
para(doc, "⚠ The T2 values are literature estimates, not measured for the scan "
     "(`mrsi_pipeline/quant/relaxation.py`).")

# ---------------------------------------------------------------- 10
h1(doc, "10. Figures", page_break=True)
para(doc, "The exam number and scan id fill in from the study. When the study has several "
     "MRSI fits, choose one under **Completed fit**. Click **Discover inputs**, then "
     "**Render panels**. The same figures appear in the browser. The examples in this "
     "section are testcsi39's 16 × 16 MRSI (series 8, a 160 mm axial grid), whose "
     "session has a high-resolution B0 map.")
image(doc, S / "gui39_figures_D.png", 6.0, "Figures tab on testcsi39_8: inputs discovered, "
      "with 25953_7_6, the last HOS map before MRSI 8, chosen under Phase series; panel D "
      "shown.")
para(doc, "**Which B0 map.** A session can hold several, and they are not equivalent: they "
     "are shim iterations, each recording the field at its own shim state. testcsi39 has "
     "fifteen 64 × 64 HOS maps (6.6 mm), twelve of them in the shim runs before its three "
     "MRSI, and one 128 × 128 HOSpatch map (3.3 mm) eighteen minutes after MRSI 8. The "
     "figure uses "
     "the **last map acquired before the MRSI**: against each MRSI's own residual-water "
     "frequency only that map correlates with a consistent sign (r +0.38 to +0.47), while "
     "the finer map taken afterwards gives −0.27. The finest map is used only when the "
     "times are missing, or no map precedes the MRSI. **Phase series** lists every map with "
     "its matrix and slice thickness, so you can choose another. Even the last map is most "
     "likely the input to a final shim correction, so read panel B as the closest record of "
     "the field, not an exact one.")
h2(doc, "10.1 The panels")
image(doc, P39 / "panelA.png", 5.6, "**Panel A — prescription localizers.** Sagittal and "
      "MRSI-plane T1 with the PRESS box (yellow).")
image(doc, P39 / "panelB.png", 5.6, "**Panel B — B0 phase map** in Hz (16-color LUT, "
      "±219 Hz), masked to brain, on the same two views: the last 64 × 64 HOS map before "
      "MRSI 8.")
image(doc, P39 / "panelC.png", 5.6, "**Panel C — the analyzed sub-voxel spectra**, one per "
      "sub-voxel, laid out as the grid sits. Each is divided by its own noise SD, so the "
      "shared axis compares S/N across the grid. Drawn by the recon, from the spectra "
      "LCModel was given.")
image(doc, P39 / "panelD.png", 4.2, "**Panel D — the analyzed voxel grid** on the T1 in the "
      "MRSI plane.")
image(doc, P39 / "panelE.png", 4.4, "**Panel E — the segmentation under the grid**, in "
      "FreeSurfer's colors, with the grid (cyan) and PRESS box (yellow). It answers the "
      "question no table can: are the structures the tissue fractions count where the "
      "spectra are?")
image(doc, P39 / "panelCE.png", 4.4, "**Panel CE — the spectra over the segmentation**: "
      "each sub-voxel's spectrum in its own cell, so you see which structure each "
      "spectrum comes from.")
para(doc, "Panels are drawn in the **prescribed MRSI plane** (oblique for an ACPC "
     "prescription, axial here). **A/B second view** switches panels A and B to the native "
     "axial. Panels D and E widen their field of view only when the PRESS box would not "
     "fit.")
h2(doc, "10.2 Multi-echo GRE figure")
image(doc, P39 / "megre.png", 5.4, "testcsi39_8 on the multi-echo GRE: the single-voxel "
      "layout (T1, R2*, QSM, SWI minIP | SWI across the PRESS box's three planes) plus "
      "the analyzed grid in cyan. Red marks each sub-voxel's SWI dark spots, as the "
      "regional `swi_dark_fraction` counts them.")
h2(doc, "10.3 Controls")
bullets(doc, [
    "**T1 level / T1 window (live)** — adjusts the T1 grayscale on every panel; **Auto** "
    "restores the default (white at 1.55 × the white-matter intensity).",
    "**Grid outlines in D / 3×3 boxes in D** — the native grid (on) and nine color-coded "
    "macro boxes (off).",
    "**Brain-mask fraction** — hides out-of-brain phase in panel B.",
    "**Phase range ±Hz, FOV oblique / orthogonal, Phase series** — LUT range, fields of "
    "view, and which B0 map to use. With several maps the last one before the MRSI is "
    "chosen; the list shows each map's matrix and slice thickness.",
    "**Phase stats** — B0 statistics per voxel, sampled over its full 3-D volume.",
])
h2(doc, "10.4 Export")
para(doc, "**Export…** writes the panels into `<exam>_figures/`, named by scan id "
     "(`testcsi39_8_panelA.png`), with ImageJ-editable TIFFs and ROI sets in `editable/`. "
     "Panels C, E and CE are written by the recon run as well, so the figure folder is "
     "complete even if this tab is never opened.")

# ---------------------------------------------------------------- 11
h1(doc, "11. The browser", page_break=True)
para(doc, "The browser shows everything in the output root as web pages: every study, its "
     "results tables, fit PDFs and figures, each one a download. It can also start "
     "segmentation and fitting. It works the same on your own computer and on a server.")
h2(doc, "11.1 Opening it")
bullets(doc, [
    "**On your computer** — click **Browse results** in the desktop app. It starts a "
    "local server on the Recon tab's output root and opens your browser; it stops when "
    "the app closes. Nothing leaves your machine. The address then stays beside the button "
    "as a link, in case the browser window did not come forward; if the server cannot start, "
    "the app says why. From a terminal: `uv run --extra web mrsi-web --open`.",
    "**On cnivoxel** — your own copy is always running. Open the tunnel of section 4 and "
    "go to http://localhost:8888/. (svid3: `ssh -N -L 8888:localhost:8888 svid3`.)",
    "**On another server** — Appendix A7 shows how to start it, and how to run it as a "
    "service.",
])
para(doc, "⚠ The browser has no login of its own: the server's VPN and SSH login are the "
     "protection. On cnivoxel each person's app listens on a socket only they can open; "
     "on svid3 anyone who can reach the port can see and download every study.")
h2(doc, "11.2 The study list")
image(doc, S / "web_index.png", 6.0, "The study list: one row per study, with its exam "
      "number, source layout and number of P-files, how many MRSI fits it has, whether "
      "it has single voxels, and a zip of everything.")
para(doc, "A study appears when it has been fitted or when its raw data is under the data "
     "root. **Source** says how the raw data is laid out (flywheel, scanner_export, "
     "standard, siemens); **output-only** means it was fitted elsewhere and synced in. "
     "Studies inside a folder of studies, like the simulated `sim_cortical`, are listed by "
     "their own name. Click a study to open its page.")
h2(doc, "11.3 A study page")
image(doc, S / "web_study_top.png", 6.0, "The top of testcsi35's page: the way back, the "
      "zip of everything, the MRSinMRS checklist (section 12) and the Compute section.")
para(doc, "**MRSI fits** — one line per fitted acquisition:")
image(doc, S / "web_study_mrsi.png", 6.4, "testcsi35's three MRSI fits, with the "
      "Reference row beneath them (section 14).")
table(doc, [
    ["link", "opens"],
    ["testcsi35_8 (the scan id)", "the per-sub-voxel LCModel table (11.6)"],
    ["regional results", "the regional table with Core / Alternate / All (11.5)"],
    ["acc, pcc, … (region names)", "each region's LCModel fit as a PDF"],
    ["Rx (A), phase (B), spectral grid (C), grid (D), grid seg (E), spectra on seg (CE)",
     "the figure panels of section 10"],
    ["megre", "the multi-echo GRE figure (section 10.2)"],
], widths=[3.2, 3.3])
para(doc, "**Single voxel** — a **Results table** link, then one line per voxel:")
image(doc, S / "web_study_svs.png", 4.8, "testcsi35's 12 single voxels.")
table(doc, [
    ["link", "opens"],
    ["fit", "the voxel's LCModel fit PDF"],
    ["composition", "its tissue-composition table (section 8.4)"],
    ["box / seg.", "the box on the T1 / on the segmentation"],
    ["megre", "R2*, QSM and SWI in the box (section 8.6)"],
], widths=[1.6, 4.9])
para(doc, "SPF voxels are listed with them, labeled `<scan>_SPF<series>`. **Figures** "
     "shows thumbnails, one row per series: for MRSI, panels A, CE and the megre figure; "
     "for each single voxel, its segmentation view. Click a thumbnail to open it full "
     "size.")
image(doc, S / "web_study_figures.png", 6.4, "The figure gallery for testcsi35.")
para(doc, "**Prescription** — when the study folder holds images (section 2), they head the "
     "gallery as their own row: the scanner's prescription screenshots, for example. A TIFF "
     "is shown as PNG; a TIFF with a JPEG of the same name is listed once.")
h2(doc, "11.4 Compute")
image(doc, S / "web_study_compute.png", 6.0, "Compute on testcsi35.")
bullets(doc, [
    "**Segment (FastSurfer)** — the Anatomy tab's job, once per study. On a study already "
    "segmented it reads **Re-segment** and forces FastSurfer to run again (minutes).",
    "**Fit selected** — for each ticked MRSI acquisition: project the segmentation onto "
    "its grid, then reconstruct and fit it, as Recon + fit does. Segment first, so the "
    "fits get tissue regions.",
    "**Fit single-voxel** — every single voxel in the study (SVS and SPF). A Siemens "
    "session has only this button; its results are tCr ratios.",
    "**A simulated study** has no Segment button: its fits use its ground-truth labels "
    "(section 15.3).",
])
para(doc, "One job runs at a time; further requests queue. The log streams on the page "
     "while a job runs, earlier jobs are listed under **Recent jobs**, and when a job "
     "finishes its results and figures appear. Fits from the browser always use the "
     "default settings (section 6.2); for other settings use the desktop app or the "
     "command line, in Scratch (section 11.9).")
para(doc, "On a shared server, two people's jobs never write one common study at once: a "
     "Common fit of a study someone else is fitting waits, and the log says who holds it. "
     "Segmentations take turns on the one GPU (the log says \"Waiting for the GPU\").")
h2(doc, "11.5 Regional results")
para(doc, "**regional results** opens the region-by-metabolite table for one MRSI fit.")
image(doc, S / "web_regional_core.png", 6.0, "testcsi35_8, Core metabolites. Cortical "
      "scans carry the estimated mM columns of section 9.")
bullets(doc, [
    "**Core** — the five reporting metabolites (the default).",
    "**Alternate** — type any list (e.g. `GABA, GSH, Lac`) and click **Show**; case does "
    "not matter, and a name that is not in the table is reported rather than guessed.",
    "**All** — every metabolite LCModel fitted.",
    "**Download CSV** — saves exactly the rows shown, flags included. **full table** "
    "downloads the whole file.",
])
image(doc, S / "web_regional_alt.png", 6.0, "Alternate = GABA, GSH, Lac. The amber rows "
      "(cmidfront, pcc) failed the spectral-quality gate for a cortical scan; their "
      "values are kept.")
para(doc, "Every row also shows the region's linewidth and S/N (`fwhm_af`, `snr_af`), how "
     "many sub-voxels it combined (`n_voxels`, `effective_voxels`), its tissue mix, and, "
     "where measured, the multi-echo GRE values (`r2s_median`, `qsm_median_ppb`, "
     "`swi_dark_fraction`).")
h2(doc, "11.6 Sub-voxel and single-voxel tables")
image(doc, S / "web_results_subvoxel.png", 6.0, "The per-sub-voxel LCModel table for "
      "testcsi35_8 (`<scan>_r_subcort.csv`): one row per sub-voxel, every metabolite with "
      "its %SD.")
image(doc, S / "web_svs_results.png", 6.0, "Single-voxel results for testcsi35: one row "
      "per voxel × metabolite, with ratio, CRLB, linewidth, S/N, conc_af, conc_mM_af and "
      "its source.")
para(doc, "Any CSV in the output root opens as a table the same way (the composition files, "
     "for example). Columns too wide for the page scroll sideways.")
h2(doc, "11.7 Downloads")
para(doc, "Every table, figure and fit PDF is a direct download. **Download everything "
     "(zip)** bundles the study's per-sub-voxel and regional tables, the per-region spectra "
     "and metabolite tables, the single-voxel results, composition files and fit PDFs, and "
     "the figures. The bulky intermediates (.RAW, .PS, .CONTROL, .tab) are left out.")
h2(doc, "11.8 What it does not do")
bullets(doc, [
    "**No per-fit settings** — fits run at the defaults.",
    "**No per-ROI summary** — the tissue-weighted summary of section 7 is a desktop and "
    "command-line step (`mrsi-pipeline`).",
    "**One server process** — the job queue and live logs live in memory, so run a single "
    "browser server per person.",
])

h2(doc, "11.9 Workspaces: Common, Scratch and Private")
image(doc, S / "web_switcher.png", 6.4, "The header in Scratch: the three workspaces, and "
      "where this workspace's jobs write.")
para(doc, "The header's three buttons choose the workspace, and the label beside them says "
     "where jobs will write. Each button opens the same page in the other workspace.")
table(doc, [
    ["workspace", "raw data from", "results go to", "who sees them"],
    ["Common", "the shared studies", "the shared outputs", "everyone"],
    ["Scratch", "the shared studies", "your scratch outputs", "only you"],
    ["Private", "your own studies", "your private outputs", "only you"],
], widths=[1.2, 1.7, 2.1, 1.5])
bullets(doc, [
    "**Common** holds the agreed fits, the ones the group compares, reports and syncs. "
    "Re-fitting a study here replaces its results for everyone, so do it only when you mean "
    "it, for example after a pipeline update everyone has agreed to apply.",
    "**Scratch** is for experiments: other recon or fitting choices, another basis, a "
    "re-segmentation. It reads the same studies as Common but writes only to your own "
    "folder, and it reuses the study's common segmentation, so a fit doesn't re-run "
    "FastSurfer. Nothing in Scratch is synced.",
    "**Private** is for your own data: put a study folder in your private data folder "
    "(`~/mrs/MRS_data` on cnivoxel) and it is listed there. Private results can't be "
    "promoted, because others couldn't open the raw data behind them.",
])
para(doc, "**Desktop app.** The same three choices are the **Workspace** selector beside the "
     "version. Scratch and Private write to `~/Desktop/MRS_scratch` (its `scratch/` and "
     "`private/` folders), outside `~/Desktop/GUI_output`, so the output syncs never pick them "
     "up; Browse results opens the browser on the same workspace.")
image(doc, S / "web_scratch_study.png", 6.4, "testcsi35 in Scratch: the scratch fit "
      "(series 8 refitted with water-centred ECC), and below it the study's **Common (agreed) "
      "fits**, read-only, with their regional tables and figures.")
para(doc, "**Comparing with the agreed fit.** A scratch study page lists the common fits under "
     "**Common (agreed) fits**. Under the MRSI fits, set **Reference** to \"common "
     "<scan>\" and click **Apply**: each regional table then gains the agreed fit's mM and "
     "the difference, with differences beyond the estimate's own SD highlighted (section 14). "
     "This changes only your scratch tables.")
image(doc, S / "web_scratch_regional.png", 6.4, "testcsi35_8 in Scratch, compared with "
      "\"common testcsi35_8\": ref_mM, delta_mM and the highlighted differences.")

h2(doc, "11.10 Promoting a scratch result to Common")
para(doc, "When an experiment should become the agreed fit, open the study in Scratch and "
     "click **⇪ promote to common…**.")
image(doc, S / "web_promote.png", 5.2, "The promotion page lists every file it will copy, "
      "and every common file it will replace.")
bullets(doc, [
    "Add a note (what changed and why), then confirm.",
    "The common files it replaces are first backed up to "
    "`_backup_<date>_promote_<study>/` in the shared outputs.",
    "The promotion is logged in `<study>_promotions.json`: who, when, from where, the "
    "pipeline version and your note. Nothing is deleted.",
    "Agree on it first: a promotion changes what everyone sees, and what gets synced and "
    "reported.",
])

# ---------------------------------------------------------------- 12
h1(doc, "12. MRSinMRS checklist", page_break=True)
para(doc, "The **MRSinMRS** checklist (Minimum Reporting Standards for in vivo MRS; Lin et "
     "al., NMR Biomed 2021;34:e4484, Table 1) lists what a paper must report about the "
     "hardware, acquisition, analysis and data quality. SpectroSurfer fills it in for a "
     "study from the scan headers, its own run records and the fits, and writes it as a "
     "Word document. Build it in the browser, or write it from the command line (12.8).")
h2(doc, "12.1 Opening the builder")
para(doc, "On a study page, click **MRSinMRS checklist**. The page has the shape of the "
     "document: the checklist table, figure choices under the items that take figures, and "
     "the extras below. The server needs the `report` extra (python-docx), which cnivoxel "
     "and svid3 have.")
image(doc, S / "web_mrsinmrs_top.png", 6.5, "The MRSinMRS builder for testcsi35: column "
      "choices, the table with one column per acquisition type, and the source tag under "
      "each cell.")
h2(doc, "12.2 Where each value comes from")
para(doc, "Every cell carries a small source tag:")
table(doc, [
    ["tag", "source"],
    ["H", "the scan header: P-file, DICOM or NIfTI-MRS (field, frequency, coil name, NEX, "
     "TR/TE, box, FOV, matrix); the scanner model and software release come from the "
     "exam's DICOM, because a GE P-file holds only the site's system ID"],
    ["S", "SpectroSurfer: the recon manifest, the fits' LCModel files and the result tables"],
    ["P", "the site profile (12.7)"],
    ["E", "edited by hand in the builder"],
    ["–", "not recorded: no file holds it; complete it by hand or in the site profile"],
], widths=[0.6, 5.9])
para(doc, "Exam date, institution and scanner serial number are never read.")
h2(doc, "12.3 Columns")
bullets(doc, [
    "**One column per acquisition type**: each MRSI protocol, and each single-voxel "
    "sequence, TE and TR. Repeats of a protocol share a column, with their series as "
    "ranges.",
    "**Tick the columns** to include at the top of the page; an unticked column is left "
    "out of the document.",
    "**A single-voxel column reports the voxels ticked in its header.** Tick the ones you "
    "want and press **Apply voxel choice**: every value in the column (location, size, "
    "averages, S/N and linewidth, quality, %SD) is recomputed from them alone. Hand edits "
    "of those voxel-dependent items are cleared, because they described the old set.",
])
image(doc, S / "web_mrsinmrs_svs.png", 3.6, "A single-voxel column's header: its voxels, "
      "with all / none and Apply.")
h2(doc, "12.4 Editing cells")
bullets(doc, [
    "**Click a cell to edit it.** Edits are saved to the study's own profile "
    "(`<study>_mrsinmrs_site.yaml` in the output root) when you press **Save edits** or "
    "**Generate .docx**, and are tagged E. Emptying a cell returns it to the generated "
    "text.",
    "**CHECK** marks a site default still to be confirmed.",
    "**site** (under the hardware, sequence and water-suppression items) also saves the "
    "text as the site value, so the other columns and later exports use it. The parts read "
    "from the header, such as the channel count, are taken off first, so they are not "
    "repeated in other columns.",
])
h2(doc, "12.5 Figures")
para(doc, "Items 2b (volume of interest), 4a (data quality) and 4d (sample spectra) have a "
     "row of thumbnails per column beneath them: the prescription, grid and segmentation "
     "panels; the spectral grid and the multi-echo GRE figure; each regional or "
     "single-voxel fit. A ticked figure is cited in its cell as \"(Fig. n)\". The figures "
     "are numbered in item order and follow the table, with captions.")
image(doc, S / "web_mrsinmrs_figures.png", 6.5, "Figure choices under item 4d: testcsi35's "
      "regional fits and spectra on the segmentation, and the single-voxel fits.")
h2(doc, "12.6 Extras, and the document")
bullets(doc, [
    "**Methods paragraph** — a paragraph built from the same facts (acquisition, recon, "
    "fitting, quantification, quality control, software versions). Edit it on the page; "
    "the edit is saved with the study's edits.",
    "**Single-voxel composition table** — tick voxels for Table 2: gray matter, white "
    "matter, CSF and the labeled structures in each box, with the box size.",
])
image(doc, S / "web_mrsinmrs_extras.png", 6.5, "The extras: the methods paragraph and the "
      "voxels for the composition table.")
para(doc, "**Generate .docx** saves the edits and choices, downloads the document, and writes "
     "it to the output root as `<study>_MRSinMRS_<YYYYMMDD>.docx`, with `_2`, `_3` … when "
     "one already exists that day: an earlier document is never overwritten. It holds the "
     "checklist table, the figures, Table 2 and the methods, in that order.")
image(doc, S / "mrsinmrs_docx_p1.png", 6.0, "The first page of the generated document for "
      "testcsi35: the checklist table, one column per acquisition type, source tags in "
      "superscript.")
h2(doc, "12.7 The site profile")
para(doc, "Some items no scan file records: the coil model, additional hardware, shimming, "
     "motion correction, the MRSI sampling scheme, the basis-set description, and per "
     "protocol the sequence citation and water suppression. Give them once per site in a "
     "**site profile** (YAML), starting from the template:")
code(doc, """
uv run mrsi-mrsinmrs --write-site-template ~/.config/spectrosurfer/mrsinmrs_site.yaml
""")
bullets(doc, [
    "**Layers** — the site profile (`~/.config/spectrosurfer/mrsinmrs_site.yaml`, or "
    "`--site-profile`) is read first, then the study's own profile in the output root on "
    "top of it. The study's keys win; it also holds the builder's edits.",
    "**Protocols** — sequence and water-suppression entries match the series description "
    "with shell patterns (`*CHESS*`, `*sLASER*`). Every matching entry contributes, and "
    "the first match wins per key.",
    "**CHECK** — the template's CNI defaults carry CHECK until you confirm them.",
])
h2(doc, "12.8 From the command line")
code(doc, """
# every column, no figures
uv run --extra report mrsi-mrsinmrs --study testcsi35
# the builder's saved choices
uv run --extra report mrsi-mrsinmrs --study testcsi35 --use-selection
""")
para(doc, "`--use-selection` reads the choices the builder saved "
     "(`<study>_mrsinmrs_selection.json`): columns, the voxels of each single-voxel column, "
     "figures, the composition table and the methods paragraph.")
h2(doc, "12.9 Limits")
bullets(doc, [
    "The FastSurfer version given is the one installed when the checklist is written, not "
    "necessarily the one that segmented the study.",
    "Item 4b states the quality-gate thresholds and counts; a study-level exclusion is "
    "yours to add.",
    "Fits made before the run records held the acquisition details are covered: the "
    "checklist rediscovers the P-file under the data root and reads the LCModel settings "
    "from the fits' `.CONTROL` files.",
])

# ---------------------------------------------------------------- 13
h1(doc, "13. Command line", page_break=True)
para(doc, "Everything runs without the GUI, for batches and on servers. Run from the "
     "project folder (`uv run` looks for `pyproject.toml`), and give every step the "
     "**same --out-dir**: that is where each step finds what the previous one wrote.")
code(doc, """
cd ~/Desktop/mrsi-lcmodel-pipeline
D=~/Desktop/MRS_data/cni/spectrowips/testcsi35   OUT=~/Desktop/GUI_output
uv run mrsi-segment  --data-dir $D --out-dir $OUT    # FastSurfer (cached)
uv run mrsi-recon    --data-dir $D --out-dir $OUT    # MRSI fits + panels
uv run mrsi-svs      --data-dir $D --out-dir $OUT    # single voxels
uv run --extra imaging mrsi-megre --data-dir $D --out-dir $OUT   # R2*, QSM, SWI
uv run mrsi-pipeline --data-dir $D --out-dir $OUT    # per-ROI summary
""")
table(doc, [
    ["command", "does"],
    ["mrsi-segment", "FastSurfer on the T1, and projection onto a grid"],
    ["mrsi-recon", "MRSI recon + LCModel: sub-voxel and regional tables, panels A–E, C, CE"],
    ["mrsi-svs", "single-voxel recon + fit, composition, box/seg figures, anchoring"],
    ["mrsi-megre", "R2*/T2*, QSM and SWI maps, measured in every voxel and region"],
    ["mrsi-pipeline", "per-ROI tissue-weighted ratios (the Results tab)"],
    ["mrsi-figures", "panels A, B, D, E and CE (the Figures tab's render)"],
    ["mrsi-refresh", "rebuild the regional tables from the fits on disk, no refit"],
    ["mrsi-prescribe", "the ACC slab prescription at the scanner (Appendix A1)"],
    ["mrsi-web", "the browser (section 11)"],
    ["mrsi-mrsinmrs", "the MRSinMRS checklist as Word (section 12)"],
    ["mrsi-nifti-geometry", "acquired matrix, PRESS box and basis for a foreign NIfTI-MRS "
     "grid (Appendix A8)"],
    ["mrsi-reference", "compare regional mM with a reference (section 14)"],
    ["mrsi-synth-study", "build and process synthetic studies (section 15)"],
    ["mrsi-synth-score", "score a processed synthetic study against its truth"],
], widths=[1.6, 4.9])
para(doc, "Every command takes `--help`. The scan id and exam are found from the study when "
     "not given.")
h2(doc, "13.1 On cnivoxel (bash)")
para(doc, "The installed version is on the path after `. /opt/spectrosurfer/env.sh`; no "
     "`uv run` is needed. Write experiments to your scratch outputs, as here; write the "
     "shared outputs (`/home/spectrosurfer/GUI_output`) only for agreed fits.")
code(doc, """
. /opt/spectrosurfer/env.sh
OUT=~/mrs/scratch/GUI_output
for d in /home/spectrosurfer/MRS_data/cni/spectrowips/testcsi3*/ ; do
  mrsi-segment --data-dir "$d" --out-dir $OUT || true
  mrsi-recon   --data-dir "$d" --out-dir $OUT || true
  mrsi-svs     --data-dir "$d" --out-dir $OUT || true
done
""")
para(doc, "On svid3 (tcsh), run from `~/mrsi-lcmodel-pipeline` with `uv run` and a "
     "`foreach d ( ~/MRS_data/cni/spectrowips/* ) … end` loop.")
h2(doc, "13.2 Batching on the Mac (bash/zsh)")
code(doc, """
for d in ~/Desktop/MRS_data/cni/spectrowips/*/ ; do
  uv run mrsi-segment --data-dir "$d" --out-dir ~/Desktop/GUI_output || true
  uv run mrsi-recon   --data-dir "$d" --out-dir ~/Desktop/GUI_output || true
  uv run mrsi-svs     --data-dir "$d" --out-dir ~/Desktop/GUI_output || true
done
""")
para(doc, "⚠ Keep this order: the recon projects the segmentation, and the single voxel run "
     "needs it for the composition files. A missing segmentation is reported as a warning, "
     "not an error, so read the output. Segmentation is cached, so a second pass is quick.")
para(doc, "⚠ Two studies with the same scan id overwrite each other in one output folder.")
para(doc, "Fitting options shared by `mrsi-recon` and `mrsi-svs`: `--basis <file>` fits with "
     "another basis (the `_2HG` or `_GSSG` set of section 6.8), and `--ratio-priors` turns "
     "LCModel's metabolite soft constraints back on. A manual ROI (section 5.4) needs no "
     "option: it is read from `<scan>_seg/` in the output folder.")
h2(doc, "13.3 Leaving out receive coils")
para(doc, "If a few receive channels carry an artifact (for example, an off-resonance "
     "ripple that only some coils pick up), they can be left out of the reconstruction. "
     "Channels are numbered from 0:")
code(doc, """
uv run mrsi-recon --data-dir $D --out-dir $OUT --exclude-coils 17 18 21 22
uv run mrsi-svs   --data-dir $D --out-dir $OUT --exclude-coils 17 18 21 22
""")
bullets(doc, [
    "The channels are left out of everything: the coil combination, the noise statistics "
    "and the water QC.",
    "The recon manifest records them (`recon.exclude_coils`), and the single-voxel manifest "
    "records them per voxel.",
    "GE single voxels only: SPF, Siemens and NIfTI-MRS voxels are refused, since their "
    "files hold no per-channel data or their readers do not take it.",
    "⚠ With `--series`, `mrsi-svs` writes the study's single-voxel table with only those "
    "voxels. To change some voxels and keep the others, run them into a separate folder "
    "and copy their files across.",
    "Fewer coils cost S/N where the artifact was not the problem. Compare the fits with "
    "and without before keeping either.",
])
h2(doc, "13.4 NIfTI-MRS export")
para(doc, "`mrsi-recon --nifti-mrs` also writes the reconstructed grid as NIfTI-MRS: "
     "`<scan>_mrsi.nii.gz` (the whole zero-filled grid) and `<scan>_mrsi_box.nii.gz` (the "
     "PRESS-box cells that were analyzed), with the geometry and the recon settings in the "
     "header, for other software such as FSL-MRS or Osprey.")

# ---------------------------------------------------------------- 14
def _exceed(scan):
    """(values beyond their SD, values compared) in a sim scan's full regional table."""
    import csv
    rows = list(csv.DictReader((ROOT_OUT / f"{scan}_regional_results_all.csv").open()))
    cmp = [r for r in rows if r.get("delta_mM") not in (None, "")]
    return sum(r.get("exceeds_sd") == "True" for r in cmp), len(cmp)


EX_HI, EX_LO = _exceed("sim_cortical_8"), _exceed("sim_cortical_10")
h1(doc, "14. Comparing with a reference", page_break=True)
para(doc, "A study's regional mM can be compared with a reference. Every regional row gains "
     "the reference value and the difference, and the cells where the difference is "
     "larger than the estimate's own uncertainty are **highlighted**: on the Recon + fit "
     "tab, in the browser, and in an `.xlsx` copy of each regional table.")
h2(doc, "14.1 Choosing a reference")
image(doc, S / "gui_reference_dialog.png", 4.6, "**Reference…** on the Recon + fit tab.")
bullets(doc, [
    "**Ideal sim truth** — the averaged-spectrum truth the simulated studies are built from "
    "(section 15): pure gray and white matter, mixed by each region's own `gm_frac` and "
    "`wm_frac`, in mM per tissue volume like `conc_mM_est`.",
    "**Another scan in the output folder** — its `conc_mM_est`, matched by structure and "
    "metabolite: for example, a control, or the same subject's first session.",
    "**The common (agreed) fit** — in Scratch, \"common <scan>\": the same scan's fit in "
    "the shared outputs, read-only (section 11.9).",
    "**A reference table** — a CSV with columns `structure, metabolite, mM` (plus an "
    "optional `label`), e.g. literature or group values.",
    "**Clear the reference** — removes the columns and the `.xlsx`.",
])
para(doc, "The reference applies to every MRSI scan of the study. In the browser it is the "
     "**Reference** row under MRSI fits; there, reference tables must sit in the output "
     "folder's `references/` folder, because the browser never reads an arbitrary path on "
     "the server. From the command line:")
code(doc, """
uv run mrsi-reference --scan sim_cortical --truth
uv run mrsi-reference --scan testcsi35 --ref-scan testcsi36_8
uv run mrsi-reference --scan testcsi35 --table ~/refs/controls.csv
uv run mrsi-reference --scan testcsi35 --clear
""")
image(doc, S / "web_sim_reference.png", 6.4, "The browser's Reference row on sim_cortical, "
      "under its six MRSI fits; the current reference is named beside it.")
h2(doc, "14.2 What is added")
table(doc, [
    ["column", "meaning"],
    ["ref_mM", "the reference value for that region and metabolite"],
    ["delta_mM", "conc_mM_est − ref_mM"],
    ["sd_mM", "the estimate's own SD, conc_mM_est × %SD / 100 (blank when %SD is 999)"],
    ["exceeds_sd", "|delta_mM| > sd_mM: the highlighted cells"],
    ["reference", "what the reference was"],
    ["gaba_nomm_delta_mM, gaba_nomm_exceeds_sd", "the same for the no-MM GABA (section 6.7)"],
], widths=[2.6, 3.9])
para(doc, "Rows without `conc_mM_est` (no single-voxel anchor yet) or without a reference "
     "value are left blank: fit the single voxels first. The highlighted copies are "
     "`<scan>_regional_results.xlsx` and `<scan>_regional_results_all.xlsx`.")
h2(doc, "14.3 Reading it")
image(doc, S / "gui_sim_reference.png", 6.0, "The Reference panel at the foot of Recon + "
      f"fit: sim_cortical_8 against the ideal sim truth, {EX_HI[0]} of {EX_HI[1]} values "
      "beyond their SD.")
image(doc, S / "web_sim_regional_ref.png", 6.0, "The same comparison in the browser's "
      "regional table (some columns hidden for the page). Amber rows failed the spectral-"
      "quality gate (section 6.4); their exceeding cells are shown in bold.")
para(doc, "⚠ **Beyond its SD is a statement about this fit's precision, not a significance "
     "test.** The SD is LCModel's own (Cramér–Rao) estimate, so at high S/N even a small "
     "bias exceeds it, and at low S/N a large one may not: in sim_cortical, "
     f"{EX_HI[0]} of {EX_HI[1]} values exceed their SD at full S/N (series 8) and "
     f"{EX_LO[0]} of {EX_LO[1]} at a third of it (series 10). Read the size of "
     "`delta_mM` first and compare across subjects with the subjects' own spread.")
h2(doc, "14.4 It stays current")
para(doc, "The choice is stored with each scan (`<scan>_reference.json`) and re-applied "
     "whenever the scan is re-anchored, by a recon, a single-voxel run or `mrsi-refresh`, so "
     "the differences follow `conc_mM_est`. A reference that cannot be computed where the "
     "fit runs (the ideal sim truth on a server without its truth files, say) leaves a "
     "warning in the log; the fit keeps its results.")

# ---------------------------------------------------------------- 15
h1(doc, "15. Simulated studies", page_break=True)
para(doc, "`MRS_data/mrsi_sims` holds synthetic studies with a known truth, for measuring "
     "accuracy and precision with the same software that fits real data. Each is built "
     "from the MNI152 template placed in testcsi35's scanner frame, with a tissue-resolved "
     "truth (pure gray and white matter, unmixed from the ideal ACC and wm75 truths) and "
     "testcsi35's acquisitions on rebuilt headers that carry no subject information. They "
     "are synthetic, so they can be shown and shared freely.")
h2(doc, "15.1 sim_cortical")
para(doc, "One study, exam 9901, scan ids `sim_cortical_<series>`:")
table(doc, [
    ["series", "acquisition", "ACC FWHM (ppm)", "ACC S/N"],
    ["2", "T1w 1 mm (synthetic DICOM)", "", ""],
    ["8", "MRSI, five-session S/N, own linewidth", "0.033", "70"],
    ["9", "MRSI, half the S/N", "0.029", "35"],
    ["10", "MRSI, a third of the S/N", "0.029", "22"],
    ["11", "MRSI, full S/N, broadened to 0.050 ppm", "0.048", "64"],
    ["12", "MRSI, half the S/N, 0.050 ppm", "0.053", "35"],
    ["13", "MRSI, a third of the S/N, 0.050 ppm", "0.048", "20"],
    ["15", "SV ACC sLASER 30: the tCr anchor (32 coils, 8 water + 64 averages)", "0.024",
     "39"],
], widths=[0.7, 3.6, 1.2, 1.0])
para(doc, "The six MRSI series are the six accuracy and precision conditions. The single "
     "voxel is testcsi35's own ACC prescription; its water amplitude is calibrated so its "
     "water-scaled tCr equals the truth, so the anchor carries the truth's mM scale into "
     "`conc_mM_est`. It is not itself a test of water scaling.")
h2(doc, "15.2 The truth")
code(doc, """
mrsi_sims/sim_cortical/                 the study (raw data, as from a scanner)
mrsi_sims/truth/sim_cortical/           labels.nii.gz  the phantom's own labels
                                        mask.mgz       its brain mask (sulcal CSF)
                                        *_session_manifest.json   every knob, per series
mrsi_sims/study_manifest.json           the study's settings
~/Desktop/truth/ideal_{acc,wm75}.COORD  the ideal truths (truth/ideal/ on a server)
""")
h2(doc, "15.3 Fitting a simulated study")
bullets(doc, [
    "**Desktop** — on **Anatomy**, put `truth/sim_cortical/labels.nii.gz` under **Labelled "
    "volume**: that skips FastSurfer and uses the truth as the segmentation (its "
    "`mask.mgz` is found beside it). Then **Reconstruct & fit** and **Single voxels** as "
    "for any study.",
    "**Browser** — the study's Compute section says it uses the ground-truth labels, and "
    "there is no Segment button. **Fit selected** projects the truth labels onto each grid "
    "and fits; **Fit single-voxel** fits the anchor.",
    "**Command line** — `mrsi-segment --labels .../truth/sim_cortical/labels.nii.gz`, then "
    "`mrsi-recon` and `mrsi-svs --labels ...`.",
])
image(doc, S / "web_sim_compute.png", 6.0, "Compute on sim_cortical: no segmentation step, "
      "and all six MRSI series offered.")
para(doc, "⚠ A refit replaces the `sim_cortical_<series>` outputs: back them up first if the "
     "current ones should be kept.")
h2(doc, "15.4 Scoring against the truth")
para(doc, "Set the reference to **ideal sim truth** (section 14) to see, region by region, how "
     "far each estimate is from the truth and whether that is beyond its own SD. For the "
     "accuracy and precision tables across series, run:")
code(doc, """
uv run mrsi-synth-score ~/Desktop/MRS_data/mrsi_sims ~/Desktop/GUI_output
""")

# ---------------------------------------------------------------- Appendix
h1(doc, "Appendix", page_break=True)
h2(doc, "A1. Prescribing the ACC slab (mrsi-prescribe)")
para(doc, "At the scanner, `mrsi-prescribe` segments the session's T1 (FastSurfer, about "
     "3 minutes, cached), applies the ACC slab rule and writes `<scan>_prescription.png` "
     "(a midline sagittal T1 with the slab to copy onto the localizer) and "
     "`<scan>_prescription.json`. The rule tilts the slab to the ACC's long axis +10°, "
     "centers it 4 mm above the acc centroid and shifts the grid 5 mm posterior; on 18 "
     "subjects it doubled the acc's effective sub-voxel count (11.9 → 23.7 on average). "
     "It is ACC-dedicated and gives up most superior-frontal coverage. Details: "
     "`docs/prescribe.md`.")
h2(doc, "A2. Multi-echo GRE: R2*, QSM and SWI (mrsi-megre)")
para(doc, "From the \"FSPGR ME QSM 1x1x1.6\" series (12 echoes, TE 2.9–37 ms), "
     "`mrsi-megre` computes maps on the GRE grid (`<study>_megre/`, NIfTI) and measures "
     "them in every single voxel and MRSI region, on the same 1 mm lattice as the tissue "
     "composition:")
bullets(doc, [
    "**R2∗, T2∗** — log-linear fit of magnitude against TE, weighted by signal.",
    "**QSM (ppb)** — field from consecutive-echo phase, V-SHARP background removal, "
    "early-stopped LSQR inversion, referenced to the lateral ventricles. ⚠ It reads about "
    "30 % low in absolute ppb: use it for comparisons within the pipeline.",
    "**SWI and SWI minIP** — homodyne-filtered phase at the echo nearest 20 ms, a "
    "paramagnetic phase mask⁴ × magnitude, and its minimum-intensity projection over "
    "8 mm along the slice axis (veins become continuous dark lines).",
    "**SWI dark spots** — samples below the box's (or, for MRSI, each sub-voxel's) median − "
    "2.5 × 1.4826 × MAD; reported as `swi_dark_fraction`.",
])
h2(doc, "A3. The simulated study (testcsi_sim)")
para(doc, "testcsi_sim is a GE P-file written by the pipeline with a known metabolite "
     "composition on a real study's coil structure and noise, so a run either returns "
     "what went in or it does not. It is the end-to-end check on an installation: run it "
     "like any study (recon only; it has no T1 or phase map), then compare with the "
     "truth:")
code(doc, """
uv run mrsi-recon --data-dir ~/Desktop/mrsi_data_sims/testcsi_sim \\
    --out-dir ~/Desktop/out_sims
uv run python scripts/check_sim_truth.py --out-dir ~/Desktop/out_sims_reduced \\
    --truth ~/Desktop/truth/<truth>.json
""")
para(doc, "The check gates NAA, Glu, GPC+Pch and MYO, and reports Gln without gating it "
     "(Gln is not recoverable at these S/N). A reduced set, `mrsi_data_sims_reduced` "
     "(3 linewidths × 5 seeds), is the one to distribute.")
h2(doc, "A4. Where things live (testcsi35)")
code(doc, """
MRS_data/cni/spectrowips/testcsi35/25838/      INPUTS ONLY (Flywheel download)
  T1w 1mm/, GE HOSpatch FOV28/, MRSI … /, SV … /     zipped DICOM and P-files

GUI_output/                                    EVERYTHING DERIVED
  testcsi35_seg/                       FastSurfer labeled volume (cached)
  testcsi35_8_r_subcort.csv            LCModel, one row per sub-voxel
  testcsi35_8_recon_manifest.json      every setting of the run
  testcsi35_8_percentages_<region>.txt tissue fraction per sub-voxel
  testcsi35_8_regional_results.csv     regional fits (Core); _all: all
  testcsi35_8_regions/                 per region: fit PDF, weights, LCModel
  testcsi35_8_megre_subvoxels.csv      R2*/QSM/SWI per sub-voxel
  testcsi35_svs/                       single voxels: fit PDFs and LCModel files
  testcsi35_svs_results.csv            single-voxel results
  testcsi35_svs<N>_composition.csv     each voxel's composition
  testcsi35_svs_manifest.json          single voxels: source folder, exam, coils left out
  testcsi35_mrsinmrs_site.yaml         MRSinMRS: the study's profile and edits
  testcsi35_mrsinmrs_selection.json    MRSinMRS: the builder's choices
  testcsi35_MRSinMRS_<date>.docx       MRSinMRS: each generated document
  testcsi35_megre/                     R2*, T2*, QSM, SWI maps (NIfTI)
  25838_figures/                       every figure, named by scan id or exam
""")
h2(doc, "A5. Siemens single-voxel DICOM")
para(doc, "A Siemens session (MRS DICOM plus the session's T1 NIfTI) is accepted by "
     "`mrsi-svs`, the **Single voxels** button and the browser. Each repeat is fitted, plus "
     "a registered average of each group (grouped by series description). There is no "
     "water reference, so results are tCr ratios, and the `sequence` column flags "
     "\"Siemens PRESS (sLASER basis)\". A study folder above the session works too: "
     "sessions are found up to three levels down.")
h2(doc, "A6. Installation")
code(doc, """
cd ~/Desktop
git clone git@github.com:ralphhurd/mrsi-lcmodel-pipeline.git
git clone git@github.com:ralphhurd/mrs-core.git      # shared core, beside it
cd ~/Desktop/mrsi-lcmodel-pipeline
uv sync --extra gui --extra imaging --extra web --extra report
""")
para(doc, "Fitting needs LCModel and the TE30 sLASER basis (`$LCMODEL_BINARY`, "
     "`$MRSI_BASIS`); segmentation needs FastSurfer (`$FASTSURFER_HOME`). On a headless "
     "server omit `--extra gui`. The `report` extra (python-docx) writes the MRSinMRS "
     "checklist. `docs/server_install.md` covers servers step by step. On cnivoxel nothing "
     "needs installing: SpectroSurfer is installed in `/opt/spectrosurfer`, and new versions "
     "are deployed there.")
h2(doc, "A7. Running the browser on a server")
code(doc, """
uv run --extra web --extra imaging mrsi-web \\
    --data-root ~/MRS_data --output-root ~/GUI_output \\
    --host 127.0.0.1 --port 8888
""")
bullets(doc, [
    "`--output-root` — the shared tree the command-line tools write to; everything shown "
    "comes from here.",
    "`--data-root` — the raw studies; needed for Compute.",
    "`--host` — loopback by default; reach it through an SSH tunnel. Never bind a public "
    "interface.",
    "`--socket PATH` — a private unix socket instead of a port, for a server shared by "
    "several logins.",
    "`--private-root DIR` — adds the Scratch and Private workspaces (section 11.9), with "
    "your own data and outputs under `DIR`. cnivoxel runs every user's app with "
    "`--socket ~/.spectrosurfer/web.sock --private-root ~/mrs`, as a system service.",
    "To keep it running, install it as a systemd user service (`docs/web_server.md`). "
    "Compute needs LCModel, the basis and FastSurfer in the service's environment.",
])

h2(doc, "A8. NIfTI-MRS studies")
para(doc, "A folder of NIfTI-MRS files is a study like any other: single voxels go through "
     "the single-voxel run and MRSI grids through the recon, with SpectroSurfer's own "
     "processing (water-referenced coil combination and eddy-current correction where a "
     "reference is given; the post-zero-fill ECC on grids).")
bullets(doc, [
    "**The basis must fit the file.** Each file's basis is, in order: `--basis` on the "
    "command line; the `basis` in its sidecar `<file>.geometry.json`; the default GE "
    "sLASER TE 30 basis, but only for an sLASER file at TE 30 ± 2 ms. Any other sequence "
    "or TE without a basis is **refused**, not fitted with the wrong one. The study page "
    "shows each file's basis, or why none fits.",
    "**Foreign grids** need their acquired matrix and PRESS box, which NIfTI-MRS does not "
    "store: `mrsi-nifti-geometry grid.nii.gz --acquired-matrix 16 16 --press-cells 4 11 4 11 "
    "--basis press_te35.basis` writes them to the sidecar; run it without options to see "
    "what will be used. SpectroSurfer's own exports carry their geometry.",
    "**Limits** — 2-D single-slice grids, coil-combined data only.",
    "**Examples** in `MRS_data`: `nifti-mrs sim example` (a synthetic study; it segments "
    "and fits end to end) and `nifti-mrs Siemens Osprey example` (a public Siemens TE 35 "
    "MRSI with its basis, de-identified).",
])

doc.save(str(OUT))
print("wrote", OUT)
