# MRSinMRS checklist (`mrsi-mrsinmrs`)

Writes a study's MRSinMRS checklist (Lin et al., NMR Biomed 2021;34:e4484, Table 1) as a
Word table: one column per acquisition type (each MRSI protocol, each single-voxel
sequence/TE/TR), repeats of a protocol merged with their numbers as ranges.

```bash
uv sync --extra report
uv run mrsi-mrsinmrs --write-site-template ~/.config/spectrosurfer/mrsinmrs_site.yaml
uv run mrsi-mrsinmrs --study testcsi35
```

The output is `<out-root>/<study>_MRSinMRS_<YYYYMMDD>.docx`. It describes subject data
and stays out of git like any other output.

## Where each value comes from

Every cell carries a superscript source tag:

| Tag | Source |
|---|---|
| H | P-file / DICOM / NIfTI-MRS header (field, frequency, scanner model and software release (from the exam's DICOM; the P-file has only a system ID), coil name, NEX, TR/TE, PRESS box, FOV, matrix) |
| S | SpectroSurfer: recon manifest, the fits' `.CONTROL` and `.tab`, regional and SVS result tables |
| P | the site profile |
| E | edited by hand in the browser builder |
| – | not recorded; the author completes it |

Exam date, institution and scanner serial are never read.

**Older fits** (before the manifest recorded `acquisition.info` and `lcmodel_control`,
2026-11-02) are covered: the report rediscovers the P-file under `--data-root` and reads
the LCModel settings from the fits' `.CONTROL` files. No refit is needed.

## Site profile

The items no file records: the coil model, additional hardware, shimming, motion
correction, MRSI sampling, the basis description, and per protocol the sequence citation
and water suppression. The template is [`mrsinmrs/site_template.yaml`](mrsinmrs/site_template.yaml);
values marked CHECK are CNI defaults to confirm.

The profile is built in layers:
1. the site profile: `--site-profile`, else `~/.config/spectrosurfer/mrsinmrs_site.yaml`;
2. laid over it, `<out-root>/<study>_mrsinmrs_site.yaml`, the study's own profile. Its keys win
   and its protocol entries come first. It also holds the browser builder's edits
   (`overrides`).

Protocol entries match the series description with shell patterns. Every matching entry
contributes, and the first match wins per key. So `*CHESS*` can give the water
suppression while `*sLASER*` gives the sequence.

## Limits

- The FastSurfer version is the installed one when the report is written, not
  necessarily the one that segmented the study.
- The single-voxel manifest (`<study>_svs_manifest.json`, since 2026-11-10) records only
  the source folder, the exam and the coils left out. The settings come from the headers,
  the `.CONTROL`/`.tab` files and the documented SVS processing.
- 4b states the gate thresholds and counts. A study-level exclusion (e.g. a rejected
  session) is the author's to add.

## The browser builder

The study page links to **MRSinMRS checklist** (`/study/<study>/mrsinmrs`; needs the
`report` extra on the server). The page has the shape of the document:

- **Columns** to include are ticked at the top.
- **Cells are edited in place.**
  - Edits are saved to the study profile and tagged E.
  - Emptying a cell returns it to the generated text.
  - CHECK values are marked.
  - **site:** also writes the text as the site value: model, coils, extra hardware,
    shimming, motion correction; for sequence and water suppression, a protocol entry for
    that column's series description. The header-derived parts, such as
    "(system …, software …)" and the channel count, are stripped first, so other columns
    don't repeat them.
- **Figures** sit under items 2b (Rx, grid, seg; single-voxel box and seg), 4a (spectral
  grid; MEGRE) and 4d (each regional fit and spectra on seg; each single-voxel fit). A
  ticked figure is cited in its cell as "Fig. n". Figures are numbered in item order and
  follow the table with captions.
- **Extras:**
  - a methods paragraph, built from the same facts and editable;
  - the single-voxel composition table (Table 2): GM / WM / CSF and structures for the
    chosen voxels, with each box size.
- **Generate .docx:**
  - downloads the document;
  - also writes it to the output root as `<study>_MRSinMRS_<YYYYMMDD>[_n].docx`, never
    overwriting an earlier one;
  - saves the choices to `<study>_mrsinmrs_selection.json`.

`mrsi-mrsinmrs --use-selection` writes the same document from the command line.
