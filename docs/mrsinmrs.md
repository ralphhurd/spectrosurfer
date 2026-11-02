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
| H | P-file / DICOM / NIfTI-MRS header (field, frequency, system ID, software, coil name, NEX, TR/TE, PRESS box, FOV, matrix) |
| S | SpectroSurfer: recon manifest, the fits' `.CONTROL` and `.tab`, regional and SVS result tables |
| P | the site profile |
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

The profile is looked up in this order:
1. `--site-profile`;
2. `<out-root>/<study>_mrsinmrs_site.yaml`, a per-study override;
3. `~/.config/spectrosurfer/mrsinmrs_site.yaml`.

Protocol entries match the series description with shell patterns. Every matching entry
contributes, and the first match wins per key. So `*CHESS*` can give the water
suppression while `*sLASER*` gives the sequence.

## Limits

- The FastSurfer version is the installed one when the report is written, not
  necessarily the one that segmented the study.
- Single-voxel runs write no manifest. Their settings come from the headers, the
  `.CONTROL`/`.tab` files and the documented SVS processing.
- 4b states the gate thresholds and counts. A study-level exclusion (e.g. a rejected
  session) is the author's to add.
