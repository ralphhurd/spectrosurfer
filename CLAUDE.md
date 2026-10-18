# CLAUDE.md

## Before you do anything

**Read [`docs/recon-plan.md`](docs/recon-plan.md).** It is the settled design for
the recon integration. Its §2 findings are empirical and **should not be
re-litigated without new data** — several were expensive to establish and one
(§2.4a) already overturned an earlier plausible-but-wrong conclusion.

Start in plan mode. Ask about functional requirements; use judgement on
implementation details.

**Open work (2026-09-24; HSVD updated 2026-10-13):** `--ecc-reference smooth` is
the recon DEFAULT; joint-fit HSVD (`--remove-water`) was the default 2026-09-24 to
10-13 and is now OFF by default (simulation + V2-V8 test-retest, see the changelog) —
per-coil ECC is OFF by default since 2026-10-18 (was on 2026-09 to 10-18). Read
[`docs/session-notes/2026-09-23-ecc-reference-and-hsvd.md`](docs/session-notes/2026-09-23-ecc-reference-and-hsvd.md)
before touching `recon/ecc.py` or `recon/water_removal.py`.

## What this is

Analysis pipeline for the CNI MRSI / AC-DC shim pilot. Joins per-structure
tissue segmentation to LCModel metabolite fits and produces per-ROI,
tissue-fraction-weighted summaries. Qt (PySide6) GUI plus a batch CLI.

Currently consumes an **externally produced** LCModel CSV. The recon plan moves
reconstruction and fitting in-repo, starting from the GE P-file.

## Hard rules

- **No subject data in git.** Segmentation `.txt`, DICOM, P-files, rendered
  panels, and the generated manual are all git-ignored. Brain images were purged
  from this repo's history once already (2026-07-21); do not reintroduce them.
  The one deliberate exception is `tests/fixtures/sage/` — de-identified ECC
  regression fixtures, allowlisted explicitly in `.gitignore`.
- **`rsync` does not honour `.gitignore`.** Use the exclusion flags in
  [`docs/server_install.md`](docs/server_install.md) when copying to svid3.
- **`main` keeps the legacy CSV path green** throughout the recon work — it is
  the validation reference, not merely backward compatibility.

## Key entry points

| Area | Module |
|---|---|
| Pipeline orchestration | `src/mrsi_pipeline/pipeline.py` |
| Aggregation / gates | `src/mrsi_pipeline/analysis/aggregate.py` |
| LCModel CSV parsing | `src/mrsi_pipeline/io/lcmodel_csv.py` |
| Grid ↔ `mask_value` | `src/mrsi_pipeline/grid/reconcile.py` |
| P-file geometry | `src/mrsi_pipeline/imaging/pfile.py` |
| GUI | `src/mrsi_pipeline/ui/` |
| MATLAB port source | `reference/matlab/` (reference only, not executed) |

## Conventions worth knowing

- `mask_value` is the canonical join key; **columns are the inner loop**. Grid
  dimensions are derived per scan and are offset-invariant — do not hardcode 9×9.
- Sub-voxels are **not independent**: the grid is zero-filled, so
  `N_independent = effective_voxels / f²` where `f = zerofill / acquired matrix`.
  `f` is auto-derived from the P-file. This correction applies to SNR *and* to
  the SE of the weighted mean — never report a naïve `÷ √N`.
- LCModel's `%SD = 999` is an "undefined fit" sentinel, not a real CRLB.
- **Do not apodize.** LCModel's noise model assumes independent spectral points;
  windowing or truncation understates %SD and biases the lineshape estimate
  (§2.4a). This constraint is why ZF-ECC is interesting at all.
- Gating on the CRLB *of the metabolite under study* preferentially discards the
  cases the study is trying to detect (§3.2, Kreis). Gate on concentration-
  independent indicators.

## Running

```bash
uv run python -m mrsi_pipeline.ui.app     # GUI
uv run mrsi-pipeline --help               # CLI
uv run --extra imaging pytest -q          # full suite
```
