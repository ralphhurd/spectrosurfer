# Generating the segmentation files locally

The `<scan>_percentages_<token>.txt` files currently arrive from another site,
which runs FreeSurfer on our T1 and projects the result onto the MRSI grid. This
is the plan for doing both locally.

## The split, and why it matters

The job has two halves with very different properties:

| | half | reproducible? |
|---|---|---|
| **Stage 1** | labelled volume → per-sub-voxel fractions | **exactly** — fixed arithmetic on known geometry |
| **Stage 2** | T1 → labelled volume | **no** — different tools and versions give different labels |

That asymmetry drives everything below. Stage 1 can be *proved* correct against
the files we already have; stage 2 can only be shown to agree closely. So they
are separate steps, and stage 1 was built first.

It also means a useful intermediate exists: **if the other site sends the
labelled volume instead of the `.txt` files, stage 1 alone gives local control**
— no FreeSurfer install at all.

---

## Watching it run

`mrsi-segment` reports progress, and the GUI's Anatomy tab shows it as a bar.
It is **determinate**, parsed from FastSurfer's own log: three plane predictions
are most of the runtime (~36 s each of ~2 min), and tqdm's per-batch counter
inside each one keeps the bar moving rather than letting it sit still for 36 s
and read as a hang.

⚠️ Two of FastSurfer's log lines appear **during setup as well as at the end** —
it announces its view-aggregation device up front, and saves the *conformed*
image long before it saves a segmentation. Matched at face value they drove the
bar to 85 % in the first second, after which it fell back to 4 %. They are only
honoured once all three planes are done. Found on a real run, not in review, and
pinned by `tests/test_segment_progress.py`.

The planes come out **coronal, sagittal, axial** — not in the order one would
guess, so the stage label reports whichever plane the log names.

---

## Where the files land, and how they are found

`mrsi-segment --out-dir X` writes `<scan>_percentages_<token>.txt` into `X`, and
`mrsi-pipeline --out-dir X` looks there **first**. The study directory then holds
only the acquisition (T1, phase map, P-file) plus regions no segmentation can
supply — `middle3x3`, `UR3x3`. Regions are **merged** across the two trees, so
neither has to be complete.

Resolution order for a region, first hit wins:

1. `<out-dir>/<scan>_percentages_<token>.txt` — generated here
2. `<data-dir>/<scan>_percentages_<token>.txt` — supplied with the study
3. `<data-dir>/<scan>_percentages_<token>_external.txt` — hand-supplied
4. `<data-dir>/<scan>_<token>_reduced.txt` — legacy

⚠️ `_external` is deliberately **last, not first**. Segmentation is outside most
users' expertise, so supplying a file must always be possible — but an external
file that *overrode* a generated one would mean a stale hand-supplied list
silently outranking a fresh local segmentation. As a fallback it does the right
thing in both directions: it is used when nothing has been segmented, and it
steps aside the moment `mrsi-segment` runs, with no file to delete.

Discovery strips the suffix, so `put_external` is found as the region `put` —
not as a separate region called `put_external`.

---

## Stage 1 — the projection (built, `mrsi-segment`)

```bash
mrsi-segment --data-dir ~/Desktop/mrsi_data/testcsi_test \
             --labels /path/to/aparc+aseg.mgz
```

Writes one file per token beside the study's other inputs. See
`segmentation/project.py` for the details; the short version is that the method
was **recovered from the received files rather than guessed**:

- Every received value is an exact multiple of **1/250**, and an analysed
  sub-voxel is 5 × 5 × 10 mm = 250 mm³ against a 1 mm T1. So they count labelled
  1 mm samples on a fixed 250-point lattice and divide by 250 — nearest
  neighbour, no interpolation, no point-spread weighting.
- A *fixed* denominator rules out "T1 voxel centres inside the box": the slab is
  oblique, so that count varies (~245-255). The lattice must be defined in the
  MRSI frame.
- `subcort` = put + caud + pal + thal + nacc, excluding insula. `ins` and
  `subcort` are both **contained in** `gm`, so `gm` is *all* grey matter, not
  cortex alone. `gm + wm ≤ 1`, maximum exactly 1.000. All four relations hold
  exactly across 81 sub-voxels.

- **`csf`** (reserved, added 2026-09-26; composition only, never fitted as a
  region) covers the ventricle/CSF labels (4/5/14/15/24/31/43/44/63) **plus
  unlabelled voxels inside FastSurfer's `mask.mgz`**.
  - Why the mask: FastSurfer leaves sulcal CSF as label 0, the same as outside the
    head, so without it a cortical region's CSF is invisible. testcsi35_8's acc
    reads GM 0.553 + WM 0.269, and the missing 0.177 is sulcal CSF.
  - With the mask, `gm + wm + csf` ≈ 1 inside the brain. No other token changes.
  - With no mask beside the labels, it falls back to the labelled CSF only, and says
    so.

**Regional composition.** `<scan>_regional_results.csv` carries `gm_frac`,
`wm_frac` and `csf_frac` for each regional fit. They're weight-averaged over the
sub-voxels the fit used, with the same weights that combined the spectra, so they
describe the fitted spectrum.
- Studies projected before 2026-09-26 have no `csf` file, so `csf_frac` stays empty
  until re-projected with `mrsi-segment --labels …` (seconds per series).

**Still unverified**, because it needs their volume: the exact membership of
`gm`/`wm`, and the boundary convention (a label edge landing on a sample plane
counts as inside — an edge sub-voxel could differ by 1/250 with nothing else
wrong). The six ROI tokens are unambiguous.

---

## Stage 2 — the segmentation ✅ **DEMONSTRATED 2026-08-11**

**The whole local chain works end to end**: raw T1 → FastSurfer → `mrsi-segment`
→ `.txt`. Not planned any more — run.

```bash
# T1 DICOM -> NIfTI (our own loader; no dcm2niix). Affine round-trips exactly.
# FastSurfer, segmentation only -- no FreeSurfer licence, no GPU:
PYTHONPATH=$PWD .venv/bin/python FastSurferCNN/run_prediction.py \
    --t1 T1_raw.nii.gz --sid testcsi53 --sd out --device cpu --threads 18
mrsi-segment --data-dir ~/Desktop/mrsi_data/testcsi_test \
    --labels out/testcsi53/mri/aparc.DKTatlas+aseg.deep.mgz
```

**Cost: under 2 minutes on CPU** (three planes at ~36 s each), 18 threads, no
licence, no GPU. Install is a clone plus torch; `requests` is needed and not in
`requirements.txt`.

### It reproduces their volume closely

FastSurfer on the raw T1 against the `aparc+aseg.mgz` they sent, aligned in RAS:

| | thal | caud | put | pal | nacc | ins | WM |
|---|---|---|---|---|---|---|---|
| Dice | 0.936 | 0.927 | 0.923 | 0.898 | 0.866 | 0.868 | **0.969** |
| volume ratio | 1.016 | 0.965 | 0.939 | 1.054 | 1.049 | 0.888 | — |

Insula is the weakest, exactly as the DK-vs-DKT risk predicted — the one cortical
structure, not the five subcortical.

> ⚠️ **Two FreeSurfer-family volumes of the same image need not share a grid.**
> Their conform origin and FastSurfer's differ by **1 mm in A and S** — one
> voxel, identical rotation. Comparing voxel-wise without checking cost 4-6 Dice
> points (insula 0.69 → 0.87). **Always compare in RAS.**

### 🔑 And this proves the `.txt` files came from a different input

Both volumes pushed through the *same* projection. The two segmentations agree
with **each other** far better than either agrees with the received `.txt`:

| | `nacc` | `caud` |
|---|---|---|
| their `.mgz` → vs `.txt` | 0.081× | 1.414× |
| our FastSurfer → vs `.txt` | 0.090× | 1.473× |
| **the two against each other** | **0.0007 mean diff** | **0.0033** |

Across all nine tokens the two projections correlate **0.989-0.999**. Two
independent segmenters — different software, different atlas — landing within
0.1 % of each other on accumbens while the received files sit an order of
magnitude away.

⟹ **The `.txt` files cannot have come from either volume.** Whatever produced
them differs *upstream of the segmentation* — consistent with the resliced-input
hypothesis. ❌ This also kills the **FreeSurfer-version** explanation: a version
difference cannot produce a 12× discrepancy on accumbens when two genuinely
different tools agree to 0.1 %.

⚠️ **Do not lean on `nacc` either way.** It is 883 voxels; the two projections
agree on its *total* to 0.1 % but correlate only 0.789 spatially, because a
handful of small fractions dominate.

## 🔍 testcsi25 explains the testcsi53 mismatch — obliquity, via *their* pipeline

Running the same chain on the **non-oblique** legacy study is the control that
identifies the cause.

| | testcsi53 (oblique **13.53°**) | testcsi25 (**0°**) |
|---|---|---|
| `nacc` ours ÷ theirs | **0.081×** | **1.387×** |
| `caud` | 1.414× | 0.932× |
| `put` | 0.904× | 1.131× |
| `thal` | 1.008× | 1.043× |
| correlations | 0.868-0.990 | **0.972-0.997** |

**On the non-oblique study our chain reproduces their files well** — every
structure within ~±13 % bar accumbens. On the oblique one accumbens is out by
12×.

⟹ 🔑 **The obliquity mattered after all — not in *our* projection, which handles
it, but in *theirs*, by forcing a reslice upstream.** Their projection appears to
need axis-aligned data, so an oblique prescription requires a resliced T1 while a
non-oblique one does not; the reslice interpolates, and segmentation of an
interpolated volume degrades small structures. That is exactly the split
observed, and it gives RH's reslice hypothesis a mechanism.

Corroborating: their quantisation is **not consistent between studies** —
testcsi53 is a clean N = 250, while **no fixed N up to 2000** explains
testcsi25's values — and testcsi25 still uses the older
`_subvoxel_value_selection` format. Different scripts, different eras, and only
the oblique one shows the damage.

## ✅ The lists were regenerated 2026-08-11 — and the endpoints barely move

Paired test, same LCModel fits, only the tissue files swapped. Change in the
reported `metab/(Cre+PCr)` over NAA/Glu/GPC+Pch/MYO:

| study | median | 90th pct | max |
|---|---|---|---|
| testcsi53 | **0.0 %** | 3.1 % | 3.7 % |
| testcsi25 | 2.0 % | 4.7 % | 7.4 % |

🔑 **Fractions differ by up to 12×; endpoints move by a few per cent.** The
tissue-weighted mean weights by fraction, so a structure's ratio is dominated by
sub-voxels solidly inside it — exactly where the two segmentations agree
(interior error 0.01-0.03). Disagreement lives at partial-volume edges, which
carry little weight.

⚠️ **And `nacc` never mattered**: it has **0.2 effective voxels on testcsi53 and
0.0 on testcsi25** — below the tissue gate either way. The 12 × discrepancy that
drove much of this investigation **affects no reported number**. `caud` is the
one to watch (0.7 → 1.5 effective voxels, Gln −10.8 %), but at ~1 effective voxel
it is barely measured on that study regardless.

**What was written**, with the received files preserved:

```
mrsi_data/<study>/received_from_site/    <- everything they sent, untouched
mrsi_data/<study>/*_percentages_*.txt    <- ours, from FastSurfer on the raw T1
```

The **geometric** masks (`all`, `middle3x3`, `UR3x3`, `center3x3`) are *not*
segmentation-derived and were kept as-is. All four recovered conventions still
hold exactly on the new files: `gm + wm ≤ 1` (max 1.000), `subcort` = sum of its
five parts (max diff 0.0000), `ins ⊆ gm`.

⚠️ **Scope:** one subject per prescription type, at the default tissue threshold
of 0.1. A structure sitting mostly at partial volume in another subject could
move more than these did.

## Stage 2 — the original plan (kept for the reasoning)

### Tool: FastSurfer, segmentation-only

`recon-all` is the reference but costs many hours per subject. FastSurfer's
segmentation module is the practical choice:

- **No FreeSurfer licence.** Verified against their docs: the licence is required
  only for the *surface reconstruction* stream, which we do not need. The
  segmentation modules run independently.
- **It produces insula.** Its DKT parcellation covers cortex, so all six of our
  tokens come from one run. Plain `aseg`-only tools (SynthSeg, FSL FIRST) give
  the five subcortical structures but no insula.
- Output: `mri/aparc.DKTatlas+aseg.deep.mgz`, which is what `mrsi-segment`
  consumes.

### Hardware, and the GPU question

FastSurfer's documented devices are `--device cpu` and `--device cuda`. **There
is no GPU path on our current hardware:**

- The Mac's 20 GPU cores are **Metal**, and MPS is not a supported FastSurfer
  device. Worse, the recommended macOS install is containerised, and Docker on
  macOS cannot pass through the Metal GPU at all — so a container is CPU-only
  regardless.
- svid3 has no NVIDIA GPU.

**Run it on the Mac, on CPU**: 18 cores and 48 GB against svid3's 6 and 31. The
advantage is core count, not graphics. Roughly 5 minutes is documented for CUDA;
CPU is unstated, plausibly tens of minutes on 18 cores.

> **Keep the device a parameter, not a constant.** Any wrapper must pass
> `--device` through so a CUDA host can be adopted later with no code change and
> no revalidation. This is the one forward-looking constraint on stage 2's
> design; everything else is CPU-shaped today.

Forcing `--device mps` is technically possible — it is PyTorch underneath — but
unsupported backends fail by falling back silently or producing subtly different
tensors. For a job that runs **once per subject**, a segmentation you cannot
trust is worse than one that took an hour. Not recommended.

### Steps

1. **T1 DICOM → NIfTI.** We already load the DICOM series into a `Volume` with a
   RAS affine (`imaging/dicom.py`), so `nibabel` can write the NIfTI directly —
   no `dcm2niix` dependency. ⚠️ Verify the written volume's affine round-trips:
   a geometry error here displaces everything downstream silently.
2. **Run FastSurfer seg-only**, device parameterised.
3. **Project** with `mrsi-segment` (stage 1, done).
4. **Validate** (below).

### Risks, in the order they are likely to bite

1. **Label ids.** FastSurfer's docs do *not* state that the DKT output uses
   standard FreeSurfer ids, and our label sets assume they do (insula 1035/2035,
   subcortical 10-13/49-52). **Check which ids actually appear in the output
   volume before trusting a batch.** A token matching zero voxels is the
   signature; a diagnostic that warns on this is the first small task.
2. **DKT vs DK.** The other site most likely used `aparc+aseg`
   (Desikan-Killiany); FastSurfer produces DKT. Insula exists in both but
   boundaries differ, so **disagreement will concentrate in `ins`** and not in
   the five `aseg` structures. Measure it separately rather than pooling.
3. **RAS alignment.** FreeSurfer conforms to 256³ at 1 mm but preserves scanner
   RAS via `c_ras`, so volumes should align with the P-file prescription without
   registration. A tool that re-origins the volume would displace the projection
   silently — check a known structure lands on the anatomy.

---

## Validation

**If the other site sends their volume**, the test is exact: run `mrsi-segment`
on it and reproduce their six files **to the last digit**. Any difference isolates
a convention (boundary handling, gm/wm membership) rather than leaving us
guessing.

### 📥 Their volume arrived 2026-08-11 — the exact test does NOT pass, and the
### geometry is not why

`~/Desktop/aparc+aseg.mgz` for testcsi53: 256³ conformed, standard FreeSurfer
ids, all six tokens present, 68 cortical labels.

**What the projection gets right** — this is the load-bearing part:

| check | result |
|---|---|
| correlation with their files, six ROI maps | **0.971** |
| total labelled volume, ours ÷ theirs | **0.972** |
| orientation / grid ordering | identity beats every flip and transpose by **5×** |
| interior-voxel error | **0.01-0.03** |

A wrong lattice, wrong frame, wrong `mask_value` order or a misaligned volume
could not produce that. **Stage 1's geometry is sound and usable now.**

**What does not match**, and it is not edges:

* **`nacc` = 0.081 of theirs** — we find almost no accumbens. A tiny structure at
  the slab edge; this is a definition difference, not a shift.
* **`caud` = 1.41 of theirs** — 41 % *more* caudate, the opposite direction.
* Partial-volume edge error 0.07-0.12 against 0.01-0.03 in interiors.

❌ **Obliquity ELIMINATED as the cause** (RH's hypothesis, and the best remaining
geometric one). The prescription is tilted **13.53°** about R, which shears a
10 mm slab by **2.4 mm** — easily enough to matter. But re-projecting with
axis-aligned boxes, i.e. pretending their script ignored the tilt, moves the mean
disagreement only **0.0164 → 0.0159**, split 4-2 across tokens with no consistent
direction. Had they ignored a 13.5° tilt the axis-aligned version would match
*dramatically* better.

⟹ Geometry is eliminated on four fronts, so the residual is **the segmentation
itself**: a structure nearly absent in one and another 41 % larger is the
signature of different label boundaries — a different FreeSurfer run or version —
not a different projection.

### ✅ CONFIRMED: the `.txt` files came from a **resliced** T1

**RH confirmed this with the other site on 2026-08-13.** It is no longer an
inference from the numbers — it is the answer, and it closes the investigation
below. Everything from here down is the reasoning that got there, kept because
it records which tests discriminate and which do not.

Two consequences worth carrying forward:

* **The `.mgz` and the `.txt` are from different input images.** The volume they
  sent was segmented from the raw T1 (proven by the contrast-under-shift test
  below); the `.txt` files were not. So the two were never comparable, and no
  amount of re-projecting the `.mgz` could have reproduced the `.txt`.
* **This is why the oblique study disagreed and the orthogonal one did not.**
  An orthogonal prescription needs no reslice, so testcsi25 went through their
  pipeline essentially unresliced and reproduced well; testcsi53 did not.

⟹ Locally generated lists are the correct ones for both studies, and the
[raw-vs-resliced answer](#which-t1-should-freesurfer-get-raw-or-resliced) is a
confirmed requirement rather than a precaution.

### The reasoning that led there (hypothesis, 2026-08-11)

RH, 2026-08-11: the FreeSurfer run behind the `.txt` files may have been done on
a **resliced** T1 rather than the raw acquisition — that reslice exists on their
Flywheel server but is probably not part of the standard archive, so the `.mgz`
they sent may be from a *different input image* than the `.txt`.

**This fits the evidence better than a version difference.** Reslicing
*interpolates*, and segmenting an interpolated volume moves boundaries and hits
**small structures hardest** — which is precisely the pattern: geometry sound,
interiors 0.01-0.03, but `nacc` at 0.081× and `caud` at 1.41×. It would also
make their 250-count **axis-aligned in the resliced frame**, consistent with
obliquity showing no effect.

⚠️ **It is not distinguishable from "different FreeSurfer version" by the numbers
we have** — both predict *same geometry, different labels*. It needs a test.

**Tests that would separate them, cheapest first:**

1. ✅ **DONE — the `.mgz` aligns with the RAW T1, decisively.** Sampling T1
   intensity under small rigid shifts, WM-vs-ventricle contrast peaks at
   **4.715 at zero shift** and falls away sharply and symmetrically (2.90 at
   2 mm S, 2.50 at 2 mm I, 1.92/2.23 at ±4 mm A/P). A misregistered volume
   cannot produce a peak that sharp centred on zero. ⟹ **that volume was
   segmented from this T1, in native scanner RAS, with no reslice.**

   ⚠️ A first attempt compared *centroids* and showed a spurious 25 mm offset —
   the T1's threshold mask includes skull, scalp and neck across 172 slices
   while the labels are brain-only. Contrast-under-shift is immune to that;
   **do not use centroid overlap for this.**

   ⟹ So the `.mgz` is **not** the resliced one. If the `.txt` did come from a
   resliced run, then this volume is simply **from a different run than the
   `.txt`** — the "not a matched pair" case, with the reslice explaining why the
   two runs differ. RH's instinct survives; what is excluded is that the volume
   *in hand* is the resliced one.
2. ▶️ **Ask for the `.mgz` that sits beside the `.txt` files in the same run.**
   Now the single highest-value request rather than one of three: it settles the
   question outright, and if it is conformed from a resliced source its labels
   should differ from this one **in the same structures and the same direction**.
3. **Ask which FreeSurfer version** — still unanswered.

---

## Which T1 should FreeSurfer get: raw or resliced?

**Raw**, and for this data the case is unusually clean.

The T1 is 1 mm isotropic with direction cosines **exactly 0° off the scanner
axes** — measured, not assumed. FreeSurfer's `conform` wants precisely that:
256³, 1 mm, axis-aligned. So 256×256×172 → 256³ is a **pad and reorder, not a
resample**; the raw input is interpolated **zero** times before segmentation.

Reslicing costs two things:

* **You interpolate twice.** FreeSurfer conforms internally regardless — visible
  here, a 172-slice input coming back 256³. A resliced input is interpolated by
  the reslice *and* by conform.
* **Interpolation hurts exactly what broke.** It smooths boundaries and
  correlates noise, and FreeSurfer's intensity normalisation and boundary
  detection are tuned for acquired data. **Small structures suffer most** — the
  signature in the mismatch (interiors 0.01-0.03 fine, `nacc` 0.081×,
  `caud` 1.41×).

🔑 **And the reslice is unnecessary here.** Its only purpose is to make an
*axis-aligned* projection possible. `mrsi-segment` samples its lattice in the
MRSI frame and maps through the affine, handling the 13.53° obliquity by
construction. Reslicing to serve the projection would degrade the segmentation
to solve a problem we do not have.

⟹ **Run FreeSurfer on the raw T1 and project with the oblique-aware code:** zero
interpolations before segmentation, one deliberate nearest-neighbour lookup at
projection. If their `.txt` came from a resliced run, our numbers are not merely
*different* from theirs but **better founded**.

▶️ **The question that decides the next move:** was this `.mgz` produced by the
**same run** — and from the **same input image** — as the `.txt` files? If it was regenerated later, everything above
is explained and the exact test needs a *matched pair*. If it is the same run,
their projection differs from ours in a way geometry cannot explain, and the next
step is to ask what their script actually does rather than keep inferring.

**For a locally-generated segmentation, exact agreement is not the criterion** —
a different tool will label differently, and that is expected rather than a
defect. The question that matters is downstream:

> Do the reported ROI metabolite ratios move materially when the tissue
> fractions come from our segmentation instead of theirs?

So the acceptance test is a **paired comparison of the endpoints**, not of the
fractions: run `mrsi-pipeline` twice on the same LCModel fits, once with each set
of `.txt` files, and compare per-ROI `metab/(Cre+PCr)`. Fractions are the
mechanism; the endpoints are the result. Report both, but judge on the endpoints.

---

## Open questions for the other site

Cheap to ask, and each sharpens the plan:

1. ~~Can they send `aparc+aseg.mgz` (or `aseg.mgz`) for a study we already
   have?~~ **Asked 2026-08-11; awaiting reply.** That alone unlocks the exact
   test above, so it gates stage 2 rather than running alongside it.
2. Which FreeSurfer version do they run?
3. Does their script count 250 samples per sub-voxel, as the 1/250 quantisation
   implies?
