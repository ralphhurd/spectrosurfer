"""What tissue is in the PRESS box.

The single-voxel counterpart of
:func:`~mrsi_pipeline.segmentation.project.project_study`, and deliberately the
same measurement: both sample a box on the same 1 mm lattice, in the acquisition
frame, and count labels. An SVS composition and an MRSI sub-voxel composition
are therefore comparable without a correction factor — which matters, because
comparing the two is the reason these acquisitions exist.

The output shape is different, and that is the only difference. MRSI writes one
file per region holding a fraction per sub-voxel; a single voxel has no grid, so
one file holds every region's fraction for the one box.

⚠️ **An SVS box and an MRSI macro block are not the same volume.** In the
example study the box is 13x13x10 mm (1.69 mL) against 15x15x10 mm (2.25 mL) for
a 3x3 block, and the MRSI point-spread function is wider than its nominal voxel
(Fermi FWHM 1.47 acquired voxels), so its effective volume is larger still. That
is why this reports composition rather than asserting equivalence: the numbers
are what let a comparison be interpreted, not decoration.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..imaging.dicom import Volume
from ..imaging.pfile import MRSIGeometry
from ..segmentation.project import (CSF_LABELS, SULCAL_CSF_LABEL, default_label_sets,
                                   fractions, sample_box)

#: Above this, flag the voxel as **at risk**. ⚠️ Context, not a cause.
#:
#: Prefer :data:`~mrsi_pipeline.svs.recon.PWS_LINESHAPE_WARN`, which measures the
#: failure directly (residual water linewidth ÷ reference linewidth: 1.00 at the
#: clean voxel, 2.06 at caudate). CSF fraction is a proxy, and a demonstrably
#: poor one — the MRSI region over the same caudate is 36 % CSF and fits all five
#: metabolites. A high CSF fraction says "this placement is difficult"; it does
#: not say the fit is wrong.
#:
#: Kept because it is anatomical and available before any spectrum is fitted,
#: which makes it useful at prescription time. 🔑 This is the measured explanation
#: for single-voxel spectroscopy being unreliable in **caudate** — the structure
#: borders the lateral ventricle, so a 13 mm box cannot avoid it. In the example
#: study the caudate voxel is 12.1 % ventricle and the putamen/pallidum voxel is
#: 0.0 %, and it is the caudate one whose fit degrades (LCModel FWHM 0.186 ppm
#: against 0.067, with three metabolites failing at 999 %SD).
#:
#: ⚠️ **The mechanism is NOT settled, and CSF fraction alone does not explain
#: it.** The MRSI region covering the same caudate (``UR3x3``) is **36.3 %** CSF
#: — three times svs9's 12.1 % — and fits all five metabolites. So a CSF load
#: that wrecks a single voxel is tolerated by MRSI over the same anatomy.
#:
#: An earlier version of this note blamed chemical shift displacement, on the
#: grounds that it is "a large fraction of a 13 mm voxel and a small fraction of
#: the 45x50 mm PRESS box". **That is false**: the displacement *fraction* is
#: ``df/BW`` and does not depend on box size at all. Measured from the header
#: (RF bandwidths 8000/12000 Hz, water-NAA 343.8 Hz) it is 4.3 % / 2.9 % for
#: BOTH, i.e. 0.56 mm for the 13 mm voxel and 1.9 mm for the 45 mm box — larger
#: in absolute terms for MRSI.
#:
#: 🔑 The MRSI **is this sequence with phase encodes added** — every RF parameter
#: is byte-identical in the two headers (flip angles, bandwidths, slice
#: thickness, centre, spectral width). So every RF-dependent effect is produced
#: by the same pulses in both arms and cannot by itself explain a difference
#: between them. What is left is how the analysed volume is *defined*: by the
#: frequency-selective RF box in SVS, and by **phase encoding** in MRSI. Phase
#: encoding is not frequency-selective, so an MRSI sub-voxel is
#: displacement-free and rejects out-of-volume signal spatially, where SVS must
#: cancel it by phase cycling. See ``docs/svs.md``; the residual water is the
#: fingerprint either way (2.78 % here against 1.90 %).
CSF_WARN_FRACTION = 0.05

#: Tokens that name a structure, as opposed to the aggregates (``subcort``,
#: ``gm``, ``wm``, ``csf``) that describe tissue class. Disjoint, so summable.
NAMED_STRUCTURES = ("thal", "caud", "put", "pal", "nacc", "ins",
                    "hippo", "amyg", "acc", "pcc",
                    "rmidfront", "cmidfront", "supfront")

#: Below this, say the vocabulary does not cover the voxel rather than leaving
#: it to be inferred from a column of zeros.
#:
#: ⚠️ The failure this exists for is not a blank file, it is a CONFIDENT one. A
#: voxel prescribed on hippocampus came back reading ``thal 0.015`` — a real
#: sliver of overlap, in the same format and with the same authority as the 0.74
#: that means "this IS the thalamus". Skimming a batch, a reader sees a named
#: structure and moves on. A prompt to look, not a verdict: the number is the
#: fact and the threshold only decides when it speaks up.
NAMED_WARN_FRACTION = 0.05

#: Tissue-class totals, always written whatever their value, **always these four
#: and always in this order, as the first four rows after the header**.
#:
#: 🔑 That is a positional guarantee, not a formatting preference. The named
#: structures below them come and go with the anatomy — a hippocampus voxel and
#: a putamen voxel share no structure rows at all — so row *n* means nothing in
#: general. These four are the part a reader or a script can index into.
#:
#: A ``csf`` row that vanished when it fell below the trace threshold would be
#: worse than useless: it is the number :data:`CSF_WARN_FRACTION` is about, and
#: a reader who did not find it could not tell whether it was small or simply
#: not measured. ``subcort`` at 0.000 likewise says "no basal ganglia here",
#: which is an answer.
#: ``csf_ventricular`` (added 2026-09-26) goes AFTER ``subcort`` so the first
#: four rows keep the positions downstream code may index by.
ALWAYS_REPORTED = ("gm", "wm", "csf", "subcort", "csf_ventricular")

#: Named structures below this are left out of the file. A 13-row block in which
#: nine rows read 0.000 buries the two that matter; the box clips a corner of
#: half the brain and almost none of it is the target.
#:
#: ⚠️ Nothing is lost quantitatively: :func:`named_total` is computed over the
#: FULL composition, so the trace content is still accounted for and the shown
#: structures sum to no more than it. If those two disagree, the difference is
#: the structures omitted here.
TRACE_FRACTION = 0.01


def named_total(composition: dict[str, float]) -> float:
    """How much of the voxel any named structure accounts for."""
    # Manual ROIs (roi_<name>, segmentation.manual_roi) are named structures too.
    return float(sum(composition.get(t, 0.0) for t in NAMED_STRUCTURES)
                 + sum(v for t, v in composition.items() if t.startswith("roi_")))


def coverage_note(composition: dict[str, float]) -> str:
    """What the vocabulary can and cannot say about this voxel, or ``""``."""
    total = named_total(composition)
    if total >= NAMED_WARN_FRACTION:
        return ""
    named = {t: composition.get(t, 0.0) for t in NAMED_STRUCTURES}
    biggest = max(named, key=named.get)
    detail = (f"the largest is {biggest} at {named[biggest]:.1%}"
              if named[biggest] > 0 else "every named structure is 0.0%")
    return (f"no named structure covers this voxel: {total:.1%} in total, "
            f"{detail}. It is {composition.get('gm', 0.0):.0%} gm / "
            f"{composition.get('wm', 0.0):.0%} wm, so the label vocabulary "
            f"most likely does not include what it was aimed at")


def compose(
    labels: Volume,
    geom: MRSIGeometry,
    *,
    label_sets=None,
    sample_mm: float = 1.0,
) -> dict[str, float]:
    """``token -> volume fraction`` for the PRESS box of ``geom``.

    Sampled once and every token derived from that one lattice, so the tokens
    stay exactly consistent with each other — ``subcort`` equals the sum of its
    five parts to the last digit rather than to rounding.
    """
    label_sets = dict(label_sets or default_label_sets())
    # Two CSF numbers. ``csf`` is ALL of it -- the labelled ventricle/CSF plus
    # sulcal CSF (unlabelled in FastSurfer, marked by mark_sulcal_csf when the
    # brain mask is available) -- and is what the water scaling needs: sulcal CSF
    # carries water too. ``csf_ventricular`` is the labelled part only, which is
    # what CSF_WARN_FRACTION was calibrated on (caudate against the ventricle);
    # keyed on total CSF it would fire on every cortical voxel (9-13 % sulcal).
    label_sets.setdefault("csf", CSF_LABELS | {SULCAL_CSF_LABEL})
    label_sets.setdefault("csf_ventricular", CSF_LABELS)
    sampled = sample_box(
        labels, geom.press_center, geom.row_dir, geom.col_dir, geom.normal,
        tuple(float(v) for v in geom.press_size), sample_mm,
    )
    row = sampled[None, :]
    return {token: float(fractions(row, ids)[0]) for token, ids in label_sets.items()}


def scaling_fractions(composition: dict[str, float], roi_tokens=()) -> dict[str, float]:
    """The gm/wm/csf the WATER SCALING uses: labelled CSF only; sulcal counts as GM.

    ``csf`` in the composition is all CSF -- FastSurfer's labelled ventricle/CSF plus
    the unlabelled voxels inside its brain mask (``mark_sulcal_csf``). Tested against
    the single voxels on 2026-09-30 (``GUI_output/svs_tcr_review/csf_rule_test.md``):
    the sulcal part does NOT dilute the metabolite signal as metabolite-free CSF must
    (within a target: +0.2 +/- 1.6 mM per unit fraction vs about -8 expected), even the
    part that is dark on T1, so correcting for it inflated tCr in CSF-rich voxels
    (reported tCr tracked CSF, Spearman +0.56). Counting only the labelled CSF cut the
    cohort's tCr spread from 17 % to 11 % and removed the CSF dependence (RH chose this,
    "option 2"). The sulcal fraction stays in the composition file as information.

    A composition without ``csf_ventricular`` (written before 0.10.0, when ``csf`` was
    labelled-only) is used as it is.
    """
    out = {t: float(composition.get(t, 0.0)) for t in ("gm", "wm", "csf")}
    # Manual ROIs with their own water content, when the box holds any (they
    # override FastSurfer, so they are disjoint from gm/wm/csf).
    for t in roi_tokens:
        if composition.get(t, 0.0) > 0.0:
            out[t] = float(composition[t])
    if "csf_ventricular" in composition:
        labelled = float(composition["csf_ventricular"])
        out["gm"] += max(0.0, out["csf"] - labelled)
        out["csf"] = labelled
    return out


def volume_ml(geom: MRSIGeometry) -> float:
    """PRESS box volume in mL, from its own prescribed dimensions."""
    return float(np.prod(np.asarray(geom.press_size, dtype=float)) / 1000.0)


def write_composition(path: str | Path, composition: dict[str, float],
                      geom: MRSIGeometry, *, sample_mm: float = 1.0) -> Path:
    """One CSV per voxel: a row per region, plus the geometry that produced it.

    The box dimensions travel with the fractions on purpose. A fraction is
    meaningless for comparison without the volume it is a fraction *of*, and
    that is exactly the thing that differs between an SVS voxel and the MRSI
    block it is being compared with.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = np.asarray(geom.press_size, dtype=float)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["region", "fraction"])
        # The four tissue classes first, in a fixed order, so the head of the
        # file is the same shape for every voxel and can be indexed into.
        for token in ALWAYS_REPORTED:
            writer.writerow([token, f"{composition.get(token, 0.0):.6f}"])
        # Then whichever structures are actually present, alphabetically.
        for token, value in sorted(composition.items()):
            if token in ALWAYS_REPORTED or value <= TRACE_FRACTION:
                continue
            writer.writerow([token, f"{value:.6f}"])
        writer.writerow([])
        # Written for every voxel, not only the ones that trip the threshold:
        # a group analysis needs the number for all of them to filter on, and a
        # field that appears only on failures is one nobody's reader parses.
        writer.writerow(["named_total", f"{named_total(composition):.6f}"])
        writer.writerow(["box_mm", "x".join(f"{v:g}" for v in size)])
        writer.writerow(["volume_ml", f"{volume_ml(geom):.3f}"])
        writer.writerow(["sample_mm", f"{sample_mm:g}"])
        writer.writerow(["center_ras", " ".join(f"{v:.2f}" for v in geom.press_center)])
    return path
