"""Every FastSurfer label -> a tissue class -> a truth (RH, 2026-10-16).

FastSurfer (``aparc.DKTatlas+aseg.deep``) labels ~96 structures, far more than
any study's ROIs, and all of them are part of the phantom. Rather than give each
its own chemistry, each label maps to a tissue **class** (:data:`CLASSES`), and
each class to a truth (:mod:`.truth_model`). A structure gets its own truth only
through an explicit override, where real data exist for it.

* Unlabelled voxels (0) inside the brain mask are sulcal CSF, as
  :func:`mrsi_pipeline.segmentation.project.mark_sulcal_csf` treats them;
  outside it they are non-brain (scalp, skull), the source of out-of-band lipid.
* A label this table does not know stops the build (:func:`classify`), so a new
  FastSurfer version or an unexpected structure is noticed, never defaulted.
* ``FLAGGED`` labels are classed by approximation (cerebellum, brainstem, ventral
  DC, choroid plexus) and reported as such; none lies in a cortical slab.
"""
from __future__ import annotations

import numpy as np

CORTICAL_GM, WM, SUBCORTICAL_GM, CSF, NON_BRAIN = (
    "cortical_gm", "wm", "subcortical_gm", "csf", "non_brain")
CLASSES = (CORTICAL_GM, WM, SUBCORTICAL_GM, CSF, NON_BRAIN)

#: aseg labels (FreeSurferColorLUT ids) by class.
_ASEG = {
    WM: (2, 41, 77),                                   # cerebral WM L/R, WM hypointensities
    SUBCORTICAL_GM: (10, 49, 11, 50, 12, 51, 13, 52,   # thalamus, caudate, putamen, pallidum
                     17, 53, 18, 54, 26, 58, 28, 60),  # hippocampus, amygdala, accumbens, ventral DC
    CSF: (4, 43, 5, 44, 14, 15, 24, 31, 63),           # ventricles, CSF, choroid plexus
}
#: Approximations, reported as such.
FLAGGED = {7: WM, 46: WM, 16: WM,                     # cerebellar WM, brainstem
           8: CORTICAL_GM, 47: CORTICAL_GM,           # cerebellar cortex
           28: SUBCORTICAL_GM, 60: SUBCORTICAL_GM,    # ventral DC (mixed GM/WM)
           31: CSF, 63: CSF}                          # choroid plexus
#: The five structures with their own (subcortical) truth where data exist.
SUBCORTICAL_FIVE = {"thal": (10, 49), "caud": (11, 50), "put": (12, 51), "pal": (13, 52),
                    "nacc": (26, 58)}


def class_of(label: int) -> str:
    """The class of one non-zero FastSurfer label; raises on an unknown one."""
    label = int(label)
    if 1000 <= label < 1100 or 2000 <= label < 2100:   # DKT cortical parcels, L / R
        return CORTICAL_GM
    if label in FLAGGED:
        return FLAGGED[label]
    for cls, ids in _ASEG.items():
        if label in ids:
            return cls
    raise KeyError(f"FastSurfer label {label} is not in the synthetic label table "
                   "(synthetic/labels.py); add it rather than letting it default")


def classify(labels: np.ndarray, brain_mask: np.ndarray | None = None) -> np.ndarray:
    """Per-voxel class index into :data:`CLASSES` for a label volume.

    0 inside ``brain_mask`` -> CSF (sulcal); 0 outside -> non-brain. Without a
    mask, 0 is non-brain.
    """
    labels = np.asarray(labels)
    out = np.full(labels.shape, CLASSES.index(NON_BRAIN), np.int8)
    for lab in np.unique(labels):
        if lab == 0:
            continue
        out[labels == lab] = CLASSES.index(class_of(lab))
    if brain_mask is not None:
        out[(labels == 0) & np.asarray(brain_mask, bool)] = CLASSES.index(CSF)
    return out


def flagged_present(labels: np.ndarray) -> list[int]:
    return sorted(int(x) for x in np.unique(labels) if int(x) in FLAGGED)
