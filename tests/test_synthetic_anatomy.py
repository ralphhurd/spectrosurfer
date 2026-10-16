"""Placement of template anatomy in a scanner frame (synthetic study)."""
from __future__ import annotations

import numpy as np

from mrsi_pipeline.synthetic.anatomy import (ANCHOR_LABELS, label_centroids, place,
                                             rigid_offset, similarity_transform)


def test_similarity_transform_recovers_a_known_one():
    rng = np.random.default_rng(1)
    src = rng.normal(0, 40, size=(12, 3))
    truth = rigid_offset((5, -12, 30), (8, -4, 15)).copy()
    truth[:3, :3] *= 0.93
    dst = (np.c_[src, np.ones(12)] @ truth.T)[:, :3]
    np.testing.assert_allclose(similarity_transform(src, dst), truth, atol=1e-9)


def test_place_on_label_volumes():
    """Blobs at the anchor labels' positions in one frame, moved into another."""
    rng = np.random.default_rng(2)
    shape = (60, 60, 60)
    mni = np.zeros(shape, np.int32)
    centres = {}
    for name, lab in ANCHOR_LABELS.items():
        c = rng.integers(8, 52, size=3)
        mni[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2, c[2] - 1:c[2] + 2] = lab
        centres[name] = c
    mni_aff = np.diag([2.0, 2.0, 2.0, 1.0])
    mni_aff[:3, 3] = -60
    move = rigid_offset((10, 4, -6), (3, -2, 5))
    subject_aff = move @ mni_aff               # same voxels, a different scanner frame
    p = place(mni, mni_aff, mni, subject_aff)
    np.testing.assert_allclose(p.transform, move, atol=1e-9)
    assert p.rms_mm < 1e-6 and abs(p.scale - 1) < 1e-9
    assert set(label_centroids(mni, mni_aff)) == set(ANCHOR_LABELS)


def test_stage_t1_accepts_nifti(tmp_path):
    """FastSurfer can be handed a NIfTI T1 directly; its affine is untouched."""
    nib = __import__("pytest").importorskip("nibabel")
    from mrsi_pipeline.segmentation.fastsurfer import stage_t1

    aff = rigid_offset((1, 2, 3), (4, 5, 6))
    for name in ("t1.nii.gz", "t1.nii"):
        src = tmp_path / name
        nib.save(nib.Nifti1Image(np.ones((3, 4, 5), np.float32), aff), src)
        out = stage_t1(src, tmp_path / "seg" / f"staged_{name}.nii.gz")
        np.testing.assert_allclose(nib.load(out).affine, aff, atol=1e-6)
