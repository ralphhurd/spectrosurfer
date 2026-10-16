"""Real anatomy (MNI152 2009c) placed in a template session's scanner frame.

The synthetic study's T1 is the public MNI152 NLin2009cAsym template, segmented
once with FastSurfer. To sit where a real cortical MRSI slab expects a brain, it
is moved into the template session's scanner frame by a **similarity transform**
(rotation, isotropic scale, translation) fitted to matched label centroids: the
template's own FastSurfer labels are already in scanner RAS, the MNI labels in
template space. No image registration, and nothing of the template subject's
image is used -- only the centroids, i.e. where its brain sat.

A retest session moves the anatomy again by a small rigid offset
(:func:`rigid_offset`), standing in for repositioning.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: FastSurfer (aparc.DKTatlas+aseg) labels whose centroids anchor the placement:
#: spread through the volume so rotation is determined, and robust to
#: segmentation detail. Left/right pairs count separately.
ANCHOR_LABELS: dict[str, int] = {
    "L caudal anterior cingulate": 1002, "R caudal anterior cingulate": 2002,
    "L rostral anterior cingulate": 1026, "R rostral anterior cingulate": 2026,
    "L posterior cingulate": 1023, "R posterior cingulate": 2023,
    "L superior frontal": 1028, "R superior frontal": 2028,
    "L precuneus": 1025, "R precuneus": 2025,
    "L lateral occipital": 1011, "R lateral occipital": 2011,
    "L superior temporal": 1030, "R superior temporal": 2030,
    "L lateral ventricle": 4, "R lateral ventricle": 43,
    "L thalamus": 10, "R thalamus": 49,
    "L putamen": 12, "R putamen": 51,
    "brainstem": 16,
}


def label_centroids(labels: np.ndarray, affine: np.ndarray,
                    ids: dict[str, int] = ANCHOR_LABELS) -> dict[str, np.ndarray]:
    """RAS centroid (mm) of each label present in ``labels``."""
    out = {}
    for name, lab in ids.items():
        idx = np.argwhere(labels == lab)
        if len(idx):
            c = idx.mean(axis=0)
            out[name] = (affine @ np.append(c, 1.0))[:3]
    return out


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """4x4 ``T`` minimising ||T(src) - dst||^2 over rotation, scale and translation
    (Umeyama 1991). ``src``, ``dst``: (n, 3) matched points."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1.0
    rot = u @ s @ vt
    scale = np.trace(np.diag(d) @ s) / (xs ** 2).sum(axis=1).mean()
    t = np.eye(4)
    t[:3, :3] = scale * rot
    t[:3, 3] = mu_d - scale * rot @ mu_s
    return t


@dataclass
class Placement:
    transform: np.ndarray          # template space (MNI mm) -> scanner RAS
    rms_mm: float                  # centroid residual after the fit
    n_points: int
    scale: float


def place(mni_labels: np.ndarray, mni_affine: np.ndarray, subject_labels: np.ndarray,
          subject_affine: np.ndarray, ids: dict[str, int] = ANCHOR_LABELS) -> Placement:
    """Fit the MNI -> scanner similarity transform on shared label centroids."""
    a = label_centroids(mni_labels, mni_affine, ids)
    b = label_centroids(subject_labels, subject_affine, ids)
    common = [k for k in a if k in b]
    if len(common) < 6:
        raise ValueError(f"only {len(common)} anchor labels in both segmentations")
    src = np.array([a[k] for k in common])
    dst = np.array([b[k] for k in common])
    t = similarity_transform(src, dst)
    moved = (np.c_[src, np.ones(len(src))] @ t.T)[:, :3]
    rms = float(np.sqrt(((moved - dst) ** 2).sum(axis=1).mean()))
    return Placement(t, rms, len(common), float(np.cbrt(np.linalg.det(t[:3, :3]))))


def rigid_offset(shift_mm=(0.0, 0.0, 0.0), rot_deg=(0.0, 0.0, 0.0),
                 centre=(0.0, 0.0, 0.0)) -> np.ndarray:
    """4x4 rigid transform (rotations about ``centre``, x then y then z, then shift)."""
    ax, ay, az = np.radians(rot_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    r = rz @ ry @ rx
    c = np.asarray(centre, float)
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = c - r @ c + np.asarray(shift_mm, float)
    return t
