"""Coil-space nulling of an early artefact (recon/coil_null.py)."""
import numpy as np

from mrsi_pipeline.recon.coil_null import NullSettings, null_early_component

SW = 5000.0


def _data(seed=0, art=50.0):
    rng = np.random.default_rng(seed)
    nc, nt = 8, 2000
    t = np.arange(nt) / SW
    u_t = rng.standard_normal(nc) + 1j * rng.standard_normal(nc)
    u_t /= np.linalg.norm(u_t)                                   # tissue coil profile
    u_a = rng.standard_normal(nc) + 1j * rng.standard_normal(nc)
    u_a -= np.vdot(u_t, u_a) * u_t                               # orthogonal artefact profile
    u_a /= np.linalg.norm(u_a)
    tissue = 5.0 * np.exp(2j * np.pi * 20 * t - t / 0.08)
    artefact = art * np.exp(2j * np.pi * -100 * t - t / 0.004)   # early, off-resonance
    imgs = np.zeros((nc, 3, 3, nt), complex)
    for x in range(3):
        for y in range(3):
            noise = 0.5 * (rng.standard_normal((nc, nt)) + 1j * rng.standard_normal((nc, nt)))
            imgs[:, x, y, :] = np.outer(u_t, tissue) + np.outer(u_a, artefact) + noise
    return imgs, u_t, u_a, tissue


def test_artefact_is_removed_and_tissue_kept_inside_the_mask_only():
    imgs, u_t, u_a, tissue = _data()
    mask = np.zeros((3, 3), bool)
    mask[1, 1] = True
    out, info = null_early_component(imgs, mask, SW, NullSettings())
    assert info["voxels_nulled"] == 1 and info["nulled"][0][:2] == [1, 1]
    y = out[:, 1, 1, :]
    proj = lambda u, z: u.conj() @ z                             # noqa: E731
    assert np.abs(proj(u_a, y[:, :50])).sum() < 0.05 * np.abs(proj(u_a, imgs[:, 1, 1, :50])).sum()
    kept = proj(u_t, y).sum() / proj(u_t, imgs[:, 1, 1, :]).sum()
    assert abs(abs(kept) - 1) < 0.05                             # orthogonal tissue untouched
    np.testing.assert_array_equal(out[:, 0, 0, :], imgs[:, 0, 0, :])   # outside the mask


def test_a_strong_clean_voxel_keeps_its_tissue():
    """Its early component clears the threshold but IS the tissue (same coil vector)."""
    imgs, *_ = _data(art=0.0)
    out, info = null_early_component(imgs, np.ones((3, 3), bool), SW, NullSettings(threshold=3.0))
    assert info["voxels_nulled"] == 0 and len(info["skipped_tissue_like"]) == 9
    assert all(o >= 0.8 for *_, o in info["skipped_tissue_like"])
    np.testing.assert_array_equal(out, imgs)


def test_a_weak_clean_voxel_never_reaches_the_overlap_test():
    imgs, *_ = _data(art=0.0)
    imgs = imgs * 0.0 + (imgs - imgs.mean())                     # keep shape
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(imgs.shape) + 1j * rng.standard_normal(imgs.shape)
    out, info = null_early_component(noise, np.ones((3, 3), bool), SW, NullSettings())
    assert info["voxels_nulled"] == 0 and not info["skipped_tissue_like"]
