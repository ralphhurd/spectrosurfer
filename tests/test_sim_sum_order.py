"""Before vs after a sum (sim/sum_order.py): the chain must be the recon's own."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mrsi_pipeline.sim import sum_order as so

SW = 5000.0
TEMPLATE = Path("~/Desktop/mrsi_data/testcsi_test/32599_5_1_pfile.7/P88064.7").expanduser()


def _setup(kspace, size=32):
    n = kspace.shape[0]
    return SimpleNamespace(phantom=SimpleNamespace(kspace=kspace), dwell=1 / SW, size=size,
                           cutoff=None, kt=None, multicoil=True, reference=1.0,
                           coils=SimpleNamespace(chol=np.eye(n)))


def _synthetic(n_coils=3, n=16, nt=512, seed=0):
    from mrsi_pipeline.recon.spatial import image_to_acquired_kspace

    rng = np.random.default_rng(seed)
    t = np.arange(nt) / SW
    img = np.zeros((n, n, nt), complex)
    f = rng.normal(0, 3, (6, 6))
    img[5:11, 5:11] = 50 * np.exp(2j * np.pi * f[..., None] * t) * np.exp(-t / 0.08)
    sens = rng.normal(size=(n_coils, 1, 1)) + 1j * rng.normal(size=(n_coils, 1, 1))
    return np.stack([image_to_acquired_kspace(img * s[..., None]) for s in sens])


def test_noiseless_oracle_equals_the_estimate_and_corrections_are_phase_only():
    s = _setup(_synthetic())
    none = so.sum_order_volume(s, "bs_none", -1, 0.0)
    for stage in ("after", "before_interp", "before_coil"):
        est = so.sum_order_volume(s, f"bs_{stage}", -1, 0.0)
        orc = so.sum_order_volume(s, f"bs_{stage}_oracle", -1, 0.0)
        assert np.allclose(est, orc)
    after = so.sum_order_volume(s, "bs_after", -1, 0.0)
    assert np.allclose(np.abs(after), np.abs(none))          # one rotation per sub-voxel


def test_noisy_draws_differ_from_the_noiseless_and_are_seeded():
    s = _setup(_synthetic())
    a = so.sum_order_volume(s, "bs_after_oracle", 3, 0.5)
    b = so.sum_order_volume(s, "bs_after_oracle", 3, 0.5)
    assert np.array_equal(a, b)
    assert not np.allclose(a, so.sum_order_volume(s, "bs_after_oracle", -1, 0.5))


def test_unknown_kind_and_single_coil_are_refused():
    s = _setup(_synthetic())
    with pytest.raises(ValueError, match="unknown"):
        so.sum_order_volume(s, "bs_sideways", -1, 0.0)
    s.multicoil = False
    with pytest.raises(ValueError, match="multi-coil"):
        so.sum_order_volume(s, "bs_after", -1, 0.0)


@pytest.mark.skipif(not TEMPLATE.exists(), reason="template P-file not on this machine")
def test_the_chain_reproduces_the_production_recon():
    from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
    from mrsi_pipeline.recon.ecc import ECCSettings
    from mrsi_pipeline.recon.pfile_data import iter_coil_kspace, read_layout
    from mrsi_pipeline.recon.recon import reconstruct_coils

    layout = read_layout(TEMPLATE)
    k = np.stack([c for _, c in iter_coil_kspace(TEMPLATE, layout)])
    s = _setup(k)
    s.dwell = 1 / layout.spectral_width
    src = lambda: enumerate(k)   # noqa: E731
    geom = read_mrsi_geometry(TEMPLATE)
    smooth = ECCSettings(extrapolation="linear", reference="smooth")
    taper = ECCSettings(extrapolation="linear", reference="taper")
    cases = {"bs_after": dict(ecc_zf=smooth), "bs_before_interp": dict(ecc=smooth),
             "bs_before_coil": dict(ecc_per_coil=taper), "bs_none": {}}
    for kind, kw in cases.items():
        ref = reconstruct_coils(src, layout, geom, fermi=True, **kw).volume
        got = so.sum_order_volume(s, kind, -1, 0.0)
        assert np.allclose(got, ref, rtol=1e-5, atol=1e-6 * np.abs(ref).max()), kind
