"""NIfTI-MRS single-voxel import (svs/nifti.py, io/nifti_mrs.NiftiMRS, mrsi-svs)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("nibabel")
pytest.importorskip("nifti_mrs")

from mrsi_pipeline.io.nifti_mrs import NiftiMRS  # noqa: E402
from mrsi_pipeline.svs import nifti as sn  # noqa: E402
from mrsi_pipeline.svs.recon import combine_without_reference, reconstruct  # noqa: E402

DWELL, CF, N = 2e-4, 123.2, 1024


def _signal(scale=1.0, water=0.0, seed=0, phase=0.0):
    t = np.arange(N) * DWELL
    rng = np.random.default_rng(seed)
    met = scale * (1.0 * np.exp(2j * np.pi * 330 * t) + 0.6 * np.exp(2j * np.pi * 210 * t))
    wat = water * np.exp(2j * np.pi * 0.0 * t)
    f = (met + wat) * np.exp(-t / 0.08) * np.exp(1j * phase)
    return f + 0.01 * (rng.standard_normal(N) + 1j * rng.standard_normal(N))


def _frames(n_coils=4, n_frames=8, water=0.05, seed=0):
    """(coils, frames, N) LCModel-convention FIDs with per-coil phase and weight."""
    rng = np.random.default_rng(seed)
    return np.array([[_signal(scale=0.5 + c / 4, water=water, seed=seed * 100 + c * 10 + k,
                              phase=rng.uniform(-np.pi, np.pi) if k == 0 else 0.3 * c)
                      for k in range(n_frames)] for c in range(n_coils)])


def _write(path, frames, *, te=0.030, seq="slaser_cni", suppressed=True, affine=None, tags=True):
    from nifti_mrs.create_nmrs import gen_nifti_mrs_hdr_ext
    from nifti_mrs.hdr_ext import Hdr_Ext
    meta = Hdr_Ext(CF, "1H")
    if te is not None:
        meta.set_standard_def("EchoTime", te)
    meta.set_standard_def("RepetitionTime", 2.0)
    if seq:
        meta.set_standard_def("SequenceName", seq)
    if suppressed is not None:
        meta.set_standard_def("WaterSuppressed", suppressed)
    data = np.moveaxis(frames, -1, 0)[None, None, None]       # (1,1,1,N, coils, frames)
    if tags:
        meta.set_dim_info(0, "DIM_COIL")
        meta.set_dim_info(1, "DIM_DYN")
    img = gen_nifti_mrs_hdr_ext(data, DWELL, meta, affine=affine, no_conj=False)
    img.save(path)
    return path


BOX = np.array([[0, 0, 20.0, 3.0], [-25.0, 0, 0, 40.0], [0, 22.0, 0, 12.0], [0, 0, 0, 1]])


def test_loader_coil_frames_and_convention(tmp_path):
    fr = _frames()
    p = _write(tmp_path / "m.nii.gz", fr)
    n = NiftiMRS(p)
    assert n.is_single_voxel and n.dim_tags == ["DIM_COIL", "DIM_DYN"]
    got = n.coil_frames()
    assert len(got) == 4 and got[0].shape == (8, N)
    np.testing.assert_allclose(np.array(got), fr, atol=1e-6)    # LCModel convention back
    assert n.echo_time_s == pytest.approx(0.030) and n.water_suppressed is True
    assert n.spectral_width == pytest.approx(1 / DWELL)


def test_reconstruct_with_water_matches_svs_pipeline(tmp_path):
    met, wat = _frames(water=0.05, seed=1), _frames(water=40.0, seed=2) * 0 + _frames(water=40.0, seed=1)
    pm = _write(tmp_path / "v.nii.gz", met)
    pw = _write(tmp_path / "v_ref.nii.gz", wat, suppressed=False)
    result, geom, _ = sn.reconstruct_nifti(pm, pw)
    ref = reconstruct(zip(list(wat), list(met)), spectral_width=1 / DWELL, hzppm=CF,
                      n_water=8, n_average=8)
    np.testing.assert_allclose(result.fid, ref.fid, atol=1e-6)
    np.testing.assert_allclose(result.water, ref.water, atol=1e-6)
    assert result.residual_after is not None and geom is None    # default affine: no position


def test_reconstruct_without_water_matches_shared_combine(tmp_path):
    met = _frames(seed=3)
    p = _write(tmp_path / "v.nii.gz", met)
    result, _, _ = sn.reconstruct_nifti(p)
    fid, n = combine_without_reference(list(met), 1 / DWELL)
    np.testing.assert_allclose(result.fid, fid, atol=1e-6)
    assert n == 4 and result.water.size == 0


def test_combined_file_is_one_coil_one_frame(tmp_path):
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    f = _signal()
    img = gen_nifti_mrs(f.reshape(1, 1, 1, N), DWELL, CF, no_conj=False)
    img.save(tmp_path / "c.nii.gz")
    frames = NiftiMRS(tmp_path / "c.nii.gz").coil_frames()
    assert len(frames) == 1 and frames[0].shape == (1, N)


def test_geometry_from_affine(tmp_path):
    p = _write(tmp_path / "g.nii.gz", _frames(n_coils=1, n_frames=2), affine=BOX)
    g = sn.geometry(NiftiMRS(p))
    np.testing.assert_allclose(g.center, [3.0, 40.0, 12.0])
    np.testing.assert_allclose(g.press_size, [25.0, 22.0, 20.0])
    np.testing.assert_allclose(g.row_dir, [0, -1, 0])
    assert g.te_ms == pytest.approx(30.0) and g.tr_ms == pytest.approx(2000.0)


@pytest.mark.parametrize("te, seq, ok", [(0.030, "slaser_cni", True), (0.0305, "svs_slaser", True),
                                         (0.035, "slaser", False), (0.030, "svs_se", False),
                                         (None, "slaser", False), (0.030, None, False)])
def test_basis_mismatch(tmp_path, te, seq, ok):
    p = _write(tmp_path / "b.nii.gz", _frames(n_coils=1, n_frames=1), te=te, seq=seq)
    assert (sn.basis_mismatch(NiftiMRS(p)) is None) is ok


def test_discover_pairs_water(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    _write(a / "svs_30.nii.gz", _frames(n_coils=1, n_frames=2))
    _write(a / "svs_30_ref.nii.gz", _frames(n_coils=1, n_frames=2), suppressed=None)
    b = tmp_path / "b"
    b.mkdir()
    _write(b / "metab.nii.gz", _frames(n_coils=1, n_frames=2))
    _write(b / "unsup.nii.gz", _frames(n_coils=1, n_frames=2), suppressed=False)
    (tmp_path / "note.nii.gz").write_bytes(b"not nifti")
    found = {i: (m.name, w.name if w else None) for i, m, w in sn.discover_nifti_svs(tmp_path)}
    assert found == {"nii_svs_30": ("svs_30.nii.gz", "svs_30_ref.nii.gz"),
                     "nii_metab": ("metab.nii.gz", "unsup.nii.gz")}


def test_mrsi_svs_runs_on_nifti(tmp_path, capsys):
    from mrsi_pipeline.svs.cli import main
    d = tmp_path / "study"
    d.mkdir()
    _write(d / "v.nii.gz", _frames(seed=5), affine=BOX)
    _write(d / "v_ref.nii.gz", _frames(water=40.0, seed=5), suppressed=False, affine=BOX)
    rc = main(["--data-dir", str(d), "--out-dir", str(tmp_path / "out"), "--scan-id", "t",
               "--no-fit", "--no-figures"])
    err = capsys.readouterr().err
    assert rc == 0 and "NIfTI-MRS v.nii.gz" in err and "water reference v_ref.nii.gz" in err


def test_mrsi_svs_refuses_mismatched_basis(tmp_path, capsys):
    from mrsi_pipeline.svs.cli import main
    d = tmp_path / "study"
    d.mkdir()
    _write(d / "press.nii.gz", _frames(n_coils=1, n_frames=2), te=0.035, seq="svs_se")
    rc = main(["--data-dir", str(d), "--out-dir", str(tmp_path / "out"), "--scan-id", "t",
               "--no-fit", "--no-figures"])
    assert rc == 2 and "pass --basis" in capsys.readouterr().err
