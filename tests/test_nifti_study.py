"""NIfTI-MRS studies: discovery, acquisitions, the per-file basis and the web jobs (2026-11-02)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("nibabel")
pytest.importorskip("nifti_mrs")

from mrsi_pipeline.io import nifti_mrs as nm  # noqa: E402
from mrsi_pipeline.io import sources as src  # noqa: E402

DWELL, CF = 2e-4, 127.799117


def _grid(path, *, nx=8, ny=8, te=0.030, seq="slaser_cni"):
    """A foreign NIfTI-MRS grid (spec2nii-like) with EchoTime and SequenceName."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs
    rng = np.random.default_rng(0)
    data = rng.standard_normal((nx, ny, 1, 64)) + 1j * rng.standard_normal((nx, ny, 1, 64))
    a = np.diag([10.0, 10.0, 10.0, 1.0])
    img = gen_nifti_mrs(data, DWELL, CF, affine=a, no_conj=True)
    h = img.hdr_ext
    if te is not None:
        h.set_standard_def("EchoTime", te)
    if seq is not None:
        h.set_standard_def("SequenceName", seq)
    img.hdr_ext = h
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _basis(path):
    path.write_text(" $SEQPAR\n $END\n")
    return path


# ---- discovery ------------------------------------------------------------------

def test_grid_only_folder_is_a_nifti_study(tmp_path):
    d = tmp_path / "my study"
    _grid(d / "grid.nii.gz")
    info = src.detect_study(d)
    assert (info.layout, info.label, info.n_pfiles, info.exam) == ("nifti_mrs", "my_study", 1, None)
    assert "NIfTI-MRS file" in info.summary()
    assert src.mrsi_acquisitions(d) == [("grid", 0)]
    staged = src.resolve_data_dir(d)[1]
    assert [(i, p.name) for i, p in src.staged_mrsi_pfiles(staged)] == [("grid", "grid.nii.gz")]
    # the folder holding studies is not itself a study (detection is not recursive)
    assert src.detect_study(tmp_path).layout == "unknown"


def test_exam_t1_beside_grid_keeps_the_exam(tmp_path):
    d = tmp_path / "sim"
    _grid(d / "sim_8_mrsi.nii.gz")
    (d / "9901_2_1.dicom").mkdir()
    info = src.detect_study(d)
    assert info.layout == "nifti_mrs" and info.exam == "9901"
    assert src.resolve_study(d).layout == "nifti_mrs"


def test_single_voxels_are_not_grids_and_stems_stay_unique(tmp_path):
    d = tmp_path / "s"
    _grid(d / "a.nii.gz")
    _grid(d / "sub" / "a.nii.gz")
    _grid(d / "v.nii.gz", nx=1, ny=1)
    assert [i for i, _ in src.nifti_mrsi_grids(d)] == ["a", "a_2"]


def test_nifti_t1(tmp_path):
    d = tmp_path / "s"
    _grid(d / "grid.nii.gz")
    import nibabel as nib
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), str(d / "T2w_anat.nii.gz"))
    assert src.nifti_t1(d) is None
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), str(d / "T1w_anat.nii.gz"))
    assert src.nifti_t1(d).name == "T1w_anat.nii.gz"


# ---- basis ----------------------------------------------------------------------

def test_basis_resolution_order(tmp_path):
    g = _grid(tmp_path / "press.nii.gz", te=0.035, seq="csi_se")
    default = _basis(tmp_path / "default.basis")
    with pytest.raises(nm.BasisMismatch, match="TE 35 ms"):
        nm.resolve_basis(g, None, default)
    own = _basis(tmp_path / "press35.basis")
    nm.write_sidecar_basis(g, own)
    assert nm.read_sidecar(g)["basis"] == "press35.basis"          # relative beside the sidecar
    b, source = nm.resolve_basis(g, None, default)
    assert b == own and source.startswith("sidecar")
    other = _basis(tmp_path / "x.basis")
    assert nm.resolve_basis(g, other, default) == (other, "--basis")


@pytest.mark.parametrize("seq", ["PROBE-sL3", "probe-sl", "slaser_cni", "svs_slaser", "semi-LASER"])
def test_ge_and_siemens_slaser_names_take_the_default(tmp_path, seq):
    g = _grid(tmp_path / "g.nii.gz", seq=seq)
    assert nm.resolve_basis(g, None, tmp_path / "d.basis") == (tmp_path / "d.basis", "default")


def test_our_export_is_trusted(tmp_path):
    from tests.test_nifti_grid_import import _oblique_geometry, _volume
    p = nm.write_mrsi(tmp_path / "ours", _volume(), _oblique_geometry(), dwell_s=DWELL,
                      spectrometer_frequency_mhz=CF)                    # no EchoTime at all
    assert nm.resolve_basis(p, None, tmp_path / "d.basis")[1] == "default (SpectroSurfer export)"


def test_recon_refuses_a_grid_without_a_fitting_basis(tmp_path, capsys):
    from mrsi_pipeline.recon.cli import main
    g = _grid(tmp_path / "study" / "press.nii.gz", te=0.035, seq="csi_se")
    rc = main(["--data-dir", str(g.parent), "--pfile", str(g), "--scan-id", "t",
               "--out-dir", str(tmp_path / "out"), "--nifti-mrs", "--nifti-only"])
    assert rc == 2 and "--basis FILE" in capsys.readouterr().err


# ---- web ------------------------------------------------------------------------

def test_svs_ident_reads_nifti_voxels():
    from mrsi_pipeline.web.discovery import _ident_key, _svs_ident
    assert _svs_ident("b_svs10.pdf", "b") == "10"
    assert _svs_ident("b_svs3_1_box.png", "b") == "3_1"
    assert _svs_ident("b_svsnii_sub_a_b.pdf", "b") == "nii_sub_a_b"
    assert _svs_ident("b_svsnii_sub_a_b_composition.csv", "b") == "nii_sub_a_b"
    assert _svs_ident("b_svsnii_x_box.png", "b") == "nii_x"
    assert sorted(["nii_a", "10", "3_1"], key=_ident_key) == ["3_1", "10", "nii_a"]


def test_web_lists_and_fits_a_nifti_study(tmp_path):
    pytest.importorskip("fastapi")
    from mrsi_pipeline.web.discovery import list_studies
    from mrsi_pipeline.web.jobs import fit_steps
    root, out = tmp_path / "data", tmp_path / "out"
    out.mkdir()
    g = _grid(root / "ex 1" / "grid.nii.gz")
    views = list_studies(root, out)
    assert [(v.base, v.layout) for v in views] == [("ex_1", "nifti_mrs")]
    steps = fit_steps("ex_1", root / "ex 1", out, ["grid"], do_svs=False)
    recon = [s for s in steps if s.program == "mrsi-recon"]
    assert len(recon) == 1 and str(g) in recon[0].argv and "ex_1" in recon[0].argv
