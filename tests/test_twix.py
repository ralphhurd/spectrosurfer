"""Siemens twix (.dat) single-voxel reader: the pure parts, on synthetic data.

No real twix file is in the repo (subject-data rule). The reader was checked against
the scanner DICOM on 7T phantom data (see the module docstring); these tests pin the
pieces that check depends on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("spec2nii")

from mrsi_pipeline.svs import twix  # noqa: E402
from mrsi_pipeline.svs.siemens import MultiVoxelMRS  # noqa: E402


def _hdr(**voi):
    """A MeasYaps dict the way mapvbvd gives it (tuple keys; zero values omitted)."""
    my = {
        ("tSequenceFileName",): '"%SiemensSeq%\\svs_se"',
        ("tProtocolName",): '"svs_se"',
        ("sRXSPEC", "alDwellTime", "0"): 500000.0,
        ("sTXSPEC", "asNucleusInfo", "0", "lFrequency"): 297168824.0,
        ("alTE", "0"): 135000.0,
        ("alTR", "0"): 1500000.0,
        ("sSpecPara", "lVectorSize"): 512.0,
        ("sSpecPara", "sVoI", "dThickness"): 20.0,
        ("sSpecPara", "sVoI", "dPhaseFOV"): 25.0,
        ("sSpecPara", "sVoI", "dReadoutFOV"): 30.0,
        ("sSpecPara", "sVoI", "sPosition", "dCor"): 32.48,
        ("sSpecPara", "sVoI", "sPosition", "dTra"): 20.69,
        ("sSpecPara", "sVoI", "sNormal", "dTra"): 1.0,
    }
    for k, v in voi.items():
        my[("sSpecPara", "sVoI") + tuple(k.split("__"))] = v
    return {"MeasYaps": my}


# ------------------------------------------------------------------ filenames

@pytest.mark.parametrize("name, ok", [
    ("meas_MID00155_FID36949_svs_se.dat", True),
    ("meas_MID00152_FID36946_svs_st.dat", True),
    ("meas_MID00010_FID1_eja_svs_slaser.dat", True),
    ("meas_MID00170_FID36964_csi_se.dat", False),
    ("meas_MID00166_FID36960_csi_slaser.dat", False),
    ("meas_MID00144_FID36938_AdjCoilSens.dat", False),
    ("meas_MID00157_FID36951_AdjWatSup.dat", False),
    ("meas_MID00149_FID36943_localizer.dat", False),
    ("meas_MID00128_FID36923_AAhead_scout.dat", False),
    ("svs_se.dat", False),
    ("meas_MID00155_FID36949_svs_se.txt", False),
])
def test_filename_prefilter(name, ok):
    assert twix.looks_like_twix_svs(name) is ok


def test_mid_from_filename():
    assert twix.twix_mid("meas_MID00155_FID36949_svs_se.dat") == 155
    assert twix.twix_mid("other.dat") is None


def test_files_found_in_folder_and_one_below(tmp_path):
    (tmp_path / "dat_file").mkdir()
    for n in ("meas_MID00155_FID1_svs_se.dat", "meas_MID00144_FID2_AdjCoilSens.dat",
              "meas_MID00170_FID3_csi_se.dat"):
        (tmp_path / "dat_file" / n).write_bytes(b"")
    (tmp_path / "meas_MID00152_FID4_svs_st.dat").write_bytes(b"")
    found = sorted(p.name for p in twix.twix_files(tmp_path))
    assert found == ["meas_MID00152_FID4_svs_st.dat", "meas_MID00155_FID1_svs_se.dat"]
    assert twix.has_twix_svs(tmp_path)
    assert not twix.has_twix_svs(tmp_path / "nothing_here")


# ------------------------------------------------------------------ header

def test_header_values():
    h = _hdr()
    assert twix.spectral_width(h) == pytest.approx(1000.0)
    assert twix.larmor_mhz(h) == pytest.approx(297.168824)
    assert twix.sequence_name(h) == "svs_se"
    assert twix.sequence_label(h) == "PRESS"
    st = {"MeasYaps": {("tSequenceFileName",): '"%SiemensSeq%\\svs_st"'}}
    assert twix.sequence_label(st) == "STEAM"
    sl = {"MeasYaps": {("tSequenceFileName",): '"%CustomerSeq%\\svs_slaser_dkd"'}}
    assert twix.sequence_label(sl) == "sLASER"


def test_axial_geometry_matches_the_dicom_convention():
    g = twix.geometry(_hdr())
    # LPS (0, 32.48, 20.69) -> RAS (0, -32.48, 20.69); readout along x for an axial box
    assert np.allclose(g.center, [0.0, -32.48, 20.69])
    assert np.allclose(np.abs(g.normal), [0, 0, 1])
    assert np.allclose(np.abs(g.row_dir), [1, 0, 0])
    assert np.allclose(g.press_size, [30.0, 25.0, 20.0])
    assert g.te_ms == pytest.approx(135.0) and g.tr_ms == pytest.approx(1500.0)
    assert g.psd == "svs_se"


def test_oblique_rotated_geometry_is_orthonormal_with_sizes_on_their_axes():
    n = np.array([0.0, 0.3, 1.0])
    n /= np.linalg.norm(n)
    g = twix.geometry(_hdr(sNormal__dCor=n[1], sNormal__dTra=n[2], dInPlaneRot=0.4))
    axes = np.array([g.row_dir, g.col_dir, g.normal])
    assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-9)
    # the slice normal (LPS -> RAS flips y) carries the thickness
    assert np.allclose(np.abs(g.normal), np.abs(n * [-1, -1, 1]))
    assert g.press_size[2] == pytest.approx(20.0)
    assert sorted(g.press_size[:2]) == [25.0, 30.0]
    # an in-plane rotation turns the readout away from x
    g0 = twix.geometry(_hdr(sNormal__dCor=n[1], sNormal__dTra=n[2]))
    assert abs(abs(g.row_dir @ g0.row_dir) - np.cos(0.4)) < 1e-6


# ------------------------------------------------------------------ data

def test_csi_is_refused():
    with pytest.raises(MultiVoxelMRS):
        twix.check_single_voxel({"Col": 1088, "Cha": 64, "Lin": 16, "Seg": 16})
    with pytest.raises(ValueError):
        twix.check_single_voxel({"Col": 256, "Lin": 128})
    twix.check_single_voxel({"Col": 576, "Cha": 64, "Ave": 64})


def test_echo_start_and_trim():
    assert twix.echo_start(106) == 54      # svs_se, 576 -> 512
    assert twix.echo_start(148) == 75      # svs_st, 1120 -> 1024
    x = np.arange(576)[:, None, None] * np.ones((1, 2, 3))
    y = twix.trim(x, 54, 512)
    assert y.shape == (512, 2, 3) and y[0, 0, 0] == 54
    with pytest.raises(ValueError):
        twix.trim(x, 100, 512)


def _coils(n_coils=8, n_avg=16, n=512, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 1000.0
    truth = (np.exp((2j * np.pi * 50 - 8) * t) + 0.5 * np.exp((2j * np.pi * -120 - 12) * t))
    gains = rng.uniform(0.2, 1.0, n_coils) * np.exp(1j * rng.uniform(-np.pi, np.pi, n_coils))
    clean = truth[:, None, None] * gains[None, :, None] * np.ones((1, 1, n_avg))
    noisy = clean + noise * (rng.standard_normal(clean.shape)
                             + 1j * rng.standard_normal(clean.shape))
    nz = noise * (rng.standard_normal((4000, n_coils)) + 1j * rng.standard_normal((4000, n_coils)))
    return truth, noisy, gains, nz


def _r(a, b):
    return abs(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b)


@pytest.mark.parametrize("with_noise", [False, True])
def test_svd_combine_recovers_the_signal(with_noise):
    truth, data, _g, nz = _coils()
    comb, method = twix.combine_coils(data, noise=nz if with_noise else None)
    assert comb.shape == (512, 16)
    assert method.startswith("SVD")
    assert ("whitened" in method) is with_noise
    avg = comb.mean(axis=1)
    assert _r(avg, truth) > 0.999
    # first point real and positive
    assert abs(np.angle(avg[0])) < 0.05


def test_water_combine_recovers_the_signal():
    truth, data, gains, _nz = _coils(seed=3)
    water = 20 * np.exp(-np.arange(512) / 200.0)[:, None] * gains[None, :]
    comb, method = twix.combine_coils(data, water=water)
    assert method.startswith("water")
    assert _r(comb.mean(axis=1), truth) > 0.999


def test_read_twix_svs_with_mocked_loader(monkeypatch):
    truth, data, _g, nz = _coils(n=576, n_avg=4)
    # the first 54 points are "pre-echo"
    data = np.concatenate([np.zeros((54, 8, 4), complex), data[:-54]])
    monkeypatch.setattr(twix, "_load",
                        lambda p: (data, {"Col": 576, "Cha": 8, "Ave": 4}, 106, nz, _hdr()))
    r = twix.read_twix_svs("meas_MID00155_FID1_svs_se.dat")
    assert r.fid.shape == (512,)
    assert r.n_average == 4 and r.n_coils == 8
    assert r.spectral_width == pytest.approx(1000.0)
    assert r.sequence == "PRESS" and "SVD" in r.coil_combine
    # conjugated for LCModel, like the DICOM reader
    assert _r(r.fid, np.conj(truth[:512])) > 0.995
    r2 = twix.read_twix_svs("meas_MID00155_FID1_svs_se.dat", exclude_coils=[0, 7, 99])
    assert r2.n_coils == 6 and r2.excluded_coils == [0, 7]


def test_discovery_skips_csi_and_stubs(tmp_path, monkeypatch, capsys):
    for n in ("meas_MID00155_FID1_svs_se.dat", "meas_MID00160_FID2_svs_slaser.dat",
              "meas_MID00161_FID3_svs_st.dat"):
        (tmp_path / n).write_bytes(b"")

    class Img:
        def __init__(self, dims, size):
            self.sqzDims, self.sqzSize = dims, size

    class Meas(dict):
        pass

    def fake(path, quiet=True):
        name = Path(path).name
        if "slaser" in name:
            raise IndexError("stub")
        m = Meas()
        m["image"] = (Img(["Col", "Cha", "Lin"], [1088, 64, 16]) if "svs_st" in name
                      else Img(["Col", "Cha", "Ave"], [576, 64, 64]))
        m.image = m["image"]
        return [Meas(noise=None), m]

    import types
    monkeypatch.setitem(__import__("sys").modules, "mapvbvd",
                        types.SimpleNamespace(mapVBVD=fake))
    found = twix.discover_twix(tmp_path)
    assert [i for i, _ in found] == ["mid155"]
    err = capsys.readouterr().err
    assert "svs_slaser.dat: unreadable twix" in err
    assert "svs_st.dat: Siemens spectroscopic imaging" in err


def test_basis_warning(tmp_path):
    b = tmp_path / "slaser_30ms_37c_std.basis"
    b.write_text(" $SEQPAR\n HZPPPM= 127.765\n $END\n")
    why = twix.basis_warning(297.17, 135.0, "PRESS", b)
    assert "field 297.2 MHz" in why and "TE 135 ms" in why and "PRESS" in why
    assert twix.basis_warning(127.76, 30.0, "sLASER", b) is None
