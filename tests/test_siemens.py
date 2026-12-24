"""Siemens single-voxel MRS DICOM: reading, grouping, averaging, detection."""

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.sequence import Sequence  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402

from mrsi_pipeline.svs.siemens import (  # noqa: E402
    MRS_SOP_CLASS, MultiVoxelMRS, discover_siemens, find_siemens_svs, is_siemens_mrs,
    is_single_voxel, read_siemens_svs, register_average, siemens_t1_nifti)

SW = 2500.0
N = 2048


def _fid(df_hz=0.0, phase=0.0):
    t = np.arange(N) / SW
    fid = (np.exp(-t / 0.05) * np.exp(2j * np.pi * 100 * t)
           + 0.5 * np.exp(-t / 0.08) * np.exp(-2j * np.pi * 250 * t))
    return fid * np.exp(1j * (2 * np.pi * df_hz * t + phase))


def _item(**kw):
    d = Dataset()
    for k, v in kw.items():
        setattr(d, k, v)
    return d


def write_mrs(path, series=34, desc="svs_se_30", fid=None, grid=(1, 1)):
    """A minimal enhanced MR Spectroscopy object, laid out as the Siemens export."""
    fid = _fid() if fid is None else fid
    stored = np.conj(fid)                      # the scanner's sign convention
    stored = np.tile(stored, grid[0] * grid[1])  # a CSI stores every voxel's FID in turn
    raw = np.empty(2 * stored.size, "<f4")
    raw[0::2], raw[1::2] = stored.real, stored.imag
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRS_SOP_CLASS
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = MRS_SOP_CLASS
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SeriesNumber = series
    ds.SeriesDescription = desc
    ds.SpectralWidth = SW
    ds.TransmitterFrequency = 123.2544
    ds.DataPointColumns = N
    ds.Columns, ds.Rows = grid
    ds.SharedFunctionalGroupsSequence = Sequence([_item(
        MREchoSequence=Sequence([_item(EffectiveEchoTime=30.0)]),
        MRTimingAndRelatedParametersSequence=Sequence([_item(RepetitionTime=2000.0)]),
        MRAveragesSequence=Sequence([_item(NumberOfAverages=64)]))])
    # Slabs as LPS orientation + thickness; mid position LPS (-16.88, 4.35, -32.78).
    mid = [-16.88, 4.35, -32.78]
    ds.VolumeLocalizationSequence = Sequence([
        _item(SlabThickness=15.0, SlabOrientation=[0, 0, 1], MidSlabPosition=mid),
        _item(SlabThickness=12.0, SlabOrientation=[0, 1, 0], MidSlabPosition=mid),
        _item(SlabThickness=10.0, SlabOrientation=[-1, 0, 0], MidSlabPosition=mid)])
    ds.add_new((0x5600, 0x0020), "OF", raw.tobytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)
    return path


def _session(tmp_path, n=3):
    root = tmp_path / "Siemens study" / "No Surgery"
    for k in range(n):
        folder = "svs_se_30" if k == 0 else f"svs_se_30_{k}"
        write_mrs(root / folder / "svs_se_30.dcm", series=34 + k)
    (root / "t1_mprage_tra_p2_iso").mkdir()
    (root / "t1_mprage_tra_p2_iso" / "t1.nii.gz").write_bytes(b"")
    (root / "t1_mprage_tra_p2_iso_MPR_cor").mkdir()
    (root / "t1_mprage_tra_p2_iso_MPR_cor" / "x.nii.gz").write_bytes(b"")
    return root


def test_reads_conjugated_fid_nested_timing_and_ras_geometry(tmp_path):
    path = write_mrs(tmp_path / "a" / "svs.dcm")
    assert is_siemens_mrs(path)
    s = read_siemens_svs(path)
    assert np.allclose(s.fid, _fid(), atol=1e-5)          # conjugated back
    assert (s.spectral_width, s.hzppm, s.series_number) == (SW, 123.2544, 34)
    assert (s.geometry.te_ms, s.geometry.tr_ms, s.n_average) == (30.0, 2000.0, 64)
    assert np.allclose(s.geometry.press_center, [16.88, -4.35, -32.78])   # LPS -> RAS
    # row = the L-R slab, col = A-P, normal = S-I
    assert np.allclose(s.geometry.press_size, [10.0, 12.0, 15.0])
    assert s.geometry.series_desc == "svs_se_30"


def test_csi_dicom_is_refused_and_skipped(tmp_path):
    """A Siemens CSI (16 x 16 here) is one MRS DICOM too; read as a single voxel it
    gave one 16*16*N-point FID. It is refused, and a session lists only the SVS."""
    root = _session(tmp_path, n=1)
    csi = write_mrs(root / "csi_se_13" / "1.dcm", series=13, desc="csi_se", grid=(16, 16))
    assert is_siemens_mrs(csi) and not is_single_voxel(csi)
    with pytest.raises(MultiVoxelMRS, match="16 x 16"):
        read_siemens_svs(csi)
    assert list(find_siemens_svs(root)) == ["svs_se_30"]
    assert [i for i, _ in discover_siemens(root)] == ["34"]


def test_repeats_group_by_series_description_not_folder_suffix(tmp_path):
    """``svs_se_30`` minus a ``_<n>`` suffix is ``svs_se``; it must still group
    with ``svs_se_30_1`` ..."""
    root = _session(tmp_path)
    groups = find_siemens_svs(root)
    assert list(groups) == ["svs_se_30"] and len(groups["svs_se_30"]) == 3
    ids = [i for i, _ in discover_siemens(root)]
    assert ids == ["34", "35", "36", "avg34"]


def test_register_average_recovers_frequency_and_phase(tmp_path):
    fids = [_fid(), _fid(df_hz=-1.5, phase=0.4), _fid(df_hz=0.8, phase=-0.3)]
    mean, drifts, coherence = register_average(fids, SW)
    assert drifts[1] == pytest.approx(1.5, abs=0.05)
    assert drifts[2] == pytest.approx(-0.8, abs=0.05)
    assert coherence > 0.999
    assert np.allclose(mean, _fid(), atol=1e-3)


def test_detected_as_a_siemens_study_with_a_safe_scan_id(tmp_path):
    from mrsi_pipeline.io.sources import detect_study, resolve_data_dir
    root = _session(tmp_path)
    info = detect_study(root)
    assert (info.layout, info.label, info.n_pfiles) == ("siemens", "No_Surgery", 3)
    assert "3 Siemens SVS DICOMs" in info.summary()
    study, data_dir, sid = resolve_data_dir(root)
    assert (study.layout, data_dir, sid, study.staged) == ("siemens", root.resolve(),
                                                           "No_Surgery", False)


def test_t1_nifti_skips_reformats(tmp_path):
    root = _session(tmp_path)
    assert siemens_t1_nifti(root).parent.name == "t1_mprage_tra_p2_iso"


def test_web_lists_a_nested_siemens_session(tmp_path):
    pytest.importorskip("fastapi")
    from mrsi_pipeline.web.discovery import list_studies
    root = _session(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    views = list_studies(root.parent.parent, out)
    assert [(v.base, v.layout, v.n_sources, v.source) for v in views] == [
        ("No_Surgery", "siemens", 3, root)]


def test_a_study_folder_above_one_session_resolves_to_it(tmp_path):
    """Pointing at ``Siemens study/`` rather than the session inside it."""
    from mrsi_pipeline.io.sources import detect_study, enumerate_studies, resolve_data_dir
    root = _session(tmp_path)
    study_folder = root.parent
    info = detect_study(study_folder)
    assert (info.layout, info.label, info.path) == ("siemens", "No_Surgery", root)
    study, data_dir, sid = resolve_data_dir(study_folder)
    assert (data_dir, sid) == (root, "No_Surgery")
    assert [s.path for s in enumerate_studies(study_folder)] == [root]


def test_several_sessions_are_offered_not_guessed(tmp_path):
    from mrsi_pipeline.io.sources import detect_study, enumerate_studies, resolve_study
    a = _session(tmp_path)
    b = a.parent / "Surgery"
    write_mrs(b / "svs_se_30" / "svs_se_30.dcm", series=12)
    assert detect_study(a.parent).layout == "unknown"
    assert sorted(s.label for s in enumerate_studies(a.parent)) == ["No_Surgery", "Surgery"]
    with pytest.raises(ValueError, match="2 Siemens sessions"):
        resolve_study(a.parent)

