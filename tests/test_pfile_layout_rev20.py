"""Older GE headers (rdbm rev 20, software release 21): spec2nii's map has no da_yres, so
frames per coil come from raw_pass_size (RH, 2026-11-11: a sent 15371_MRS_oblique)."""
from types import SimpleNamespace

import pytest

from mrsi_pipeline.recon.pfile_data import frames_per_coil


def test_frames_from_da_yres_when_present():
    assert frames_per_coil(SimpleNamespace(rhr_rh_da_yres=257.0), 8, 2048) == 257


def test_frames_from_raw_pass_size_without_da_yres():
    hdr = SimpleNamespace(rhr_rh_raw_pass_size=33685504.0)          # 8 x 257 x 2048 x 8 bytes
    assert frames_per_coil(hdr, 8, 2048) == 257


def test_a_raw_size_that_is_not_whole_frames_is_refused():
    with pytest.raises(ValueError, match="not a whole number"):
        frames_per_coil(SimpleNamespace(rhr_rh_raw_pass_size=33685504.0 + 8), 8, 2048)


def test_3d_t1_names_without_t1_in_them_are_t1():
    from mrsi_pipeline.imaging.discover import _is_phase, _is_t1
    for desc in ("COR FSPGR 3D BRAVO", "Sag MPRAGE", "MP2RAGE 1mm", "T1w 1mm obl", "3D SPGR"):
        assert _is_t1(desc) and not _is_phase(desc)
    for desc in ("Ax T2 FRFSE (obl)", "Ax/OBL PD/T2 FRFSE", "3Pln loc SSFSE iCATS", "GE HOSpatch FOV28",
                 "FSPGR ME QSM 1x1x1.6", "SWAN 3D", "Ax SWI"):
        assert not _is_t1(desc)


def test_a_series_that_says_t1_comes_before_a_bravo_or_spgr_name(tmp_path):
    """Among T1s, the folder-name order the 2026-09 segmentations were made with."""
    from mrsi_pipeline.imaging.discover import SeriesDir, _t1_rank
    cands = [SeriesDir(path=tmp_path / "25953_22_1.dicom", description="3D SPGR"),
             SeriesDir(path=tmp_path / "25953_12_1.dicom", description="T1w 1mm"),
             SeriesDir(path=tmp_path / "25953_2_1.dicom", description="T1w 1mm")]
    assert min(cands, key=_t1_rank).path.name == "25953_12_1.dicom"
