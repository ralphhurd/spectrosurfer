"""Allowlist-rebuilt P-file headers (synthetic study), on a fabricated header.

No subject data: the header is built from spec2nii's own rev-28 struct
definition, filled with known values, identifying text in named fields and junk
in the unnamed region after the struct.
"""
from __future__ import annotations

import ctypes as ct

import numpy as np
import pytest

pytest.importorskip("spec2nii")

from spec2nii.GE.ge_hdr_fields import get_pfile_hdr_fields  # noqa: E402

from mrsi_pipeline.synthetic.header import (ALLOWLIST, check_rebuilt,  # noqa: E402
                                            rebuild, write_rebuilt_copy)
from mrsi_pipeline.synthetic.phi import scan, template_identifiers  # noqa: E402

REV = 28.002
DATA_OFFSET = 230_000


def _fake_pfile(path):
    class H(ct.LittleEndianStructure):
        _pack_ = 1
        _fields_ = get_pfile_hdr_fields(REV)
    h = H()
    h.rhr_rh_rdbm_rev = REV
    h.rhr_rdb_hdr_off_data = DATA_OFFSET
    h.rhr_rh_frame_size, h.rhr_rh_da_yres, h.rhr_xcsi, h.rhr_ycsi = 8, 3, 2, 1
    h.rhr_csi_dims, h.rhr_rh_nechoes = 2, 1
    setattr(h, "rhr_rh_dab[0]_start_rcv", 0)
    setattr(h, "rhr_rh_dab[0]_stop_rcv", 1)
    h.rhr_spectral_width, h.rhr_rh_ps_mps_freq = 5000.0, 1277986250
    h.rhi_te, h.rhi_tr = 30000, 2000000
    h.rhs_se_desc = b"MRSI Cortical sLASER 30"
    h.rhe_patname = b"DOE^JANE"
    h.rhe_patid = b"MRN12345678"
    h.rhe_hospname = b"Somewhere General"
    h.rhe_ex_no = 25844
    h.rhr_rh_npasses, h.rhr_rh_nslices, h.rhr_rh_da_xres = 1, 1, 8
    h.rhr_rh_user7, h.rhi_dfov = 37.0, 160.0
    raw = bytearray(bytes(h))
    raw[134:138] = bytes.fromhex("2320e207")        # the rev-28 UNNAMED_SPANS
    raw[1396:1400] = (1).to_bytes(4, "little")
    raw[36912:36924] = np.ones(3, "<f4").tobytes()
    raw[136 + 4000] = 0x5A                           # unnamed junk outside them
    raw += b"operator: SECRET-OPERATOR" + bytes(DATA_OFFSET - len(raw) - 25)
    data = np.arange(2 * 8 * 3 * 2 * 2, dtype="<i4").tobytes()
    path.write_bytes(bytes(raw) + data)
    return path


def test_rebuild_keeps_only_the_allowlist(tmp_path):
    tpl = _fake_pfile(tmp_path / "P00001.7")
    h = rebuild(tpl)
    check_rebuilt(h, tpl)                         # nothing outside the allowlist
    assert len(h) == DATA_OFFSET
    for secret in (b"DOE^JANE", b"MRN12345678", b"Somewhere General", b"SECRET-OPERATOR"):
        assert secret not in h
    assert b"MRSI Cortical sLASER 30" in h       # kept: drives cortical vs subcortical


def test_rebuilt_copy_keeps_data_and_layout(tmp_path):
    from mrsi_pipeline.imaging.pfile import _read_header

    tpl = _fake_pfile(tmp_path / "P00001.7")
    out = write_rebuilt_copy(tpl, tmp_path / "out" / "P00001.7",
                             overrides={"rhe_ex_no": 9901})
    assert out.read_bytes()[DATA_OFFSET:] == tpl.read_bytes()[DATA_OFFSET:]
    a, b = _read_header(tpl), _read_header(out)
    for name in ALLOWLIST:
        va, vb = getattr(a, name), getattr(b, name)
        assert (bytes(va) == bytes(vb)) if hasattr(va, "_length_") else va == vb, name
    assert b.rhe_ex_no == 9901
    assert bytes(b.rhe_patname).startswith(b"SYNTH")


def test_rebuilt_header_keeps_what_outside_readers_need(tmp_path):
    """spant's read_pfile takes MRSI vs SVS from csi_dims and the frame count from
    nechoes; a sim with them zeroed is read as a broken single voxel (2026-12-06)."""
    from mrsi_pipeline.imaging.pfile import _read_header
    from mrsi_pipeline.synthetic.header import OUTSIDE_READER_FIELDS

    assert {"rhr_csi_dims", "rhr_rh_nechoes", "rhr_zcsi", "rhr_rh_user19"} <= set(OUTSIDE_READER_FIELDS)
    tpl = _fake_pfile(tmp_path / "P00001.7")
    out = write_rebuilt_copy(tpl, tmp_path / "out" / "P00001.7")
    b = _read_header(out)
    assert (b.rhr_csi_dims, b.rhr_rh_nechoes, b.rhr_xcsi, b.rhr_ycsi) == (2, 1, 2, 1)


def test_rebuilt_header_keeps_what_orchestra_needs(tmp_path):
    """GE Orchestra's Pfile.Load divides by npasses/nslices/da_xres (FPE when zero) and
    needs the unnamed rev-28 spans; its Mcsi parameters read rh_user7 and dfov (2026-12-08)."""
    from mrsi_pipeline.imaging.pfile import _read_header
    from mrsi_pipeline.synthetic.header import ORCHESTRA_FIELDS, OUTSIDE_READER_FIELDS

    assert set(ORCHESTRA_FIELDS) <= set(OUTSIDE_READER_FIELDS)
    tpl = _fake_pfile(tmp_path / "P00001.7")
    out = write_rebuilt_copy(tpl, tmp_path / "out" / "P00001.7")
    b = _read_header(out)
    assert (b.rhr_rh_npasses, b.rhr_rh_nslices, b.rhr_rh_da_xres) == (1, 1, 8)
    assert (b.rhr_rh_user7, b.rhi_dfov) == (37.0, 160.0)
    t, o = tpl.read_bytes(), out.read_bytes()
    for lo, hi in ((134, 138), (1396, 1400), (36912, 36924)):
        assert o[lo:hi] == t[lo:hi] and any(t[lo:hi])
    assert o[136 + 4000] == 0                        # other unnamed bytes still dropped


def test_unknown_revision_has_no_unnamed_spans(tmp_path):
    from mrsi_pipeline.synthetic.header import unnamed_spans

    class H:
        rhr_rh_rdbm_rev = 31.0
    with pytest.raises(ValueError, match="UNNAMED_SPANS"):
        unnamed_spans(H())


def test_phi_scan_finds_and_clears(tmp_path):
    tpl = _fake_pfile(tmp_path / "P00001.7")
    needles = template_identifiers(tpl)
    assert b"DOE^JANE" in needles and b"25844" in needles
    assert scan([tpl], needles)                   # the template itself is dirty
    out = write_rebuilt_copy(tpl, tmp_path / "clean" / "P00001.7",
                             overrides={"rhe_ex_no": 9901})
    # the data block is the template's (fake ramp here); only the header is checked
    assert not scan([out], [n for n in needles if n != b"25844"])
    assert b"25844" not in out.read_bytes()[:DATA_OFFSET]


def test_unknown_override_raises(tmp_path):
    tpl = _fake_pfile(tmp_path / "P00001.7")
    with pytest.raises(KeyError):
        rebuild(tpl, overrides={"not_a_field": 1})


def test_an_override_that_does_not_fit_raises(tmp_path):
    """rhe_ex_no is 16-bit: 99001 would wrap silently to a different exam."""
    tpl = _fake_pfile(tmp_path / "P00001.7")
    with pytest.raises(ValueError, match="does not fit"):
        rebuild(tpl, overrides={"rhe_ex_no": 99001})
