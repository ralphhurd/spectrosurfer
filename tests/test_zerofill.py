"""The recon grid size: 32 for every study, the header's rhr_rh_user4 recorded only.

testcsi23's header asks for 64; every later study says 32 for the same k-space.
Every step that places sub-voxels must use one value, so a fit's own grid
(its manifest) is what later steps read.
"""

from __future__ import annotations

import json
import struct
from types import SimpleNamespace

import pytest

from mrsi_pipeline.imaging import pfile as pf
from mrsi_pipeline.io.sources import manifest_zerofill


def _header(user4: int, matrix: int = 14):
    corners = {"tlhc": (-70, 70, 0), "trhc": (70, 70, 0), "brhc": (70, -70, 0)}
    h = {f"rhi_{c}_{ax}": v for c, xyz in corners.items() for ax, v in zip("RAS", xyz)}
    h.update({f"rhi_ctr_{ax}": 0.0 for ax in "RAS"})
    h.update(rhi_user8=45.0, rhi_user9=50.0, rhi_user10=10.0,
             rhi_user11=0.0, rhi_user12=0.0, rhi_user13=0.0,
             rhr_xcsi=matrix, rhr_ycsi=matrix, rhr_rh_user4=user4,
             rhi_psdname=b"slaser_cni\x00", rhi_te=30000, rhi_tr=1500000,
             rhs_se_desc=b"sLASER 30 CHESS\x00")
    return SimpleNamespace(**h)


@pytest.fixture
def pfile_with(tmp_path, monkeypatch):
    def make(user4, matrix=14):
        path = tmp_path / f"P{user4}.7"
        path.write_bytes(struct.pack("<f", 28.002))
        monkeypatch.setattr(pf, "_read_header", lambda _p: _header(user4, matrix))
        return path
    return make


def test_the_header_value_is_recorded_not_used(pfile_with):
    geom = pf.read_mrsi_geometry(pfile_with(64))
    assert geom.zerofill == pf.DEFAULT_ZEROFILL == 32
    assert geom.header_zerofill == 64
    assert geom.voxel_size == pytest.approx((140 / 32, 140 / 32))
    assert geom.interp_factor == pytest.approx(32 / 14)


def test_an_explicit_zerofill_wins(pfile_with):
    geom = pf.read_mrsi_geometry(pfile_with(32), zerofill=64)
    assert geom.zerofill == 64 and geom.header_zerofill == 32
    assert geom.center_index == 32


@pytest.mark.parametrize("size", [31, 12])
def test_an_unusable_zerofill_is_refused(pfile_with, size):
    with pytest.raises(ValueError, match="even and at least"):
        pf.read_mrsi_geometry(pfile_with(32), zerofill=size)


def test_a_single_voxel_is_exempt_from_the_grid_check():
    assert pf.check_zerofill(32, (1, 1)) == 32


def test_later_steps_read_the_fits_own_grid(tmp_path):
    (tmp_path / "s_recon_manifest.json").write_text(
        json.dumps({"acquisition": {"zerofill": 64, "header_zerofill": 64}}))
    assert manifest_zerofill(tmp_path, "s") == 64
    assert manifest_zerofill(tmp_path, "other") is None
    assert manifest_zerofill(None, "s") is None


def test_the_recon_and_segment_clis_take_the_option():
    from mrsi_pipeline.cli.segment import build_parser as segment_parser
    from mrsi_pipeline.recon.cli import build_parser as recon_parser

    base = ["--data-dir", "study"]
    for parser in (recon_parser(), segment_parser()):
        assert parser.parse_args(base + ["--zerofill", "64"]).zerofill == 64
        assert parser.parse_args(base).zerofill is None


def test_the_recon_tab_projects_and_fits_on_one_grid(qtbot, tmp_path):
    pytest.importorskip("pytestqt")
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    assert tab.zerofill_spin.value() == 32
    tab.zerofill_spin.setValue(64)
    staged, pfile = tmp_path / "staged", tmp_path / "staged" / "1_4_1_pfile.7" / "P1.7"
    r = tab.build_argv(data_dir=str(staged), pfile=pfile, scan_id="s_4")
    p = tab._project_argv(staged, pfile, tmp_path / "l.mgz", "s_4", str(tmp_path))
    assert r[r.index("--zerofill") + 1] == p[p.index("--zerofill") + 1] == "64"
    tab.apply_settings({"zerofill": 32})
    assert tab.zerofill_spin.value() == 32
