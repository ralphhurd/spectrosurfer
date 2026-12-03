"""Phase stats + editable exports (synthetic) and a gated CLI integration run."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("tifffile")
pytest.importorskip("roifile")

from mrsi_pipeline.imaging.dicom import Volume
from mrsi_pipeline.imaging.grid import CellPolygon
from mrsi_pipeline.imaging.phase_stats import phase_stats
from mrsi_pipeline.imaging.pfile import MRSIGeometry
from mrsi_pipeline.imaging.reslice import Plane


def _geom(zerofill=32, fov=160.0):
    return MRSIGeometry(
        center=np.zeros(3), row_dir=np.array([1.0, 0, 0]), col_dir=np.array([0, 1.0, 0]),
        normal=np.array([0, 0, 1.0]), fov=(fov, fov), slice_thickness=10.0,
        matrix=(16, 16), zerofill=zerofill, press_center=np.zeros(3),
        press_size=np.array([45.0, 50.0, 10.0]), psd="probe", revision=30.0,
    )


def _linear_phase_volume(slope_hz_per_mm=0.5, half=90, spacing=1.0):
    n = int(2 * half / spacing) + 1
    xs = (np.arange(n) - n // 2) * spacing
    data = np.broadcast_to(slope_hz_per_mm * xs[:, None, None], (n, n, n)).astype(np.float32).copy()
    aff = np.diag([spacing, spacing, spacing, 1.0])
    aff[:3, 3] = [-half, -half, -half]
    return Volume(data=data, affine=aff)


def test_phase_stats_counts_and_gradient():
    g = _geom()
    vol = _linear_phase_volume(slope_hz_per_mm=0.5)
    df = phase_stats(g, vol, include_subvoxels=True)
    macro = df[df.level == "3x3"]
    assert len(macro) == 9
    assert (df.level == "sub").sum() == 81
    assert set(macro.label) == {"UL", "UC", "UR", "CL", "CC", "CR", "BL", "BC", "BR"}
    # phase = 0.5 * R, so mean_hz should track the R coordinate.
    assert np.corrcoef(macro.R, macro.mean_hz)[0, 1] > 0.999
    assert macro.mean_hz.max() == pytest.approx(0.5 * macro.R.max(), abs=0.5)


def test_phase_stats_macro_only():
    df = phase_stats(_geom(), _linear_phase_volume(), include_subvoxels=False)
    assert set(df.level) == {"3x3"} and len(df) == 9


def test_analyzed_shape_odd_rounding():
    # 5 mm voxel (160/32) -> 9x9; 4.375 mm voxel (140/32) -> 9x11.
    assert _geom(fov=160).analyzed_shape() == (9, 9)
    g = _geom(fov=140)
    assert g.analyzed_shape() == (9, 11)
    idx = g.analyzed_indices()
    assert idx[0] == (12, 11) and idx[-1] == (20, 21) and len(idx) == 99


def test_phase_stats_nonsquare_grid():
    g = _geom(fov=140)  # 9x11
    df = phase_stats(g, _linear_phase_volume(), include_subvoxels=True)
    assert (df.level == "3x3").sum() == 9  # macro stays central 9x9
    assert (df.level == "sub").sum() == 99  # sub-voxels cover the full 9x11
    ap = [int(lbl.split(",")[1]) for lbl in df[df.level == "sub"].label]
    assert min(ap) == 11 and max(ap) == 21


def test_anat_label():
    from mrsi_pipeline.imaging.figures import _anat_label

    assert _anat_label([0, 1, 0]) == "A"
    assert _anat_label([0, -1, 0]) == "P"
    assert _anat_label([-1, 0, 0]) == "L"
    assert _anat_label([1, 0, 0]) == "R"
    assert _anat_label([0, 0.972, 0.234]) == "A/S"  # ACPC-oblique vertical
    assert _anat_label([0, 0.985, 0.17]) == "A/S"   # testcsi56: 9.8 deg tilt
    assert _anat_label([0, 0.998, 0.06]) == "A"     # 3.4 deg: still plain axial-ish


def _plane():
    return Plane(image=np.zeros((100, 100), np.float32), center=np.zeros(3),
                 u_dir=np.array([1.0, 0, 0]), v_dir=np.array([0, 1.0, 0]),
                 fov_u=50.0, fov_v=50.0)


def test_export_roundtrip(tmp_path):
    import roifile
    import tifffile

    from mrsi_pipeline.imaging.export import save_plane_tiff, save_polygons_json, save_rois

    pl = _plane()
    pl.image[40:60, 40:60] = 1000.0
    t = save_plane_tiff(pl, tmp_path / "t1.tif", "t1")
    assert tifffile.imread(t).dtype == np.uint16
    ph = save_plane_tiff(pl, tmp_path / "ph.tif", "phase")
    assert tifffile.imread(ph).dtype == np.float32

    polys = [
        CellPolygon("a", np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], float), "cyan"),
        CellPolygon("b", np.array([[0, 0], [5, 0], [5, 5], [0, 5]], float), "red"),
    ]
    z = save_rois(polys, pl, tmp_path / "RoiSet.zip")
    rois = roifile.roiread(str(z))
    assert [r.name for r in rois] == ["a", "b"]
    j = save_polygons_json(polys, pl, tmp_path / "polys.json")
    import json

    assert len(json.loads(j.read_text())) == 2


# --- gated CLI integration on the real data ------------------------------

DATA = Path(os.environ.get("MRSI_TEST_IMAGES_EXAM", "/Users/ralphh/Desktop/mrsi_data/testcsi_test"))
EXAM = "32599"


@pytest.mark.skipif(
    # Both the T1 DICOM and the P-file must be there. (It read ``not A and B``, so
    # with neither present -- the CI runner -- it ran and failed instead of skipping.)
    not ((DATA / f"{EXAM}_2_1.dicom").exists() and (DATA / f"{EXAM}_5_1_pfile.7").exists()),
    reason="reference imaging data not present",
)
def test_cli_end_to_end(tmp_path):
    from mrsi_pipeline.imaging.cli import main

    # Discovery + auto exam; output is grouped into <exam>_figures/ with prefixes.
    rc = main(["--data-dir", str(DATA), "--out-dir", str(tmp_path), "--export-editable"])
    assert rc == 0
    fig = tmp_path / f"{EXAM}_figures"
    # Named by scan id, so each MRSI series of a study keeps its own A/B/D.
    from mrsi_pipeline.io.config import detect_scan_id
    scan = detect_scan_id(DATA)
    for name in ["panelA.png", "panelB.png", "panelD.png", "phase_stats.csv"]:
        assert (fig / f"{scan}_{name}").exists()
    assert (fig / "editable" / f"{scan}_D_grid_RoiSet.zip").exists()
