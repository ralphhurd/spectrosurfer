"""Window/level logic and a render smoke test (synthetic, headless)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import matplotlib

matplotlib.use("Agg")

from mrsi_pipeline.imaging.dicom import Volume
from mrsi_pipeline.imaging.figures import auto_window, render_panel_D, resolve_window
from mrsi_pipeline.imaging.pfile import MRSIGeometry
from mrsi_pipeline.imaging.figures import lut_path

#: Panel E draws in FreeSurfer's own colours, read from a FastSurfer checkout's
#: FreeSurferColorLUT.txt. Not vendored (it is FreeSurfer's file); a machine without
#: FastSurfer -- the CI runner -- skips the tests that render panel E.
needs_lut = pytest.mark.skipif(not lut_path().is_file(),
                               reason="FreeSurferColorLUT.txt not found (no FastSurfer checkout)")


def test_auto_window_uses_nonzero_percentiles():
    data = np.zeros((10, 10, 10))
    data[2:8, 2:8, 2:8] = np.linspace(10, 110, 6 * 6 * 6).reshape(6, 6, 6)
    w = auto_window(data, 1, 99)
    assert 10 <= w.vmin < w.vmax <= 110


def test_auto_window_whitens_white_matter_not_scalp_fat():
    # A GE-like head: noisy nonzero background, a big WM block, GM, and a thin
    # very bright fat shell. The old 1/99 percentile window put white at the fat.
    rng = np.random.default_rng(0)
    data = rng.uniform(1, 80, (60, 60, 60))                 # background noise, nonzero
    data[10:50, 10:50, 10:50] = rng.normal(1300, 60, (40, 40, 40))   # GM
    data[13:47, 13:47, 13:47] = rng.normal(1900, 60, (34, 34, 34))   # WM (the bulk, as in a head)
    data[8:52, 8:52, 8:10] = 5000                           # scalp fat
    w = auto_window(data)
    assert w.vmin == 0.0
    assert 1.2 * 1900 < w.vmax < 1.7 * 1900                 # WM shows light grey, fat saturates
    assert auto_window(data, 1, 99).vmax > 4000             # the percentile mode still exists


def test_resolve_window_precedence():
    data = np.arange(100, dtype=float).reshape(10, 10)
    # explicit level/window wins
    w = resolve_window(data, level=50, window=20)
    assert (w.vmin, w.vmax) == (40, 60)
    # clip percentiles
    w = resolve_window(data, clip=(0, 100))
    assert w.vmin == pytest.approx(1.0) and w.vmax == pytest.approx(99.0)


def _synthetic_scene():
    # 60mm iso volume, 1mm, centered at origin; a bright central cube.
    n = 60
    data = np.zeros((n, n, n), np.float32)
    data[20:40, 20:40, 20:40] = 100.0
    aff = np.eye(4)
    aff[:3, 3] = [-n / 2, -n / 2, -n / 2]
    vol = Volume(data=data, affine=aff)
    geom = MRSIGeometry(
        center=np.zeros(3), row_dir=np.array([1.0, 0, 0]), col_dir=np.array([0, 1.0, 0]),
        normal=np.array([0, 0, 1.0]), fov=(32.0, 32.0), slice_thickness=10.0,
        matrix=(16, 16), zerofill=32, press_center=np.zeros(3),
        press_size=np.array([15.0, 15.0, 10.0]), psd="probe", revision=30.0,
    )
    return vol, geom


def test_render_panel_D_smoke():
    vol, geom = _synthetic_scene()
    fig, info = render_panel_D(vol, geom, fov=40, px=80)
    assert "oblique" in info
    assert fig.axes  # produced an axis with content
    import matplotlib.pyplot as plt

    plt.close(fig)


@needs_lut
def test_panel_e_has_the_same_orientation_as_panel_d():
    """Anterior/superior at the top — the same way up as every other panel.

    Panel E sampled with ``+col_dir`` while panel D (and A/B's MRSI view) use
    ``-col_dir``, which is what puts A/S at the top. The result was a panel E
    flipped vertically relative to the rest of Figure 2 — the segmentation
    figure rendered upside down, with P/I above A/S.
    """
    from mrsi_pipeline.imaging.figures import render_panel_E

    vol, geom = _synthetic_scene()
    labels = Volume(data=np.zeros_like(vol.data, dtype=np.int16), affine=vol.affine)

    _, info_d = render_panel_D(vol, geom, fov=40, px=80)
    fig_e, info_e = render_panel_E(vol, labels, geom, fov=40, px=80)

    assert np.allclose(info_e["plane"].v_dir, info_d["oblique"].v_dir)
    assert np.allclose(info_e["plane"].u_dir, info_d["oblique"].u_dir)
    # The labels must be sampled on that same plane, or the overlay slides.
    assert np.allclose(info_e["seg"].v_dir, info_e["plane"].v_dir)
    # Titled for any scan: a cortical grid shows cortical parcels, not "subcortical".
    assert fig_e.axes[0].get_title() == "E  segmentation, MRSI plane"

    import matplotlib.pyplot as plt
    plt.close(fig_e)


@needs_lut
def test_panel_e_labels_anterior_superior_at_the_top():
    """The marker itself, not just the axis: A/S on top, P/I at the bottom.

    ⚠️ Uses an **ACPC-oblique** prescription, not ``_synthetic_scene``'s. That
    one's ``col_dir`` is +y (anterior), which is not how a real MRSI slab is
    prescribed, and under the display convention it legitimately puts P on top.
    The orientation RH reported is only reproducible against a realistic
    ``col_dir`` — posterior-inferior, as testcsi53's is.
    """
    from mrsi_pipeline.imaging.figures import _anat_label, render_panel_E

    vol, _ = _synthetic_scene()
    labels = Volume(data=np.zeros_like(vol.data, dtype=np.int16), affine=vol.affine)
    col = np.array([0.0, -0.92, -0.39])  # posterior and inferior, ~23 deg tilt
    geom = MRSIGeometry(
        center=np.zeros(3), row_dir=np.array([1.0, 0, 0]), col_dir=col,
        normal=np.cross(np.array([1.0, 0, 0]), col),
        fov=(32.0, 32.0), slice_thickness=10.0, matrix=(16, 16), zerofill=32,
        press_center=np.zeros(3), press_size=np.array([15.0, 15.0, 10.0]),
        psd="probe", revision=30.0,
    )
    fig, info = render_panel_E(vol, labels, geom, fov=40, px=80)

    top = _anat_label(info["plane"].v_dir)
    bottom = _anat_label(-info["plane"].v_dir)
    assert "A" in top and "P" in bottom, f"top={top} bottom={bottom}"

    import matplotlib.pyplot as plt
    plt.close(fig)


@needs_lut
def test_panel_e_fov_grows_to_fit_an_oversized_box():
    """A box larger than the default FOV must not be clipped.

    The sampled anatomy + segmentation has to cover the whole grid, or panel E
    lies about coverage. An oblique CSI whose in-plane box is ~104 mm ran off the
    top and bottom of the fixed 90 mm FOV, so the grid sat over unsampled margin
    and the segmentation looked like it "did not cover the grid".
    """
    from mrsi_pipeline.imaging.figures import render_panel_E
    from mrsi_pipeline.imaging.grid import press_polygon

    vol, small_geom = _synthetic_scene()
    labels = Volume(data=np.zeros_like(vol.data, dtype=np.int16), affine=vol.affine)
    big = MRSIGeometry(
        center=np.zeros(3), row_dir=np.array([1.0, 0, 0]), col_dir=np.array([0, 1.0, 0]),
        normal=np.array([0, 0, 1.0]), fov=(32.0, 32.0), slice_thickness=10.0,
        matrix=(16, 16), zerofill=32, press_center=np.zeros(3),
        press_size=np.array([30.0, 104.0, 10.0]), psd="probe", revision=30.0,
    )
    fig, info = render_panel_E(vol, labels, big, fov=90, px=100)
    plane = info["plane"]
    xmin, xmax, ymin, ymax = plane.extent
    pp = press_polygon(big, plane)
    assert pp[:, 1].max() < ymax and pp[:, 1].min() > ymin  # box fits vertically
    assert pp[:, 0].max() < xmax and pp[:, 0].min() > xmin  # and horizontally
    assert plane.fov_v > 90  # it grew

    # a box that already fits keeps the tighter default -- no needless zoom-out.
    _, info_small = render_panel_E(vol, labels, small_geom, fov=90, px=100)
    assert info_small["plane"].fov_v == 90

    import matplotlib.pyplot as plt
    plt.close(fig)


@needs_lut
def test_render_spectra_on_seg_draws_a_yellow_trace_per_voxel():
    """Panel C+E: one spectrum per analyzed sub-voxel, over the segmentation.

    The spectrum→cell pairing is by ``positions`` (fids' raster order, which equals
    ``geom.analyzed_indices()``); a mismatch would be read as an anatomical finding.
    """
    from mrsi_pipeline.imaging.figures import render_spectra_on_seg

    vol, geom = _synthetic_scene()
    labels = Volume(data=np.zeros_like(vol.data, dtype=np.int16), affine=vol.affine)
    positions = list(geom.analyzed_indices())
    ppm = np.linspace(4.0, 1.0, 40)
    spectra = np.random.default_rng(0).standard_normal((len(positions), 40))

    fig, info = render_spectra_on_seg(vol, labels, geom, positions, ppm, spectra,
                                      fov=40, px=80)
    ax = fig.axes[0]
    yellow = [ln for ln in ax.lines if ln.get_color() == "yellow"]
    # one trace per voxel, plus the PRESS box outline
    assert len(yellow) >= len(positions)
    assert "plane" in info

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_lut_follows_fastsurfer_home(tmp_path, monkeypatch):
    """The colour table is found where FastSurfer actually is, not on a Desktop.

    Hardcoding `~/Desktop/FastSurfer` meant a headless server segmented fine —
    36 minutes of it — and then failed on panel E alone, with an error naming a
    Desktop directory that host does not have.
    """
    from mrsi_pipeline.imaging.figures import lut_path

    home = tmp_path / "FastSurfer"
    monkeypatch.setenv("FASTSURFER_HOME", str(home))
    assert lut_path() == home / "FastSurferCNN/config/FreeSurferColorLUT.txt"
    # An explicit home (the --fastsurfer flag) still wins over the environment.
    other = tmp_path / "elsewhere"
    assert lut_path(other) == other / "FastSurferCNN/config/FreeSurferColorLUT.txt"


def test_missing_lut_says_what_to_set(tmp_path, monkeypatch):
    """A bare FileNotFoundError on a path the user never chose is unactionable."""
    import pytest

    from mrsi_pipeline.imaging.figures import read_freesurfer_lut

    monkeypatch.setenv("FASTSURFER_HOME", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="FASTSURFER_HOME"):
        read_freesurfer_lut()


def test_server_fallback_prefers_home_over_desktop(tmp_path, monkeypatch):
    """~/FastSurfer is the conventional server location; a server has no Desktop."""
    from mrsi_pipeline.segmentation import fastsurfer

    monkeypatch.delenv("FASTSURFER_HOME", raising=False)
    server = tmp_path / "FastSurfer"
    server.mkdir()
    monkeypatch.setattr(fastsurfer, "DEFAULT_HOMES",
                        (server, tmp_path / "Desktop" / "FastSurfer"))
    assert fastsurfer.default_home() == server


@needs_lut
def test_render_panel_ce_from_fids_and_save_all_files_it(tmp_path):
    """render_panel_ce is the one CE path (recon, mrsi-figures, GUI); save_all
    writes a live figure or copies the recon's PNG as <exam>_panelCE.png."""
    from mrsi_pipeline.imaging.render import (FigureResult, find_panel_ce,
                                              render_panel_ce, save_all)
    from mrsi_pipeline.grid.reconcile import GridSpec

    vol, geom = _synthetic_scene()
    labels = Volume(data=np.zeros_like(vol.data, dtype=np.int16), affine=vol.affine)
    cols = sorted({c for c, _ in geom.analyzed_indices()})
    rows = sorted({r for _, r in geom.analyzed_indices()})
    grid = GridSpec(col_min=cols[0], col_max=cols[-1], row_min=rows[0], row_max=rows[-1])
    n = grid.n_cols * grid.n_rows
    t = np.arange(4096) / 5000.0
    fids = np.exp(2j * np.pi * 345 * t)[None, :] * np.ones((n, 1)) \
        + 0.01 * np.random.default_rng(0).standard_normal((n, 4096))
    fig = render_panel_ce(vol, labels, geom, fids, grid, sw=5000.0, hzppm=127.76, fov=40)

    import matplotlib.pyplot as plt
    blank = plt.figure()
    result = FigureResult(figA=blank, infoA={}, figD=blank, infoD={})
    written = save_all(result, tmp_path, geom, exam="99", panel_ce=fig)
    assert (tmp_path / "99_figures" / "99_panelCE.png") in written
    # a recon PNG is copied under the same name, and found by scan id
    recon_png = tmp_path / "99_figures" / "scan_4_panelCE.png"
    recon_png.write_bytes((tmp_path / "99_figures" / "99_panelCE.png").read_bytes())
    assert find_panel_ce(tmp_path, scan_id="scan_4", exam="99") == recon_png
    plt.close("all")
