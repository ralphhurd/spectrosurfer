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


def test_auto_window_uses_nonzero_percentiles():
    data = np.zeros((10, 10, 10))
    data[2:8, 2:8, 2:8] = np.linspace(10, 110, 6 * 6 * 6).reshape(6, 6, 6)
    w = auto_window(data, 1, 99)
    assert 10 <= w.vmin < w.vmax <= 110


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
