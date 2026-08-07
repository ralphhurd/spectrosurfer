"""Panel C: the sub-voxel spectra on a shared, noise-normalised scale.

The panel is read qualitatively, which is exactly why the mechanical parts have
to be right: a transposed grid or a mis-scaled axis produces a picture that
looks like an anatomical finding.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.grid.reconcile import GridSpec
from mrsi_pipeline.recon.spectra import (
    _positions,
    render_spectral_grid,
    spectral_grid,
)

SW = 5000.0
HZPPM = 127.765093
POINTS = 2048


def _noise(n_voxels: int, sd: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(0, sd, (n_voxels, POINTS))
            + 1j * rng.normal(0, sd, (n_voxels, POINTS)))


def test_normalisation_puts_pure_noise_at_unit_scale():
    """The y axis claims units of noise SD, so noise must come out near 1.

    The sqrt(N) between a time-domain SD and an unnormalised FFT's spectral SD
    is a single constant across the grid — invisible in the picture, but it
    would make the axis label wrong.
    """
    fids = _noise(16, 3.7)
    # What spatial_noise measures: the per-voxel time-domain SD. Complex noise
    # of SD `sd` per component has |z| variance 2*sd^2.
    measured = np.sqrt((np.abs(fids) ** 2).mean(axis=1))

    # The whole spectrum, not the 4 ppm display window: ~200 points per voxel
    # leaves the sample SD itself uncertain at the level being asserted.
    _, spectra = spectral_grid(fids, sw=SW, hzppm=HZPPM, noise_sd=measured,
                               ppm_range=(24.0, -14.0))
    # Real part of complex noise: half the power, hence 1/sqrt(2).
    assert spectra.std() == pytest.approx(1 / np.sqrt(2), rel=0.05)


def test_normalisation_equalises_voxels_of_different_noise():
    """A shared scale is only comparable if each voxel is in its own units."""
    quiet, loud = _noise(1, 1.0, seed=1), _noise(1, 10.0, seed=2)
    fids = np.vstack([quiet, loud])
    measured = np.sqrt((np.abs(fids) ** 2).mean(axis=1))

    _, spectra = spectral_grid(fids, sw=SW, hzppm=HZPPM, noise_sd=measured)
    assert spectra[0].std() == pytest.approx(spectra[1].std(), rel=0.1)

    # Without normalisation the loud voxel dominates the shared scale entirely.
    _, raw = spectral_grid(fids, sw=SW, hzppm=HZPPM)
    assert raw[1].std() > 5 * raw[0].std()


def test_display_window_is_the_fitted_range():
    ppm, spectra = spectral_grid(_noise(1, 1.0), sw=SW, hzppm=HZPPM,
                                 ppm_range=(4.3, 0.1))
    assert ppm.min() >= 0.1 and ppm.max() <= 4.3
    assert spectra.shape[1] == len(ppm)
    assert spectra.shape[1] < POINTS  # the window really is a window


def test_panel_order_is_the_fid_raster_order():
    """Columns are the inner loop — the order ReconResult.fids returns.

    Getting this backwards mirrors the panel about the diagonal, which on a
    square grid is entirely plausible and completely wrong.
    """
    grid = GridSpec(col_min=13, col_max=15, row_min=13, row_max=14)
    assert _positions(grid) == [
        (13, 13), (14, 13), (15, 13),
        (13, 14), (14, 14), (15, 14),
    ]


def test_a_mismatched_grid_is_refused(tmp_path):
    pytest.importorskip("matplotlib")
    grid = GridSpec(col_min=13, col_max=15, row_min=13, row_max=15)  # 9
    with pytest.raises(ValueError, match="refusing to guess"):
        render_spectral_grid(_noise(4, 1.0), grid, tmp_path / "c.png",
                             sw=SW, hzppm=HZPPM)


def test_render_writes_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    grid = GridSpec(col_min=13, col_max=15, row_min=13, row_max=14)
    fids = _noise(6, 1.0)
    out = render_spectral_grid(
        fids, grid, tmp_path / "panelC.png", sw=SW, hzppm=HZPPM,
        noise_sd=np.sqrt((np.abs(fids) ** 2).mean(axis=1)),
        title="scan — Fermi OFF",
    )
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_dead_voxel_does_not_take_the_scale_with_it(tmp_path):
    """A zero-noise voxel would divide by zero and blank the shared limits."""
    pytest.importorskip("matplotlib")
    grid = GridSpec(col_min=13, col_max=14, row_min=13, row_max=13)
    fids = _noise(2, 1.0)
    fids[1] = 0
    sd = np.sqrt((np.abs(fids) ** 2).mean(axis=1))
    assert sd[1] == 0

    out = render_spectral_grid(fids, grid, tmp_path / "c.png", sw=SW,
                               hzppm=HZPPM, noise_sd=sd)
    assert out.exists()
