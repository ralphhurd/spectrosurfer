"""The visual-QC grid: the phantom across the two axes arm 1 will cross."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.display import (DEFAULT_SIGMAS, DISPLAY_WATER_RATIO,
                                       phantom_grid, render_phantom_grid)
from mrsi_pipeline.sim.phantom import MIN_WATER_RATIO_FOR_ECC
from mrsi_pipeline.sim.truth import GroundTruth

POINTS, DWELL, HZPPM = 512, 2e-4, 127.8


@pytest.fixture
def truth():
    ppm = np.linspace(4.3, 0.1, 400)
    def line(centre, width=0.01):
        return width**2 / ((ppm - centre) ** 2 + width**2)
    return GroundTruth(
        ppm=ppm, amplitudes={"NAA": 2.0, "Cre": 1.0},
        unit_curves={"NAA": line(2.01), "Cre": line(3.03)},
        composite=np.full_like(ppm, 0.05),
    )


def _grid(truth, **kw):
    return phantom_grid(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                        matrix=(8, 8), linewidths=(0.05, 0.09),
                        sigmas=(1e-3, 8e-3), **kw)


def test_the_display_water_level_matches_the_real_studies(truth):
    """testcsi53 runs 11-26x; a QC panel simulating something else is misleading."""
    assert MIN_WATER_RATIO_FOR_ECC <= DISPLAY_WATER_RATIO <= 60.0


def test_every_cell_is_rendered_with_its_truth(truth):
    data = _grid(truth)
    assert set(data["cells"]) == {(r, c) for r in range(2) for c in range(2)}
    assert set(data["truths"]) == {0, 1}
    for cell in data["cells"].values():
        assert cell["noise_sd"] > 0
        assert np.all(np.isfinite(cell["spectrum"]))


def test_snr_falls_as_the_line_broadens_at_fixed_noise(truth):
    """RH: "SNR should go down as linewidth increases."

    Noise is one sigma per column, so a broader line spreads the same signal
    energy over more points and its peak drops. This is the coupling itself, and
    it must be visible in the panel rather than normalised away.
    """
    data = _grid(truth)
    for col in range(2):
        narrow = data["cells"][(0, col)]["spectrum"].max()
        broad = data["cells"][(1, col)]["spectrum"].max()
        assert broad < narrow


def test_more_noise_lowers_the_normalised_peak(truth):
    data = _grid(truth)
    for row in range(2):
        assert (data["cells"][(row, 1)]["spectrum"].max()
                < data["cells"][(row, 0)]["spectrum"].max())


def test_it_writes_a_figure(truth, tmp_path):
    out = render_phantom_grid(_grid(truth), tmp_path / "g.png")
    assert out.exists() and out.stat().st_size > 5000


def test_the_default_sigmas_span_the_specified_snr_range(truth):
    """RH's spec is 2-15 per voxel; the defaults bracket it with a high anchor."""
    assert len(DEFAULT_SIGMAS) >= 4
    assert DEFAULT_SIGMAS == tuple(sorted(DEFAULT_SIGMAS))
    assert DEFAULT_SIGMAS[-1] / DEFAULT_SIGMAS[0] > 10
