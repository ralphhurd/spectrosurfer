"""Overdiscrete B0-corrected reconstruction (Kirchner 2017), the pure parts."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.recon import overdiscrete as od
from mrsi_pipeline.recon.spatial import image_to_kspace, kspace_to_image_inverse, \
    zerofill_image, zerofill_quadrants

SW = 2000.0


def _combined(n=16, t=256, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, n, t)) + 1j * rng.normal(size=(n, n, t))


def test_fermi_match_reproduces_the_documented_psf_widths():
    assert od.fermi_psf_fwhm(16) == pytest.approx(1.48, abs=0.01)
    assert od.psf_fwhm(np.ones(16)) == pytest.approx(1.20, abs=0.02)   # boxcar
    srf = od.srf_fwhm_for_psf(16, od.fermi_psf_fwhm(16))
    assert od.psf_fwhm(od.gaussian_window(16, srf)) == pytest.approx(
        od.fermi_psf_fwhm(16), rel=0.01)


def test_srf_weights_keep_the_isocentre_and_sum_to_one():
    w = od.srf_weights(64, 32, sigma_fine=2.0)
    assert w.shape == (32, 64)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.argmax(w[16]) == 32                    # output 16 sits on fine 32
    assert np.argmax(w[17]) == 34                    # factor 2 between the grids
    assert w[0, 63] > w[0, 10]                       # periodic: wraps at the edge


def test_with_no_alignment_it_is_a_gaussian_kspace_filter():
    # The null that makes the method's gain attributable to the alignment alone.
    n, size, factor = 16, 32, 4
    combined = _combined(n)
    srf = 1.224                                       # acquired voxels
    got = od.overdiscrete_volume(combined, SW, size, fov_mm=160.0,
                                 settings=od.OverdiscreteSettings(
                                     factor=factor, srf_fwhm_mm=srf * 10.0,
                                     b0_source="none")).volume
    # Same Gaussian, applied as a k-space window on the acquired grid.
    k = image_to_kspace(combined)                    # DC at index 0 (fft convention)
    g = np.fft.ifftshift(od.gaussian_window(n, srf))
    ref = kspace_to_image_inverse(zerofill_quadrants(k * g[:, None, None] * g[None, :, None],
                                                     size))
    assert np.abs(got - ref).max() / np.abs(ref).max() < 2e-3


def test_alignment_removes_a_known_frequency():
    t = np.arange(512) / SW
    fine = np.exp(2j * np.pi * 7.5 * t)[None, None, :] * np.ones((4, 4, 1))
    out = od.align(fine, np.full((4, 4), 7.5), SW)
    assert np.allclose(out, 1.0)


def test_water_field_recovers_a_smooth_field_and_fills_where_there_is_no_water():
    n, nt = 32, 512
    t = np.arange(nt) / SW
    yy, xx = np.mgrid[:n, :n]
    field = 3.0 * np.sin(2 * np.pi * xx / n) + 2.0 * np.cos(2 * np.pi * yy / n)
    amp = np.ones((n, n))
    amp[:4] = 0.0                                    # no water in four rows
    fine = amp[..., None] * np.exp(2j * np.pi * field[..., None] * t) * np.exp(-t / 0.08)
    est = od.water_field(fine, SW, smooth=0)
    assert np.abs(est[4:] - field[4:]).max() < 0.05
    assert np.allclose(est[:4], est[4:5].repeat(4, 0), atol=1e-9)   # nearest fill


def test_map_sign_and_offset_are_measured_not_assumed():
    rng = np.random.default_rng(3)
    m = rng.normal(0, 10, 500)
    water = -1 * m + 3.0 + rng.normal(0, 0.3, 500)
    s, c = od.fit_map_sign_offset(m, water)
    assert s == -1 and c == pytest.approx(3.0, abs=0.1)


def test_a_map_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="needs a"):
        od.overdiscrete_volume(_combined(), SW, 32, fov_mm=160.0,
                               settings=od.OverdiscreteSettings(b0_source="map"),
                               field_hz=np.zeros((10, 10)))


def test_a_map_with_the_opposite_sign_and_an_offset_is_fitted_against_the_water():
    n, nt, factor = 8, 512, 4
    t = np.arange(nt) / SW
    yy, xx = np.mgrid[:n * factor, :n * factor]
    field = 4.0 * np.sin(2 * np.pi * xx / (n * factor))
    # An acquired-grid image whose fine zero-fill carries this field is awkward
    # to build exactly, so drive the fine-grid steps directly.
    fine = np.exp(2j * np.pi * field[..., None] * t) * np.exp(-t / 0.08)
    water, good = od.water_field_mask(fine, SW, smooth=0)
    s, c = od.fit_map_sign_offset((-(field - 3.0))[good], water[good])
    assert s == -1 and c == pytest.approx(3.0, abs=0.1)


def test_smooth_field_has_the_requested_between_voxel_sd_and_intravoxel_structure():
    from mrsi_pipeline.sim.phantom import smooth_field

    f = smooth_field((64, 64), (160.0, 160.0), between_voxel_sd_hz=2.21, acquired=(16, 16),
                     seed=1)
    means = f.reshape(16, 4, 16, 4).mean(axis=(1, 3))
    assert means.std() == pytest.approx(2.21, rel=1e-6)
    within = (f.reshape(16, 4, 16, 4) - means[:, None, :, None]).std()
    assert within > 0.1                       # real intravoxel variation


def test_the_recon_tab_passes_kirchner_and_greys_the_fermi_controls(qtbot):
    pytest.importorskip("pytestqt")
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    assert "--spatial" not in tab.build_argv()          # default path unchanged
    assert not tab.b0_source_combo.isEnabled()
    tab.apply_settings({"spatial": "kirchner", "b0_source": "map"})
    argv = tab.build_argv()
    assert argv[argv.index("--spatial") + 1] == "kirchner"
    assert argv[argv.index("--b0-source") + 1] == "map"
    assert not tab.fermi_check.isEnabled() and not tab.fermi_diameter.isEnabled()
    assert tab.b0_source_combo.isEnabled()
    tab.apply_settings({"spatial": "kirchner", "b0_source": "ecc"})
    argv = tab.build_argv()
    assert argv[argv.index("--b0-source") + 1] == "ecc"
    # The water-reference combo reaches the Kirchner path's ECC too.
    tab.apply_settings({"spatial": "kirchner", "ecc_reference": "smooth"})
    argv = tab.build_argv()
    assert argv[argv.index("--od-ecc-reference") + 1] == "smooth"
    tab.apply_settings({"spatial": "kirchner", "ecc_reference": "brick"})
    argv = tab.build_argv()
    assert argv[argv.index("--od-ecc-reference") + 1] == "brick"


def test_the_cli_takes_the_kirchner_options():
    from mrsi_pipeline.recon.cli import build_parser

    a = build_parser().parse_args(["--data-dir", "s", "--spatial", "kirchner",
                                   "--b0-source", "map", "--od-factor", "5"])
    assert (a.spatial, a.b0_source, a.od_factor, a.srf_fwhm_mm) == ("kirchner", "map", 5, None)
    assert build_parser().parse_args(["--data-dir", "s"]).spatial == "fermi"


def test_the_ecc_source_runs_full_ecc_on_the_fine_grid():
    n, t = 16, 256
    combined = _combined(n, t) * 0.01
    tt = np.arange(t) / SW
    combined[6:10, 6:10] += 50.0 * np.exp(2j * np.pi * 6.0 * tt) * np.exp(-tt / 0.1)  # water
    res = od.overdiscrete_volume(combined, SW, 32, fov_mm=160.0,
                                 settings=od.OverdiscreteSettings(b0_source="ecc"))
    assert res.volume.shape == (32, 32, t) and np.isfinite(res.volume).all()
    assert res.b0_source == "ecc" and np.allclose(res.df0, 0.0)
