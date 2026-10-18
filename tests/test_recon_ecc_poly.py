"""Coello-style spatio-temporal polynomial ECC reference (recon/ecc.py)."""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.recon import ecc

SW = 5000.0
N = 2048
T = np.arange(N) / SW


def _water(freq, eddy_amp, *, noise=0.0, seed=0, phi0=None, amp=None):
    """Residual water per voxel: frequency map (Hz), eddy amplitude map (rad)."""
    rows, cols = freq.shape
    rng = np.random.default_rng(seed)
    phase = (2 * np.pi * freq[..., None] * T + eddy_amp[..., None] * np.exp(-T / 0.03))
    if phi0 is not None:
        phase = phase + phi0[..., None]
    a = np.ones((rows, cols)) if amp is None else amp
    w = a[..., None] * np.exp(1j * phase) * np.exp(-T / 0.08)
    if noise:
        w = w + noise * (rng.normal(size=w.shape) + 1j * rng.normal(size=w.shape))
    return w, phase


def _grid(n=16):
    ii, jj = np.mgrid[:n, :n]
    return (ii - n / 2) / (n / 2), (jj - n / 2) / (n / 2)


def _tv(phase):
    """Time-varying part only, over the stretch where water is measurable."""
    return (phase - phase[..., :1])[..., :400]


def test_a_smooth_field_is_recovered_better_than_voxel_by_voxel():
    u, v = _grid()
    freq = 3.0 * u + 2.0 * v ** 2                 # smooth B0
    eddy = 0.6 + 0.3 * u * v                      # smooth eddy amplitude
    def err(phase, truth):
        return np.sqrt(np.mean((_tv(phase) - _tv(truth)) ** 2))

    clean, truth = _water(freq, eddy)
    # Both share a small bias from the tapered low-pass; noise is what differs.
    floor = err(ecc.ecc_phase(clean, SW, reference="smooth"), truth)
    w, _ = _water(freq, eddy, noise=0.15)
    excess_own = err(ecc.ecc_phase(w, SW, reference="smooth"), truth) - floor
    excess_poly = err(ecc.spatiotemporal_phase(w, SW, order=4), truth) - floor
    assert excess_poly < 0.2 * excess_own


def test_poly_eddy_keeps_each_voxels_own_frequency():
    u, v = _grid()
    rough = np.random.default_rng(4).normal(0, 3.0, u.shape)   # not a polynomial
    eddy = 0.6 + 0.3 * u
    w, truth = _water(rough, eddy, noise=0.02)
    full = ecc.spatiotemporal_phase(w, SW, order=2, smooth_frequency=True)
    eddy_only = ecc.spatiotemporal_phase(w, SW, order=2, smooth_frequency=False)
    err_full = np.sqrt(np.mean((_tv(full) - _tv(truth)) ** 2))
    err_eddy = np.sqrt(np.mean((_tv(eddy_only) - _tv(truth)) ** 2))
    assert err_eddy < 0.25 * err_full


def test_it_is_phase_only_and_keeps_every_voxels_zero_order_phase():
    u, v = _grid()
    phi0 = np.zeros(u.shape)
    phi0[5, 7] = np.pi                            # an inverted-water voxel
    w, _ = _water(1.0 * u, 0.5 + 0 * u, phi0=phi0)
    out = ecc.apply_ecc(w, SW, ecc.ECCSettings(reference="poly"))
    assert np.allclose(np.abs(out), np.abs(w))
    phase = ecc.spatiotemporal_phase(w, SW)
    own = ecc.ecc_phase(w, SW, reference="smooth")
    # phi(0) is each voxel's own: the inverted one stays pi away from its neighbour.
    assert abs(np.angle(np.exp(1j * (phase[5, 7, 0] - own[5, 7, 0])))) < 1e-9
    assert abs(np.angle(np.exp(1j * (phase[5, 7, 0] - phase[5, 8, 0] - np.pi)))) < 0.05


def test_voxels_far_from_any_water_keep_their_own_phase():
    u, v = _grid()
    amp = np.zeros(u.shape)
    amp[:8] = 1.0                                 # water only in the top half
    amp[15, 15] = 0.001                           # weak, far away: not in the pool
    w, _ = _water(2.0 * u, 0.5 + 0 * u, amp=amp)
    poly = ecc.spatiotemporal_phase(w, SW, order=2, max_distance=3)
    own = ecc.ecc_phase(w, SW, reference="smooth")
    assert np.allclose(poly[15, 15], own[15, 15])
    assert not np.allclose(poly[2, 2], own[2, 2])


def test_poly_refuses_hold_and_falls_back_without_space():
    w, _ = _water(np.zeros((4, 4)), np.full((4, 4), 0.5))
    with pytest.raises(ValueError, match="linear"):
        ecc.apply_ecc(w, SW, ecc.ECCSettings(reference="poly", extrapolation="hold"))
    single = ecc.apply_ecc(w[0, 0], SW, ecc.ECCSettings(reference="poly"))
    ref = ecc.apply_ecc(w[0, 0], SW, ecc.ECCSettings(reference="smooth"))
    assert np.allclose(single, ref)


def test_the_cli_and_titles_take_the_polynomial_references():
    from mrsi_pipeline.recon.cli import _ref_label, build_parser

    a = build_parser().parse_args(["--data-dir", "s", "--ecc-reference", "poly_eddy",
                                   "--ecc-poly-order", "6"])
    assert (a.ecc_reference, a.ecc_poly_order) == ("poly_eddy", 6)
    assert _ref_label("poly_eddy", a) == "poly6eddy" and _ref_label("smooth", a) == "smooth"
    b = build_parser().parse_args(["--data-dir", "s", "--spatial", "kirchner",
                                   "--b0-source", "ecc", "--od-ecc-reference", "poly"])
    assert b.od_ecc_reference == "poly" and b.ecc_poly_order == 4


def test_the_recon_tab_offers_the_polynomial_reference(qtbot):
    pytest.importorskip("pytestqt")
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    assert not tab.ecc_poly_order.isEnabled()              # smooth by default
    tab.apply_settings({"ecc_reference": "poly", "ecc_poly_order": 2,
                        "ecc_extrapolation": "hold"})
    argv = tab.build_argv()
    assert argv[argv.index("--ecc-reference") + 1] == "poly"
    assert argv[argv.index("--ecc-poly-order") + 1] == "2"
    assert argv[argv.index("--ecc-extrapolation") + 1] == "linear"   # forced
    assert tab.ecc_poly_order.isEnabled() and not tab.ecc_extrapolation.isEnabled()
    tab.apply_settings({"spatial": "kirchner", "b0_source": "ecc"})
    argv = tab.build_argv()
    assert argv[argv.index("--od-ecc-reference") + 1] == "poly"


def test_the_fine_grid_ecc_takes_the_polynomial_reference():
    from mrsi_pipeline.recon import overdiscrete as od

    rng = np.random.default_rng(1)
    t = np.arange(256) / SW
    combined = 0.01 * (rng.normal(size=(16, 16, 256)) + 1j * rng.normal(size=(16, 16, 256)))
    combined[5:11, 5:11] += 50.0 * np.exp(2j * np.pi * 6.0 * t) * np.exp(-t / 0.1)
    res = od.overdiscrete_volume(combined, SW, 32, fov_mm=160.0, settings=od.OverdiscreteSettings(
        b0_source="ecc", ecc_reference="poly", ecc_poly_order=2))
    assert np.isfinite(res.volume).all()


def test_the_per_coil_reference_is_auto_unless_chosen():
    from mrsi_pipeline.recon.cli import _per_coil_reference, build_parser

    parse = build_parser().parse_args
    assert _per_coil_reference(parse(["--data-dir", "s"])) == "taper"          # smooth -> taper
    assert _per_coil_reference(parse(["--data-dir", "s", "--ecc-reference", "brick"])) == "brick"
    assert _per_coil_reference(parse(["--data-dir", "s", "--ecc-reference", "poly"])) == "taper"
    a = parse(["--data-dir", "s", "--ecc-per-coil-reference", "poly_eddy"])
    assert _per_coil_reference(a) == "poly_eddy"


def test_the_recon_tab_passes_the_per_coil_reference(qtbot):
    pytest.importorskip("pytestqt")
    from mrsi_pipeline.ui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    argv = tab.build_argv()
    assert argv[argv.index("--ecc-per-coil-reference") + 1] == "auto"
    assert not tab.ecc_poly_order.isEnabled()
    # Per-coil ECC is off by default since 2026-10-18; its reference only
    # matters (and the order box only enables) with it on.
    tab.apply_settings({"ecc_per_coil": True, "ecc_per_coil_reference": "poly_eddy"})
    argv = tab.build_argv()
    assert argv[argv.index("--ecc-per-coil-reference") + 1] == "poly_eddy"
    assert tab.ecc_poly_order.isEnabled()
    tab.apply_settings({"ecc_per_coil": False})
    assert not tab.per_coil_reference.isEnabled()


def test_poly_eddy_does_not_break_the_frequency_eddy_compensation():
    # The 2026-10-11 bug: over a short reliable stretch the frequency and the
    # slow exponentials are nearly collinear, each voxel's frequency partly
    # compensating its own eddy terms. Keeping the frequency while smoothing the
    # eddy terms broke that, and every real session broadened 2-5x.
    u, v = _grid()
    rough = np.random.default_rng(2).normal(0, 3.0, u.shape)
    eddy = 0.6 + 0.2 * u
    t = T
    w = np.exp(1j * (2 * np.pi * rough[..., None] * t + eddy[..., None] * np.exp(-t / 0.03)))
    w = w * np.exp(-t / 0.015)                     # fast decay: a short reliable stretch
    rng = np.random.default_rng(3)
    w = w + 0.02 * (rng.normal(size=w.shape) + 1j * rng.normal(size=w.shape))
    truth = 2 * np.pi * rough[..., None] * t + eddy[..., None] * np.exp(-t / 0.03)

    def err(phase):
        d = (phase - phase[..., :1]) - (truth - truth[..., :1])
        return np.sqrt(np.mean(d[..., :150] ** 2))
    own = ecc.ecc_phase(w, SW, reference="smooth")
    eddy_only = ecc.spatiotemporal_phase(w, SW, order=4, smooth_frequency=False)
    assert err(eddy_only) < 1.1 * err(own)
