"""Multi-coil phantom (sim/multicoil.py) and the in-memory coil seam it uses."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mrsi_pipeline.sim import multicoil as mc

SW, HZPPM = 5000.0, 127.798625
TEMPLATE = Path("~/Desktop/mrsi_data/testcsi_test/32599_5_1_pfile.7/P88064.7").expanduser()


def _psi(n=4, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    psi = a @ a.conj().T + n * np.eye(n)
    return psi / np.real(np.trace(psi)) * n


def test_coloured_noise_has_the_target_covariance():
    psi = _psi()
    sigma = 0.7
    noise = mc.coil_noise((4, 4, 4, 2048), np.linalg.cholesky(psi), sigma, seed=3)
    flat = noise.reshape(4, -1)
    got = flat @ flat.conj().T / flat.shape[1]
    assert np.abs(got - 2 * sigma**2 * psi).max() < 0.05 * 2 * sigma**2


def test_noise_is_seeded_per_draw():
    chol = np.linalg.cholesky(_psi())
    a = mc.coil_noise((4, 2, 2, 64), chol, 1.0, seed=5)
    assert np.array_equal(a, mc.coil_noise((4, 2, 2, 64), chol, 1.0, seed=5))
    assert not np.allclose(a, mc.coil_noise((4, 2, 2, 64), chol, 1.0, seed=6))


def test_sensitivities_lose_the_object_and_fill_weak_voxels():
    rng = np.random.default_rng(1)
    coil = rng.normal(size=(3, 6, 6)) + 1j * rng.normal(size=(3, 6, 6))
    obj = np.zeros((6, 6))
    obj[1:5, 1:5] = np.linspace(1, 4, 16).reshape(4, 4)        # the template's NAA
    obj_phase = np.exp(1j * rng.uniform(-3, 3, (6, 6)))         # its B0 / phase
    s = mc.normalise_sensitivity(coil * obj * obj_phase, floor=0.01)
    rss = np.sqrt((np.abs(s) ** 2).sum(axis=0))
    assert np.allclose(rss, 1.0)
    # Inside: the coil's own relative values; the object's amplitude and phase gone.
    ref = coil / np.sqrt((np.abs(coil) ** 2).sum(axis=0))
    ref = ref * np.exp(-1j * np.angle(coil.sum(axis=0)))
    assert np.allclose(s[:, 1:5, 1:5], ref[:, 1:5, 1:5])
    assert np.allclose(s[:, 0, 0], s[:, 1, 1])                  # nearest fill


def test_coil_sensitivity_is_applied_on_the_fine_grid():
    from mrsi_pipeline.sim.phantom import object_to_kspace

    rng = np.random.default_rng(2)
    image = rng.normal(size=(16, 16, 32)) + 0j
    sens = np.stack([np.full((16, 16), 0.5 + 0.5j), np.full((16, 16), 2.0)])
    single = object_to_kspace(image, matrix=(8, 8), factor=2, points=32, dwell=1 / SW)
    multi = object_to_kspace(image, matrix=(8, 8), factor=2, points=32, dwell=1 / SW,
                             coil_sensitivity=sens)
    assert multi.shape == (2, 8, 8, 32)
    assert np.allclose(multi[0], (0.5 + 0.5j) * single)
    assert np.allclose(multi[1], 2.0 * single)
    with pytest.raises(ValueError, match="coil_sensitivity"):
        object_to_kspace(image, matrix=(8, 8), factor=2, points=32, dwell=1 / SW,
                         coil_sensitivity=sens[:, :8])


def test_the_pool_is_rotated_per_encode_and_noise_added_last():
    k = np.ones((2, 3, 3, 4), complex)
    pool = np.full((2, 3, 3, 4), 2.0 + 0j)
    noise = np.full((2, 3, 3, 4), 0.1 + 0j)
    phase = mc.encode_jitter((3, 3), 0.5, seed=1)
    assert not np.allclose(phase, 0)
    assert np.array_equal(mc.encode_jitter((3, 3), 0.0, seed=1), np.zeros((3, 3)))
    src = mc.coil_source(k, noise=noise, pool=pool, pool_phase=phase)
    got = dict(src())
    assert np.allclose(got[1], 1.0 + 2.0 * np.exp(1j * phase)[:, :, None] + 0.1)
    assert len(dict(src())) == 2                                  # re-iterable


def _naa_images(amplitude, sens, rng, sigma=0.01, nt=1024):
    t = np.arange(nt) / SW
    naa = np.exp(2j * np.pi * (4.7 - 2.01) * HZPPM * t) * np.exp(-t / 0.08)   # ppm_axis
    obj = amplitude[:, :, None] * naa
    return [obj * s[:, :, None] + sigma * (rng.normal(size=obj.shape)
                                           + 1j * rng.normal(size=obj.shape))
            for s in sens]


def test_prewhitened_combination_keeps_the_object_scale():
    # The 2026-10-09 bug: the NAA-peak sensitivity carries the object, and the
    # unit-gain Roemer form divided it out, so every voxel's NAA came out at 1.
    from mrsi_pipeline.recon.recon import _combine_prewhitened

    rng = np.random.default_rng(4)
    amplitude = np.array([[1.0, 3.0], [2.0, 0.5]])
    sens = rng.normal(size=(4, 2, 2)) + 1j * rng.normal(size=(4, 2, 2))
    images = _naa_images(amplitude, sens, rng)
    layout = SimpleNamespace(spectral_width=SW)
    combined, _ = _combine_prewhitened(lambda record_water=False: iter(images), layout, HZPPM)
    peak = np.abs(np.fft.fft(combined, axis=-1)).max(axis=-1)
    rss = np.sqrt((np.abs(sens) ** 2).sum(axis=0))
    ratio = peak / (amplitude * rss)
    assert np.allclose(ratio, ratio.mean(), rtol=0.02)


def test_a_known_covariance_replaces_the_estimate():
    from mrsi_pipeline.recon.prewhiten import NoiseStats
    from mrsi_pipeline.recon.recon import _combine_prewhitened

    rng = np.random.default_rng(5)
    sens = rng.normal(size=(4, 2, 2)) + 1j * rng.normal(size=(4, 2, 2))
    images = _naa_images(np.ones((2, 2)), sens, rng, sigma=0.0)
    layout = SimpleNamespace(spectral_width=SW)
    known = NoiseStats(np.eye(4) + 0j, 0)
    combined, stats = _combine_prewhitened(lambda record_water=False: iter(images), layout,
                                           HZPPM, known=known)
    assert stats is known and np.isfinite(combined).all() and np.abs(combined).max() > 0


def test_sim_pfile_centre_spectrum_is_low_pass():
    # The fftshift/ifftshift left over from 2026-08-09 made it a HIGH-PASS.
    from mrsi_pipeline.recon.spatial import image_to_acquired_kspace
    from mrsi_pipeline.sim.sim_pfile import _centre_spectrum

    nt = 512
    t = np.arange(nt) / SW
    water = np.exp(-t / 0.05)
    image = np.zeros((16, 16, nt), complex)
    image[5:11, 5:11] = water

    def coil_kspace(c, sigma, rng):
        return image_to_acquired_kspace(image)

    layout = SimpleNamespace(n_coils=1, matrix=(16, 16))
    got = _centre_spectrum(coil_kspace, layout, SW, 0.0, 0)
    # Unfiltered, this recon gives 0.25 at the centre; Fermi 0.18; the high-pass
    # gave 0.005.
    assert np.abs(got[0]) == pytest.approx(0.183, abs=0.01)


def test_the_cli_takes_multicoil():
    from mrsi_pipeline.sim.cli import build_parser

    a = build_parser().parse_args(["calibration", "--truth", "t.COORD", "--out-dir", "o",
                                   "--multicoil", "tmpl"])
    assert a.multicoil == Path("tmpl")


@pytest.mark.skipif(not TEMPLATE.exists(), reason="template P-file not on this machine")
def test_reconstruct_coils_is_reconstruct_with_the_file_streamed():
    from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
    from mrsi_pipeline.recon.pfile_data import iter_coil_kspace, read_layout
    from mrsi_pipeline.recon.recon import reconstruct, reconstruct_coils

    layout = read_layout(TEMPLATE)
    kspace = [k for _, k in iter_coil_kspace(TEMPLATE, layout)]
    a = reconstruct(TEMPLATE, prewhiten=True)
    b = reconstruct_coils(lambda: enumerate(kspace), layout, read_mrsi_geometry(TEMPLATE),
                          prewhiten=True)
    assert np.array_equal(a.volume, b.volume)


def test_csf_map_puts_each_analysed_cell_on_its_fine_voxels(tmp_path):
    lines = ["mask_value tissue%"] + [f"{mv} {1.0 if mv == 41 else 0.0}" for mv in range(1, 82)]
    path = tmp_path / "x_percentages_csf.txt"
    path.write_text("\n".join(lines) + "\n")
    fine = mc.csf_map(path, smooth=0)
    assert fine.shape == (64, 64)
    # mask_value 41 = row 4, col 4 of the 9x9 = zero-filled cell 16 (isocentre),
    # whose centre is fine 2*16 + 1.5: fine 33..34.
    rows, cols = np.nonzero(fine)
    assert set(rows) == {33, 34} and set(cols) == {33, 34}
    assert fine.sum() == 4


def test_the_csf_null_dose_reproduces_the_measured_share():
    assert mc.SUPPRESSION["default"]["csf_share"] == pytest.approx(0.34)
    assert mc.SUPPRESSION["csf_null"]["csf_share"] == pytest.approx(0.15, abs=0.005)
    # CSF residual per unit CSF, null over default: x0.53 as measured.
    null, default = mc.SUPPRESSION["csf_null"], mc.SUPPRESSION["default"]
    assert (null["tissue"] * null["csf_share"]
            / (default["tissue"] * default["csf_share"])) == pytest.approx(0.53)


def test_tissue_fraction_scales_the_whole_tissue_object():
    from mrsi_pipeline.sim.phantom import build_phantom
    from mrsi_pipeline.sim.truth import GroundTruth

    ppm = np.linspace(0.2, 4.2, 400)
    unit = np.exp(-((ppm - 2.01) / 0.02) ** 2)
    truth = GroundTruth(ppm=ppm, amplitudes={"NAA": 1.0}, composite=0.1 * unit,
                        unit_curves={"NAA": unit})
    common = dict(matrix=(8, 8), fov_mm=(80.0, 80.0), box_mm=(40.0, 40.0), points=256,
                  dwell=1 / SW, hzppm=HZPPM, metabolite_ppm={}, water_amplitude=5.0,
                  oversample=2)
    full = build_phantom(truth, **common).kspace
    half = build_phantom(truth, tissue_fraction=np.full((16, 16), 0.5), **common).kspace
    assert np.allclose(half, 0.5 * full)


def test_coil_offsets_have_the_requested_spread_and_shift_each_coil():
    from mrsi_pipeline.sim.phantom import object_to_kspace

    off = mc.coil_offsets(8, (64, 64), (160.0, 160.0), (16, 16), sd_hz=0.25, seed=1)
    assert off.shape == (8, 64, 64)
    means = off.reshape(8, 16, 4, 16, 4).mean(axis=(2, 4))
    assert 0.1 < means.std() < 0.5
    rng = np.random.default_rng(0)
    image = rng.normal(size=(16, 16, 32)) + 0j
    sens = np.ones((2, 16, 16), complex)
    flat = np.zeros((2, 16, 16))
    a = object_to_kspace(image, matrix=(8, 8), factor=2, points=32, dwell=1 / SW,
                         coil_sensitivity=sens)
    b = object_to_kspace(image, matrix=(8, 8), factor=2, points=32, dwell=1 / SW,
                         coil_sensitivity=sens, coil_offsets_hz=flat)
    assert np.allclose(a, b)
    c = object_to_kspace(image, matrix=(8, 8), factor=2, points=32, dwell=1 / SW,
                         coil_sensitivity=sens, coil_offsets_hz=flat + 10.0)
    t = np.arange(32) / SW
    assert np.allclose(c[1], a[1] * np.exp(2j * np.pi * 10.0 * t))


def test_the_overdiscrete_path_runs_without_brick():
    from mrsi_pipeline.recon import overdiscrete as od
    from mrsi_pipeline.recon.cli import build_parser

    rng = np.random.default_rng(1)
    t = np.arange(256) / SW
    combined = 0.01 * (rng.normal(size=(16, 16, 256)) + 1j * rng.normal(size=(16, 16, 256)))
    combined[6:10, 6:10] += 50.0 * np.exp(2j * np.pi * 6.0 * t) * np.exp(-t / 0.1)
    res = od.overdiscrete_volume(combined, SW, 32, fov_mm=160.0, settings=od.OverdiscreteSettings(
        b0_source="ecc", ecc_reference="smooth"))
    assert np.isfinite(res.volume).all()
    a = build_parser().parse_args(["--data-dir", "s", "--spatial", "kirchner",
                                   "--od-ecc-reference", "smooth"])
    assert a.od_ecc_reference == "smooth"
    assert build_parser().parse_args(["--data-dir", "s"]).od_ecc_reference == "brick"


def test_moving_and_global_jitters_rotate_their_compartments():
    k = np.ones((2, 3, 3, 4), complex)
    moving = np.full((2, 3, 3, 4), 3.0 + 0j)
    mp = mc.encode_jitter((3, 3), 0.2, seed=1, tag="deep")
    gp = mc.encode_jitter((3, 3), 0.1, seed=1, tag="global")
    assert not np.allclose(mp, mc.encode_jitter((3, 3), 0.2, seed=1, tag="csf"))  # independent
    got = dict(mc.coil_source(k, moving=moving, moving_phase=mp, global_phase=gp)())
    want = (1.0 + 3.0 * np.exp(1j * mp)[:, :, None]) * np.exp(1j * gp)[:, :, None]
    assert np.allclose(got[0], want)


def test_static_plus_moving_compartments_are_the_whole_object():
    from mrsi_pipeline.sim.phantom import build_phantom
    from mrsi_pipeline.sim.truth import GroundTruth

    ppm = np.linspace(0.2, 4.2, 400)
    unit = np.exp(-((ppm - 2.01) / 0.02) ** 2)
    truth = GroundTruth(ppm=ppm, amplitudes={"NAA": 1.0}, composite=0.1 * unit,
                        unit_curves={"NAA": unit})
    common = dict(matrix=(8, 8), fov_mm=(80.0, 80.0), box_mm=(40.0, 40.0), points=256,
                  dwell=1 / SW, hzppm=HZPPM, metabolite_ppm={}, water_amplitude=5.0,
                  oversample=2)
    m = np.random.default_rng(0).uniform(size=(16, 16))
    whole = build_phantom(truth, **common).kspace
    parts = (build_phantom(truth, tissue_fraction=m, **common).kspace
             + build_phantom(truth, tissue_fraction=1 - m, **common).kspace)
    assert np.allclose(parts, whole)
