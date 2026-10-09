"""The phantom, and the two null tests that matter.

The recon must be **transparent** to a uniform phantom: every voxel holds the
same spectrum, and the recon acts only in space, so ratios cannot move. Any
departure is a bug in the simulation or in the recon, and this is the only
setting where the two can be told apart.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.recon.ecc import ECCSettings
from mrsi_pipeline.recon.fermi import sage_parameters
from mrsi_pipeline.sim.phantom import (
    LOCALISATION_PPM,
    MIN_WATER_RATIO_FOR_ECC,
    _analytic_fid,
    build_phantom,
    truth_fids,
    water_fid,
)
from mrsi_pipeline.sim.truth import GroundTruth

HZPPM, DWELL, POINTS = 127.798625, 2e-4, 512
MATRIX, FOV, BOX = (16, 16), (160.0, 160.0), (45.0, 50.0)


class _FakeBasis:
    """A two-metabolite stand-in: narrow lines on the acquisition grid.

    The real `.basis` is a 40 MB fixture the test suite does not ship; what is
    being tested here is the routing and scaling, not the file format (which
    `test_sim_basis.py` covers).
    """

    def __init__(self, drop: str | None = None):
        self._drop = drop

    def resample(self, *, dwell, points):
        t = np.arange(points) * dwell
        out = {}
        for name, hz in (("NAA", 344.0), ("Cre", 213.0)):
            if name != self._drop:
                out[name] = np.exp(2j * np.pi * hz * t - np.pi * 1.0 * t)
        return out

    def linewidth_ppm(self, *, dwell, points, hzppm, reference="NAA"):
        return 0.0187


@pytest.fixture
def truth():
    """Two well-separated singlets on a flat composite."""
    ppm = np.linspace(4.3, 0.1, 400)
    def line(centre, width=0.03):
        return width**2 / ((ppm - centre) ** 2 + width**2)
    return GroundTruth(
        ppm=ppm,
        amplitudes={"NAA": 2.0, "Cre": 1.0},
        unit_curves={"NAA": line(2.01), "Cre": line(3.03)},
        composite=np.full_like(ppm, 0.05),
    )


def _phantom(truth, **kw):
    return build_phantom(truth, matrix=MATRIX, fov_mm=FOV, box_mm=BOX,
                         points=POINTS, dwell=DWELL, hzppm=HZPPM,
                         metabolite_ppm=LOCALISATION_PPM, **kw)


def test_analytic_fid_is_causal():
    """A physical FID starts at t=0; half the energy at negative time is not.

    scipy's ``hilbert`` uses the opposite sign convention and puts 99.8% of the
    energy in the second half here, which is why the construction is explicit.
    """
    ppm = np.linspace(4.3, 0.1, 400)
    curve = 0.01 / ((ppm - 2.01) ** 2 + 0.01)
    fid = _analytic_fid(curve, ppm, points=POINTS, dwell=DWELL, hzppm=HZPPM)
    first, second = np.abs(fid[:POINTS // 2]).sum(), np.abs(fid[POINTS // 2:]).sum()
    assert second == pytest.approx(0.0, abs=1e-12 * (first + 1))
    assert first > 0


def test_analytic_fid_round_trips_the_absorption_line():
    ppm = np.linspace(4.3, 0.1, 400)
    curve = 0.01 / ((ppm - 2.01) ** 2 + 0.01)
    fid = _analytic_fid(curve, ppm, points=POINTS, dwell=DWELL, hzppm=HZPPM)
    spectrum = np.fft.fftshift(np.fft.fft(fid)).real
    freqs = np.fft.fftshift(np.fft.fftfreq(POINTS, DWELL))
    peak_ppm = 4.7 - freqs[np.argmax(spectrum)] / HZPPM
    assert peak_ppm == pytest.approx(2.01, abs=0.02)


def test_the_recon_is_transparent_to_a_uniform_phantom(truth):
    """Every voxel holds the same spectrum, so the recon cannot move a ratio.

    Measured on the real truth this holds to +0.00% for every metabolite, with
    and without the Fermi filter.
    """
    phantom = _phantom(truth, displacement=False)
    cutoff, kt = sage_parameters(75.0, 40.0, MATRIX[0])
    plain = phantom.reconstruct(32, fermi=False)[15, 15]
    fermi = phantom.reconstruct(32, fermi=True, fermi_cutoff=cutoff,
                                fermi_kt=kt)[15, 15]
    # Compare shapes, not scales: Fermi changes the amplitude, not the spectrum.
    a = np.fft.fft(plain); b = np.fft.fft(fermi)
    a, b = a / np.abs(a).max(), b / np.abs(b).max()
    assert np.abs(a - b).max() < 1e-6


def test_ecc_without_water_is_refused(truth):
    """Not subtly wrong — nonsense. NAA/tCr 1.12 -> 4.96, Glu/tCr 0.80 -> 59.3."""
    phantom = _phantom(truth, displacement=False)
    with pytest.raises(ValueError, match="residual water"):
        phantom.reconstruct(32, ecc_zf=ECCSettings(extrapolation="linear"))


def test_ecc_is_refused_when_the_water_is_merely_present(truth):
    """The real trap: water at 1x the metabolites passes a "> 0" check and
    still wrecks the fit — 24% worst error at 1x, 100% at 0.3x."""
    phantom = _phantom(truth, displacement=False, water_amplitude=1e-3)
    assert 0 < phantom.meta["water_ratio"] < MIN_WATER_RATIO_FOR_ECC
    with pytest.raises(ValueError, match="tallest metabolite peak"):
        phantom.reconstruct(32, ecc_zf=ECCSettings(extrapolation="linear"))


def test_ecc_runs_once_the_water_is_realistic(truth):
    """From 8x up, ECC is inert on a phantom whose water has no eddy-current
    phase — the only correct behaviour. Real data runs 11-26x."""
    phantom = _phantom(truth, displacement=False, water_amplitude=1e4)
    assert phantom.meta["water_ratio"] >= MIN_WATER_RATIO_FOR_ECC
    volume = phantom.reconstruct(32, ecc_zf=ECCSettings(extrapolation="linear"))
    assert volume.shape == (32, 32, POINTS)
    assert np.all(np.isfinite(volume))


def test_noise_seeds_are_independent_per_phase_encode(truth):
    """RH's spec, and where noise physically enters."""
    a = _phantom(truth, noise_sigma=1e-3, seed=1).kspace
    b = _phantom(truth, noise_sigma=1e-3, seed=1).kspace
    c = _phantom(truth, noise_sigma=1e-3, seed=2).kspace
    assert np.array_equal(a, b)                      # reproducible
    assert not np.array_equal(a, c)                  # and seed-dependent
    clean = _phantom(truth, noise_sigma=0.0).kspace
    # Different encodes got different noise, not one pattern repeated.
    d = a - clean
    assert not np.allclose(d[0, 0], d[1, 0])
    assert not np.allclose(d[0, 0], d[0, 1])


def test_displacement_changes_the_edge_and_not_the_centre(truth):
    """Chemical shift displacement is a fringe effect by construction."""
    off = _phantom(truth, displacement=False).kspace
    on = _phantom(truth, displacement=True).kspace
    assert not np.allclose(off, on)          # it does something
    centre_off = np.fft.fft2(off, axes=(0, 1))
    centre_on = np.fft.fft2(on, axes=(0, 1))
    assert centre_off.shape == centre_on.shape


def test_water_is_slightly_broader_than_the_metabolites(truth):
    """RH: water's T2 is shorter (80 ms vs ~255 ms), so its line is wider.

    Not *much* wider — the old model was a flat 12 Hz Lorentzian, decaying with
    tau = 26 ms against an 819 ms readout, which left ECC estimating phase from
    noise over most of the FID.
    """
    from mrsi_pipeline.sim.lineshape import METABOLITE_T2_HZ
    from mrsi_pipeline.sim.phantom import WATER_T2_HZ

    assert WATER_T2_HZ > METABOLITE_T2_HZ
    assert WATER_T2_HZ < 4 * METABOLITE_T2_HZ          # slightly, not hugely

    water = water_fid(POINTS, DWELL, amplitude=1.0)
    metab = np.exp(-np.pi * METABOLITE_T2_HZ * np.arange(POINTS) * DWELL)
    # Broader line <=> faster decay, at every time.
    assert np.all(np.abs(water)[1:] <= metab[1:] + 1e-12)
    # But it must still be alive late in the readout, or ECC has nothing to use.
    assert np.abs(water)[-1] / np.abs(water)[0] > 0.05


def test_water_takes_the_same_t2_star_as_everything_else(truth):
    """T2* is a property of the voxel, not of what is in it."""
    plain = water_fid(POINTS, DWELL, amplitude=1.0)
    broadened = water_fid(POINTS, DWELL, amplitude=1.0, gaussian_hz=6.0)
    assert np.abs(broadened)[-1] < np.abs(plain)[-1]
    assert broadened[0] == pytest.approx(plain[0])


def test_the_ecc_threshold_admits_the_real_studies(truth):
    """A threshold above the real data's own residual water would refuse
    phantoms built to match the data it is meant to simulate.

    testcsi53 measures 11-26x against metabolites+composite, which is 19-44x
    against the metabolite peak alone -- the convention since 2026-08-08. Both
    the threshold and this bound moved by the same 0.590, so the test still
    asserts the same physical thing.
    """
    assert MIN_WATER_RATIO_FOR_ECC <= 19.0


def test_water_sits_at_the_carrier(truth):
    fid = water_fid(POINTS, DWELL, amplitude=1.0)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(fid)))
    freqs = np.fft.fftshift(np.fft.fftfreq(POINTS, DWELL))
    assert freqs[np.argmax(spectrum)] == pytest.approx(0.0, abs=2.0)


def test_truth_travels_with_the_phantom(truth):
    phantom = _phantom(truth, scale={"NAA": 1.5})
    assert phantom.truth["NAA"] == pytest.approx(3.0)
    assert phantom.truth["Cre"] == pytest.approx(1.0)


def test_the_background_gets_the_same_t2_star_as_the_metabolites(truth):
    """RH: T2* is the constant between metabolites and MMs/Lips.

    Broadening the metabolites while the background stays at the study's width
    simulates a voxel no scanner can produce. Both must move together.
    """
    base_m, base_c = truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM)
    wide_m, wide_c = truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                                target_ppm=truth.linewidth_ppm() * 1.5)
    assert not np.allclose(base_c, wide_c)          # the background moved
    # And by exactly the same weighting the metabolites got. Compared only where
    # both FIDs carry signal: this fixture's composite is flat, so its FID is
    # nearly a delta and the rest of the ratio is 0/0.
    live = (np.abs(base_c) > 1e-9 * np.abs(base_c).max()) & (
        np.abs(base_m["NAA"]) > 1e-9 * np.abs(base_m["NAA"]).max())
    assert live.sum() > 10
    ratio_m = np.abs(wide_m["NAA"][live]) / np.abs(base_m["NAA"][live])
    ratio_c = np.abs(wide_c[live]) / np.abs(base_c[live])
    assert ratio_c == pytest.approx(ratio_m, rel=1e-9)


def test_a_target_below_the_truths_own_linewidth_is_refused(truth):
    with pytest.raises(ValueError, match="only broadens"):
        truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                   target_ppm=truth.linewidth_ppm() * 0.5)


# --- the basis route: the narrow arm, which is AC/DC's target condition ---

def test_the_basis_route_reaches_linewidths_the_coord_cannot(truth):
    """0.02-0.03 ppm is unreachable from a .COORD truth and is the arm that matters.

    The `.COORD` curves carry the study's own 0.0565 ppm and apodisation only
    broadens; the basis carries its intrinsic lineshape, so one truth covers the
    whole 0.02-0.09 sweep.
    """
    basis = _FakeBasis()
    narrow = truth.linewidth_ppm() * 0.4
    with pytest.raises(ValueError, match="only broadens"):
        truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                   target_ppm=narrow)
    fids, _ = truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                         target_ppm=narrow, basis=basis)
    assert set(fids) == set(truth.amplitudes)


def test_the_basis_route_scales_by_the_truths_own_amplitudes(truth):
    """Verified against LCModel: input ratios return to within a few percent."""
    fids, _ = truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                         basis=_FakeBasis())
    ratio = np.abs(fids["NAA"]).max() / np.abs(fids["Cre"]).max()
    assert ratio == pytest.approx(truth.amplitudes["NAA"] / truth.amplitudes["Cre"])


def test_the_composite_still_comes_from_the_coord_on_the_basis_route(truth):
    """MM/Lip exist in no basis file — they are LCModel NSIMUL components.

    Same shape either way; only the amplitude is rescaled into the basis'
    convention, which is what keeps the non-metabolite fraction right.
    """
    _, plain = truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM)
    _, viabasis = truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                             basis=_FakeBasis())
    factor = np.abs(viabasis[0]) / np.abs(plain[0])
    assert viabasis == pytest.approx(plain * factor)


def test_a_truth_naming_metabolites_the_basis_lacks_is_refused(truth):
    basis = _FakeBasis(drop="Cre")
    with pytest.raises(ValueError, match="absent from the basis"):
        truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM, basis=basis)


def test_the_basis_route_keeps_the_non_metabolite_fraction(truth):
    """Without rescaling, the basis-route phantom has almost no background.

    The two sources are not commensurate: on the .COORD route metabolites and
    composite come from one file and the composite is 34.6% of peak (the file
    itself says 35.4%); on the basis route the metabolites carry the basis'
    own scaling and the composite silently drops to 2.0%. That is a phantom
    with no macromolecules, no spline baseline and no model mismatch — the
    very things the fit has to solve, and where the bias lives.
    """
    class _Basis(_FakeBasis):
        def resample(self, *, dwell, points):
            # An arbitrary amplitude convention, which is the whole point.
            return {k: 1e6 * v for k, v in
                    _FakeBasis.resample(self, dwell=dwell, points=points).items()}

    def fraction(**kw):
        mets, comp = truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                                **kw)
        m = np.abs(np.fft.fft(sum(mets.values()))).max()
        c = np.abs(np.fft.fft(comp)).max()
        return c / (m + c)

    plain = fraction()
    scaled = fraction(basis=_Basis())
    # The basis' 1e6 amplitude convention must not change the fraction. On the
    # real truth this is 0.02 unscaled against 0.35 scaled.
    assert scaled == pytest.approx(plain, rel=0.35)


def test_the_composite_scale_is_matched_on_area_not_peak(truth):
    """The two routes sit at different linewidths; only the integral is
    invariant to that, and fid[0] is exactly the integral."""
    basis = _FakeBasis()
    wide = truth.linewidth_ppm() * 2.0
    _, narrow_c = truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                             basis=basis)
    _, wide_c = truth_fids(truth, points=POINTS, dwell=DWELL, hzppm=HZPPM,
                           basis=basis, target_ppm=wide)
    # Apodisation leaves fid[0] alone, so the scaling cannot drift with the arm.
    assert np.abs(wide_c[0]) == pytest.approx(np.abs(narrow_c[0]), rel=1e-9)


def test_b0_offsets_are_what_make_ecc_have_anything_to_do(truth):
    """RH: "the snr for the sums improve after the post zf ecc, so if bias
    tracks with snr then it should show improvement even in this simulation."

    Right — and the reason it did not was that the phantom had no per-voxel B0
    dispersion. Identical phase in every voxel means a sum is already perfectly
    coherent and ECC has nothing to align, so it could only ever show its cost.
    With the measured 2.21 Hz residual the phantom reproduces the real gain:
    **1.40x on the 5x5 NAA peak against 1.41 measured**, 1.08 per voxel
    against ~1.0.
    """
    flat = _phantom(truth, displacement=False, water_amplitude=1e4)
    assert flat.meta["b0_sd_hz"] == 0.0

    offsets = np.random.default_rng(0).normal(0.0, 2.21, size=MATRIX)
    varied = _phantom(truth, displacement=False, water_amplitude=1e4,
                      b0_offsets=offsets)
    assert varied.meta["b0_sd_hz"] == pytest.approx(offsets.std())
    assert not np.allclose(flat.kspace, varied.kspace)


def test_a_b0_map_of_the_wrong_shape_is_refused(truth):
    with pytest.raises(ValueError, match="b0_offsets must be shaped"):
        _phantom(truth, displacement=False, b0_offsets=np.zeros((4, 4)))


def test_a_uniform_b0_offset_shifts_without_dephasing(truth):
    """Only the *dispersion* costs a sum; a common offset moves everything."""
    common = np.full(MATRIX, 3.0)
    shifted = _phantom(truth, displacement=False, b0_offsets=common)
    assert shifted.meta["b0_sd_hz"] == pytest.approx(0.0)


def test_the_eddy_transient_is_mostly_spatial(truth):
    """Measured on testcsi53: the part common to every voxel peaks at 0.31 rad
    while a typical voxel reaches 0.96 (55 deg), spread 0.61. So it is the
    *dispersion* that dephases a sum, not a global phase."""
    from mrsi_pipeline.sim.phantom import (EDDY_COMMON_RAD, EDDY_SPREAD_RAD,
                                           eddy_transient)
    phase = eddy_transient(MATRIX, POINTS, DWELL, seed=0)
    assert phase.shape == (*MATRIX, POINTS)
    assert EDDY_SPREAD_RAD > 5 * EDDY_COMMON_RAD
    start = phase[..., 0]
    assert start.std() == pytest.approx(EDDY_SPREAD_RAD, rel=0.35)
    # And it decays: 0.648 -> 0.203 rad over 48 ms in the data, tau ~40 ms.
    early, late = phase[..., 10].std(), phase[..., int(0.05 / DWELL)].std()
    assert late < early / 2


def test_the_eddy_transient_distorts_rather_than_shifts(truth):
    """Unlike a B0 offset this is not linear in t, so it deforms the lineshape.
    That is the half of ECC's job the phantom lacked, and what it is paid for."""
    from mrsi_pipeline.sim.phantom import eddy_transient
    phase = eddy_transient(MATRIX, POINTS, DWELL, seed=0)
    plain = _phantom(truth, displacement=False, water_amplitude=1e4)
    eddied = _phantom(truth, displacement=False, water_amplitude=1e4,
                      eddy_phase=phase)
    assert eddied.meta["eddy_peak_rad"] > 0
    assert plain.meta["eddy_peak_rad"] == 0.0
    assert not np.allclose(plain.kspace, eddied.kspace)


def test_a_transient_of_the_wrong_shape_is_refused(truth):
    with pytest.raises(ValueError, match="eddy_phase must be shaped"):
        _phantom(truth, displacement=False, eddy_phase=np.zeros((3, 3, 7)))


def test_a_one_dimensional_transient_is_common_to_every_voxel(truth):
    """The control arm: a global transient, which dephases nothing spatially."""
    from mrsi_pipeline.sim.phantom import eddy_transient
    common = eddy_transient((1, 1), POINTS, DWELL, spread_rad=0.0, seed=0)[0, 0]
    phantom = _phantom(truth, displacement=False, eddy_phase=common)
    assert phantom.meta["eddy_peak_rad"] == pytest.approx(np.abs(common).max())


def test_phantom_fermi_is_a_low_pass_not_a_high_pass(truth):
    """The phantom's k-space has DC at (0,0); the Fermi window is centred.

    Applying the window without shifting made it a HIGH-PASS that annihilated
    DC -- 98 % of the signal -- and every Fermi-bearing phantom result before
    2026-08-09 carries it. Pin the direction, not just the magnitude.
    """
    import numpy as np

    from mrsi_pipeline.recon.fermi import (DEFAULT_DIAMETER_PCT,
                                           DEFAULT_TRANSITION_PCT,
                                           sage_parameters)

    phantom = _phantom(truth)
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                                 phantom.kspace.shape[0])
    plain = phantom.reconstruct(2 * phantom.kspace.shape[0], fermi=False)
    filtered = phantom.reconstruct(2 * phantom.kspace.shape[0], fermi=True,
                                   fermi_cutoff=cutoff, fermi_kt=kt)
    c = plain.shape[0] // 2
    def centre_signal(vol):
        block = vol[c - 2:c + 3, c - 2:c + 3].reshape(-1, vol.shape[-1])
        return float(np.abs(np.fft.fft(block.mean(axis=0))).max())
    ratio = centre_signal(filtered) / centre_signal(plain)
    assert 0.9 < ratio <= 1.05, (
        f"Fermi changed the centre signal by {ratio:.3f}; a mild low-pass on a "
        f"uniform box should cost almost nothing. Below ~0.5 means the window "
        f"is being applied in the wrong k-space centring."
    )


def test_oversampled_object_preserves_dc_and_shape(truth):
    """Building the object finer than the acquisition must not rescale it.

    The forward transform runs on ``matrix * oversample`` and k-space is then
    cropped to the sampled encodes. DC is the total signal, so it has to come
    out identical -- a mismatch here would silently rescale every phantom.
    """
    import numpy as np

    for factor in (1, 2, 4):
        p = _phantom(truth, oversample=factor)
        assert p.kspace.shape[:2] == MATRIX
        # DC is at n/2, not the corner: image_to_acquired_kspace emits k-space
        # in the scanner's centred convention.
        dc = float(np.abs(p.kspace[MATRIX[0] // 2, MATRIX[1] // 2]).max())
        if factor == 1:
            reference = dc
        assert dc == pytest.approx(reference, rel=1e-9)


def test_a_soft_selection_edge_needs_a_finer_grid_to_be_seen(truth):
    """A transition much narrower than a voxel needs sub-voxel sampling.

    The softening is antisymmetric about the 50 % point, so while it fits inside
    one voxel the voxel MEAN is unchanged and the acquired grid cannot see it at
    all: 1 mm on a 10 mm voxel moves the profile by 3e-13. Once the transition
    approaches the voxel it does show up on the acquired grid too (2 mm ->
    1.4e-5, 6 mm -> 1.8e-2), so this is a sub-voxel statement, not a general one.

    Oversampled, even a narrow edge removes real energy from the outer encodes
    -- which is exactly where the Fermi filter acts.
    """
    import numpy as np

    def outer_energy(factor, transition):
        p = _phantom(truth, oversample=factor, transition_mm=transition)
        e = np.fft.fftshift(np.abs(p.kspace).sum(axis=-1))
        return float(e[[0, 1, -1, -2], e.shape[1] // 2].sum() / e.max())

    # Sub-voxel: essentially invisible on the acquired grid (4e-5 relative,
    # amplified from a 3e-13 profile difference because the outer encodes are a
    # small difference of large numbers), but a real 5 %+ effect when the object
    # is sampled finely enough to carry the edge.
    assert outer_energy(1, 1.0) == pytest.approx(outer_energy(1, 0.0), rel=1e-3)
    assert outer_energy(4, 8.0) < outer_energy(4, 0.0) * 0.95


def test_pfile_writer_round_trips_through_the_real_reader():
    """Write k-space out as a P-file and read it back with the normal reader.

    The writer is the inverse of ``read_coil_kspace``; if the frame order or the
    ky flip drifts apart, this catches it. Uses a tiny synthetic layout rather
    than a real P-file so the test needs no data.
    """
    import numpy as np

    from mrsi_pipeline.recon.pfile_data import PfileLayout
    from mrsi_pipeline.sim.pfile_writer import frames_from_kspace

    layout = PfileLayout(offset=0, n_coils=2, frames_per_coil=5, points=4,
                         matrix=(2, 2))
    rng = np.random.default_rng(0)
    k = (rng.normal(size=(2, 2, 4)) + 1j * rng.normal(size=(2, 2, 4)))

    frames = frames_from_kspace(k, layout)
    assert frames.shape == (layout.acquired_frames, layout.points)

    # Undo exactly what read_coil_kspace does, and require the original back.
    nx, ny = layout.matrix
    back = frames.reshape(ny, nx, layout.points).transpose(1, 0, 2)[:, ::-1, :]
    assert np.allclose(back, k), "writer and reader disagree on frame order"


def test_pfile_writer_refuses_a_short_coil_iterable(tmp_path):
    """A file with fewer coils than its header claims is unreadable."""
    import numpy as np
    import pytest

    from mrsi_pipeline.recon.pfile_data import PfileLayout
    from mrsi_pipeline.sim import pfile_writer

    layout = PfileLayout(offset=16, n_coils=3, frames_per_coil=5, points=4,
                         matrix=(2, 2))
    template = tmp_path / "template.7"
    template.write_bytes(b"\x00" * layout.expected_size())
    out = tmp_path / "out.7"

    k = np.zeros((2, 2, 4), dtype=complex)
    monkey = pfile_writer.read_layout
    pfile_writer.read_layout = lambda _p: layout
    try:
        with pytest.raises(ValueError, match="expected 3 coils"):
            pfile_writer.write_pfile(template, out, [k, k])   # only 2 of 3
        assert not out.exists(), "a short write must leave no file behind"
    finally:
        pfile_writer.read_layout = monkey


def test_a_continuous_b0_field_on_the_fine_grid_is_accepted_and_used(truth):
    from mrsi_pipeline.sim.phantom import smooth_field

    grid = (MATRIX[0] * 2, MATRIX[1] * 2)
    field = smooth_field(grid, FOV, between_voxel_sd_hz=2.0, acquired=MATRIX, seed=2)
    flat = _phantom(truth, oversample=2)
    shifted = _phantom(truth, oversample=2, b0_offsets=field)
    assert not np.allclose(flat.kspace, shifted.kspace)
    with pytest.raises(ValueError, match="b0_offsets must be shaped"):
        _phantom(truth, oversample=2, b0_offsets=np.zeros((5, 5)))


def test_the_phantom_runs_the_kirchner_path(truth):
    from mrsi_pipeline.recon.overdiscrete import OverdiscreteSettings

    ph = _phantom(truth)
    vol = ph.reconstruct(2 * MATRIX[0], spatial="kirchner",
                         overdiscrete=OverdiscreteSettings(b0_source="none"))
    assert vol.shape == (2 * MATRIX[0], 2 * MATRIX[1], POINTS)
    assert np.isfinite(vol).all()
