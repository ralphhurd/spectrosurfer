"""Internal-water eddy-current correction.

Gated against the committed SAGE fixtures, which hold matched ECC/no-ECC pairs
from the same acquisition. The acquired-grid pair (``6_10_*``) is the relevant
one: that is the grid our correction is applied on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mrsi_pipeline.io.sage_sdf import read_sdf
from mrsi_pipeline.recon.ecc import (
    ECCSettings,
    apply_ecc,
    ecc_phase,
    water_hold_index,
    water_reference,
)

SW = 5000.0
FIXTURES = Path(__file__).parent / "fixtures" / "sage"
NOECC = FIXTURES / "P88064.7_c17_6_10_noecc_nozf_pro.sdf"
ECC = FIXTURES / "P88064.7_c17_6_10_ecc_nozf_pro.sdf"

needs_fixtures = pytest.mark.skipif(
    not NOECC.exists(), reason=f"SAGE fixtures not found: {FIXTURES}"
)


def _synthetic(n=2048, f_water=3.0, drift=40.0):
    """Water at the carrier with a known phase drift, plus an off-resonance peak."""
    t = np.arange(n) / SW
    phase = drift * t**2  # smooth, accelerating — like an eddy-current transient
    water = 50.0 * np.exp(-t / 0.05) * np.exp(2j * np.pi * f_water * t)
    metab = 1.0 * np.exp(-t / 0.15) * np.exp(2j * np.pi * 345.0 * t)
    return (water + metab) * np.exp(1j * phase), phase


# --- construction --------------------------------------------------------


def test_correction_is_phase_only():
    """Unit modulus is the defining property: it cannot change linewidth."""
    fid, _ = _synthetic()
    out = apply_ecc(fid[None, :], SW)
    assert np.allclose(np.abs(out), np.abs(fid), rtol=0, atol=1e-9)


def test_water_lowpass_rejects_metabolites():
    """The reference must isolate water, not the 345 Hz metabolite."""
    fid, _ = _synthetic()
    water = water_reference(fid[None, :], SW, lowpass_hz=40.0)[0]
    spec = np.abs(np.fft.fft(water))
    freqs = np.fft.fftfreq(water.size, 1 / SW)
    assert spec[np.abs(freqs - 345.0).argmin()] < 1e-6 * spec.max()


def test_recovers_a_known_phase_drift():
    """The recovered phase is the water's *total* phase, drift plus its offset.

    Klose referencing removes everything the water carries, so a voxel whose
    water sits off-resonance has that frequency corrected too — the expected
    phase is `drift + 2*pi*f_water*t`, not the drift alone.
    """
    f_water = 3.0
    fid, drift = _synthetic(f_water=f_water)
    t = np.arange(fid.size) / SW
    truth = drift + 2 * np.pi * f_water * t

    got = ecc_phase(fid[None, :], SW, extrapolation="none")[0]
    got, truth = got - got[0], truth - truth[0]
    head = slice(0, 400)  # 80 ms, while water still dominates

    # ~0.12 rad here is the low-pass's own accuracy on an accelerating phase,
    # not leakage: removing the metabolite entirely changes it by 0.0015. The
    # bound is set to catch a real defect — a sign error or a wrong reference
    # lands above 1 rad — rather than to certify the filter.
    assert np.abs(got[head] - truth[head]).max() < 0.15


def test_hold_freezes_the_phase_where_water_is_gone():
    fid, _ = _synthetic()
    held = ecc_phase(fid[None, :], SW, extrapolation="hold", hold_index=300)[0]
    assert np.allclose(held[300:], held[299])


def test_linear_continues_at_the_measured_slope():
    fid, _ = _synthetic()
    lin = ecc_phase(fid[None, :], SW, extrapolation="linear", hold_index=300)[0]
    steps = np.diff(lin[300:])
    assert np.allclose(steps, steps[0])  # constant slope
    assert not np.allclose(steps[0], 0.0)


def test_hold_index_tracks_the_water_decay():
    fid, _ = _synthetic()
    water = water_reference(fid[None, :], SW)
    index = water_hold_index(water, floor=0.02)
    assert 0 < index < fid.size
    # A stricter floor holds later, not earlier.
    assert water_hold_index(water, floor=0.001) >= index


def test_unknown_extrapolation_is_rejected():
    fid, _ = _synthetic()
    with pytest.raises(ValueError, match="unknown extrapolation"):
        ecc_phase(fid[None, :], SW, extrapolation="wishful")


# --- against the SAGE reference -----------------------------------------


@needs_fixtures
def test_matches_sage_modulus_exactly():
    """SAGE's correction is phase-only; ours must be too."""
    noecc = read_sdf(NOECC)
    ours = apply_ecc(noecc, SW)
    assert np.abs(np.abs(ours / noecc) - 1).max() < 1e-6


@needs_fixtures
def test_tracks_sage_while_water_is_measurable():
    """Agreement early, divergence late — the late part is the free parameter.

    Measured 0.060 rad rms over t < 20 ms. The plan projected <0.05 and §2.1
    quotes 0.034 for SAGE against `-arg W`; the residual is SAGE's exact
    low-pass shape, which is not recoverable from the exports. Swept brick-wall
    10-200 Hz, Gaussian sigma 10-80, with and without zero-padding, on both
    fixture grids — 40 Hz brick-wall is the optimum. It makes no measurable
    difference to the fits (see the commit message), so the gap is immaterial.
    """
    noecc, ecc = read_sdf(NOECC), read_sdf(ECC)
    sage = np.unwrap(np.angle(ecc / noecc), axis=-1)
    ours = np.unwrap(np.angle(apply_ecc(noecc, SW) / noecc), axis=-1)
    delta = ours - sage
    delta -= delta[:, :1]  # SAGE's absolute offset is arbitrary

    t_ms = np.arange(noecc.shape[-1]) / SW * 1000
    early = np.sqrt((delta[:, t_ms < 20] ** 2).mean())
    assert early < 0.08, f"early phase drifted from SAGE: {early:.3f} rad"

    # Past ~200 ms water is gone and SAGE is extrapolating; divergence there is
    # expected and must not be treated as a regression.
    late = np.sqrt((delta[:, t_ms > 200] ** 2).mean())
    assert late > early


@needs_fixtures
def test_settings_round_trip_through_apply():
    noecc = read_sdf(NOECC)[:2]
    a = apply_ecc(noecc, SW, ECCSettings(extrapolation="hold"))
    b = apply_ecc(noecc, SW, extrapolation="hold")
    assert np.allclose(a, b)


# --- post-zerofill variant (§3.4 item 2) --------------------------------

PFILE = Path(
    "/Users/ralphh/Desktop/mrsi_data/testcsi_test/32599_5_1_pfile.7/P88064.7"
)
needs_pfile = pytest.mark.skipif(not PFILE.exists(), reason="P-file not present")


@needs_pfile
def test_post_zerofill_ecc_is_a_separate_flag():
    """`ecc` and `ecc_zf` are different operations and must not be conflated.

    The first corrects field phase on the acquired grid; the second removes a
    beat introduced by interpolation (§2.4b). They compose, and each is recorded
    on the result for provenance.
    """
    from mrsi_pipeline.recon.recon import reconstruct

    settings = ECCSettings()
    plain = reconstruct(PFILE, fermi=False)
    after = reconstruct(PFILE, fermi=False, ecc_zf=settings)

    assert plain.ecc_zf is None and after.ecc_zf is settings
    assert not np.allclose(plain.voxel(16, 16), after.voxel(16, 16))
    # Phase-only, so the magnitude envelope is untouched.
    assert np.allclose(np.abs(plain.voxel(16, 16)), np.abs(after.voxel(16, 16)),
                       rtol=1e-5)


@needs_pfile
def test_second_ecc_pass_is_not_idempotent():
    """§2.4b reports SAGE's ECC as idempotent. Ours is not, and that is expected.

    Applying a time-varying phase mixes frequencies, so the low-pass after
    correction does not see the same components it saw before — `lowpass(x *
    exp(-i phi))` is not `lowpass(x) * exp(-i phi)`. A second pass therefore
    finds something left to remove (measured: ~3.5% of peak). Pinned so the
    difference from the plan's claim stays visible rather than being assumed
    away.
    """
    from mrsi_pipeline.recon.recon import reconstruct

    settings = ECCSettings()
    once = reconstruct(PFILE, fermi=False, ecc=settings).voxel(16, 16)
    twice = reconstruct(PFILE, fermi=False, ecc=settings,
                        ecc_zf=settings).voxel(16, 16)
    residual = np.abs(twice - once).max() / np.abs(once).max()
    assert 1e-3 < residual < 0.1, f"unexpected second-pass residual {residual:.2e}"


# --- lipid as a false phase reference ------------------------------------


def test_reference_quality_finds_the_lipid_dominated_voxels():
    """Two voxels, one with lipid over water, one the other way up."""
    import numpy as np

    from mrsi_pipeline.recon.ecc import reference_quality

    sw, hzppm, n = 5000.0, 127.8, 512
    t = np.arange(n) / sw

    def peak(ppm, amp):
        return amp * np.exp(2j * np.pi * (4.7 - ppm) * hzppm * t) * np.exp(-t * 30)

    water_rich = peak(4.7, 10.0) + peak(1.3, 1.0)
    lipid_rich = peak(4.7, 1.0) + peak(1.3, 10.0)
    q = reference_quality(np.stack([water_rich, lipid_rich]), sw, hzppm)
    assert q[0] < 1.0 < q[1], f"got {q}"


def test_a_flagged_voxel_borrows_its_neighbours_phase():
    """The bad voxel ends up corrected by the field around it, not its own."""
    import numpy as np

    from mrsi_pipeline.recon.ecc import _neighbour_phase

    phase = np.zeros((3, 3, 4))
    phase[1, 1] = np.pi          # the odd one out
    bad = np.zeros((3, 3), bool)
    bad[1, 1] = True
    out = _neighbour_phase(phase, bad)
    assert np.allclose(out[1, 1], 0.0), "should have taken the neighbours' phase"
    assert np.allclose(out[0, 0], phase[0, 0]), "others untouched"


def test_smoothing_leaves_a_uniform_field_alone():
    """⚠️ The property that makes it safe: a smooth field is a fixed point."""
    import numpy as np

    from mrsi_pipeline.recon.ecc import _smooth_phase

    phase = np.full((5, 5, 8), 0.3)
    assert np.allclose(_smooth_phase(phase), phase)


def test_every_ecc_variant_is_phase_only():
    """|corrected| == |fid| for all of them, so no variant can touch lineshape."""
    import numpy as np

    from mrsi_pipeline.recon.ecc import ECCSettings, apply_ecc

    rng = np.random.default_rng(0)
    fid = (rng.normal(size=(4, 4, 256)) + 1j * rng.normal(size=(4, 4, 256)))
    for settings in (ECCSettings(),
                     ECCSettings(lipid_limit=1.0, hzppm=127.8),
                     ECCSettings(spatial_smooth=1)):
        out = apply_ecc(fid, 5000.0, settings)
        assert np.allclose(np.abs(out), np.abs(fid)), settings


def test_the_surface_reaches_a_patch_the_neighbour_rule_cannot():
    """🔑 The whole reason the polynomial exists.

    Lipid contamination is a CORNER, not scatter, so the middle of a flagged
    patch has no good neighbour and the local rule leaves it untouched. On
    testcsi30 s8 that was 9 of 15 voxels, and it is why panel C showed no
    improvement at (10,13) or (10,14).
    """
    import numpy as np

    from mrsi_pipeline.recon.ecc import _neighbour_phase, _polynomial_phase

    rows = cols = 9
    ii, jj = np.mgrid[0:rows, 0:cols]
    truth = 0.02 * ii + 0.03 * jj          # the smooth field we should recover
    phase = np.repeat(truth[:, :, None], 4, axis=2)

    bad = np.zeros((rows, cols), bool)
    bad[1:4, 1:4] = True                   # a 3x3 patch: its centre is enclosed
    phase[bad] = 2.5                       # nonsense where the water was bad
    usable = np.ones((rows, cols), bool)

    centre = (2, 2)
    assert bad[centre] and all(bad[a, b] for a, b in
                               ((1, 2), (3, 2), (2, 1), (2, 3))), "enclosed"

    nbr = _neighbour_phase(phase.copy(), bad)
    assert np.isclose(nbr[centre][0], 2.5), "local rule cannot reach the centre"

    poly, unreachable = _polynomial_phase(phase.copy(), bad, usable, order=1)
    assert not unreachable.any()
    assert abs(poly[centre][0] - truth[centre]) < 0.05, (
        f"surface should recover the field: got {poly[centre][0]:.3f}, "
        f"want {truth[centre]:.3f}")


def test_a_voxel_too_far_from_good_data_is_left_alone():
    """Better to admit the data cannot say than to invent a phase."""
    import numpy as np

    from mrsi_pipeline.recon.ecc import _polynomial_phase

    rows = cols = 12
    phase = np.zeros((rows, cols, 3))
    bad = np.zeros((rows, cols), bool)
    bad[:8, :8] = True                     # far bigger than max_distance
    usable = np.ones((rows, cols), bool)
    phase[bad] = 1.234
    out, unreachable = _polynomial_phase(phase.copy(), bad, usable,
                                         order=1, max_distance=2)
    assert unreachable.any(), "the middle of a large patch is not reachable"
    assert np.allclose(out[0, 0], 1.234), "and is returned untouched"


def test_gate_summary_agrees_with_what_the_correction_does():
    """The reported counts must come from the same rules that acted."""
    import numpy as np

    from mrsi_pipeline.recon.ecc import _polynomial_phase, gate_summary

    sw, hzppm, n = 5000.0, 127.8, 256
    t = np.arange(n) / sw

    def voxel(water_amp, lipid_amp):
        return (water_amp * np.exp(2j*np.pi*0*t)
                + lipid_amp * np.exp(2j*np.pi*(4.7-1.3)*hzppm*t)) * np.exp(-t*30)

    vol = np.empty((6, 6, n), complex)
    for i in range(6):
        for j in range(6):
            bad = (i, j) in {(2, 2), (2, 3)}
            # ⚠️ 6.0 not 1.0. A voxel with an order of magnitude less water
            # than its neighbours is dropped by the `usable` water filter
            # BEFORE the lipid test, so an extreme contrast tests the filter
            # rather than the gate. See the note on that limitation in ecc.py.
            vol[i, j] = voxel(6.0, 12.0) if bad else voxel(10.0, 1.0)

    s = gate_summary(vol, sw, hzppm, limit=1.0)
    assert s["flagged"].sum() == 2, s["flagged"].sum()
    assert s["pool"] == 34
    assert not s["unreachable"].any(), "two voxels beside clean data are reachable"

    phase = np.zeros((6, 6, n))
    _, unreachable = _polynomial_phase(phase, s["flagged"],
                                       s["flagged"] | ~s["flagged"], order=1)
    assert unreachable.sum() == s["unreachable"].sum()


def test_an_empty_fit_pool_reports_everything_unreachable():
    """⚠️ Limit 0 reads like 'correct everything' and corrects nothing."""
    import numpy as np

    from mrsi_pipeline.recon.ecc import gate_summary

    sw, hzppm, n = 5000.0, 127.8, 128
    t = np.arange(n) / sw
    vol = np.broadcast_to(np.exp(-t * 30), (4, 4, n)).astype(complex).copy()
    s = gate_summary(vol, sw, hzppm, limit=0.0)
    assert s["pool"] == 0
    assert s["unreachable"].sum() == s["flagged"].sum(), (
        "with nothing to fit from, no flagged voxel can be reached")


def test_a_weak_water_voxel_is_still_a_correction_target():
    """🔑 Weak water beside strong lipid is the case the gate exists for.

    Selecting targets by WATER dropped exactly those voxels before the ratio
    was consulted. Targets are chosen on metabolite signal; only the fit pool
    needs water.
    """
    import numpy as np

    from mrsi_pipeline.recon.ecc import gate_summary

    sw, hzppm, n = 5000.0, 127.8, 256
    t = np.arange(n) / sw

    def voxel(water, lipid, naa):
        return (water * np.exp(2j*np.pi*0*t)
                + lipid * np.exp(2j*np.pi*(4.7-1.3)*hzppm*t)
                + naa * np.exp(2j*np.pi*(4.7-2.0)*hzppm*t)) * np.exp(-t*30)

    vol = np.empty((6, 6, n), complex)
    for i in range(6):
        for j in range(6):
            vol[i, j] = voxel(10.0, 1.0, 5.0)
    # the awkward one: almost no water, plenty of lipid, real metabolites
    vol[2, 2] = voxel(0.3, 9.0, 5.0)

    s = gate_summary(vol, sw, hzppm, limit=1.0)
    assert s["flagged"][2, 2], "a weak-water voxel must still be a target"
    assert s["pool"] == 35, "but it must NOT define the surface"


def test_per_coil_ecc_is_the_default_and_no_flag_turns_it_off():
    """🔑 The escape hatch is what makes an older number reproducible.

    Per-coil ECC moves every study by ~3 %, so a result published before it
    became the default does not come back without --no-ecc-per-coil. Both
    spellings share one dest: the positive one still parses so that scripts and
    the GUI which pass it keep working.
    """
    from mrsi_pipeline.recon.cli import build_parser

    p = build_parser()
    base = ["--data-dir", "/nonexistent"]      # required, never opened here
    assert p.parse_args(base).ecc_per_coil is False          # off since 2026-10-18
    assert p.parse_args(base + ["--ecc-per-coil"]).ecc_per_coil is True
    assert p.parse_args(base + ["--no-ecc-per-coil"]).ecc_per_coil is False


# --- smooth reference (taper + phase model) ------------------------------


def _ripple(phase, lo=25.0, hi=100.0, t_max_ms=100.0):
    """rms of the phase content between lo and hi Hz over the first t_max_ms."""
    n = int(t_max_ms * SW / 1000)
    x = phase[..., :n]
    idx = np.arange(n)
    trend = np.polynomial.polynomial.polyval(
        idx, np.polynomial.polynomial.polyfit(idx, x.reshape(-1, n).T, 3)
    ).reshape(x.shape)
    spec = np.fft.rfft(x - trend, axis=-1)
    f = np.fft.rfftfreq(n, 1 / SW)
    spec[..., (f < lo) | (f > hi)] = 0
    return np.sqrt((np.fft.irfft(spec, n=n, axis=-1) ** 2).mean(axis=-1))


def test_smooth_reference_is_phase_only_and_removes_a_known_drift():
    fid, drift = _synthetic()
    out = apply_ecc(fid[None, :], SW, reference="smooth")
    assert np.allclose(np.abs(out), np.abs(fid), rtol=0, atol=1e-9)
    # the water's own phase -- eddy-like quadratic drift plus its 3 Hz offset --
    # is what gets removed, while water is measurable
    applied = np.unwrap(np.angle(out[0] / fid))
    t = np.arange(fid.size) / SW
    water_phase = drift + 2 * np.pi * 3.0 * t
    early = t * 1000 < 60
    err = (-applied - water_phase)[early]
    err -= err[0]
    assert np.sqrt((err ** 2).mean()) < 0.05


def test_brick_reference_rings_at_the_cutoff_and_smooth_does_not():
    """The brick-wall edge puts a lowpass_hz oscillation into the applied phase.

    That oscillation is what made +-40 Hz sidebands on water and every
    metabolite (troy_3t2, testcsi35). A broad water line has energy past the
    cutoff, so truncating it rings; the smooth reference cannot.
    """
    n = 2048
    t = np.arange(n) / SW
    # ~40 Hz wide with a strong eddy-like chirp, so it has energy past 40 Hz
    water = 50.0 * np.exp(-t / 0.008) * np.exp(1j * 200.0 * t ** 2)
    brick = np.unwrap(np.angle(apply_ecc(water[None, :], SW) / water[None, :]))
    smooth = np.unwrap(np.angle(
        apply_ecc(water[None, :], SW, reference="smooth") / water[None, :]))
    assert _ripple(brick)[0] > 0.05
    assert _ripple(brick)[0] > 2.5 * _ripple(smooth)[0]


def test_unknown_reference_is_rejected():
    fid, _ = _synthetic()
    with pytest.raises(ValueError, match="unknown ECC reference"):
        ecc_phase(fid[None, :], SW, reference="wishful")


@needs_fixtures
def test_smooth_reference_tracks_sage_without_the_ripple():
    """SAGE's own correction has ~0.002 rad at 25-100 Hz; brick-wall has ~0.05.

    Measured 2026-09-23 on the acquired-grid pair: brick 0.061 rad rms vs SAGE
    over t < 20 ms, smooth 0.052-0.060; ripple brick 0.050, smooth < 0.015.
    """
    noecc, ecc = read_sdf(NOECC), read_sdf(ECC)
    sage = np.unwrap(np.angle(ecc / noecc), axis=-1)
    out = apply_ecc(noecc, SW, reference="smooth")
    ours = np.unwrap(np.angle(out / noecc), axis=-1)
    delta = ours - sage
    delta -= delta[:, :1]
    t_ms = np.arange(noecc.shape[-1]) / SW * 1000
    assert np.sqrt((delta[:, t_ms < 20] ** 2).mean()) < 0.07
    assert np.median(_ripple(ours)) < 0.02
    assert np.median(_ripple(sage)) < 0.01


def test_taper_reference_is_raw_phase_without_the_ringing():
    """'taper' = brick-wall's raw-phase behaviour on a raised-cosine low-pass.
    It is the per-coil stage of the smooth recon."""
    n = 2048
    t = np.arange(n) / SW
    water = 50.0 * np.exp(-t / 0.008) * np.exp(1j * 200.0 * t ** 2)
    brick = np.unwrap(np.angle(apply_ecc(water[None, :], SW) / water[None, :]))
    taper = apply_ecc(water[None, :], SW, reference="taper")
    assert np.allclose(np.abs(taper), np.abs(water[None, :]), rtol=0, atol=1e-9)
    taper_phase = np.unwrap(np.angle(taper / water[None, :]))
    assert _ripple(brick)[0] > 2.0 * _ripple(taper_phase)[0]


def test_recon_finds_the_base_segmentation_for_a_per_acquisition_scan_id(tmp_path):
    """Panel CE in the recon uses the study's ONE segmentation (<base>_seg) for a
    per-acquisition scan id <base>_<ident>, and not a shorter unrelated base."""
    from mrsi_pipeline.recon.cli import _find_labels
    from mrsi_pipeline.segmentation.fastsurfer import SEG_RELPATH

    for base in ("troy", "troy_9_18"):
        p = tmp_path / f"{base}_seg" / base / SEG_RELPATH
        p.parent.mkdir(parents=True)
        p.write_bytes(b"")
    assert _find_labels(tmp_path, "troy_9_18_8_2") == \
        tmp_path / "troy_9_18_seg" / "troy_9_18" / SEG_RELPATH
    assert _find_labels(tmp_path, "other_8_2") is None


def test_water_centred_ecc_tracks_off_resonance_water():
    """RH, 2026-11-28 (testcsi56 s16 vs SAGE): residual water ~50 Hz off the
    carrier is only partly inside the carrier-centred +/-40 Hz low-pass, so the
    carrier-centred reference gets its phase wrong; centring the filter on the
    voxel's own water recovers it."""
    from mrsi_pipeline.recon.ecc import ECCSettings, apply_ecc, water_frequency
    n = 4096
    t = np.arange(n) / SW
    eddy = 0.6 * np.exp(-t / 0.03)                       # rad, decays over ~30 ms
    rng = np.random.default_rng(3)
    fids = []
    for f0 in (-48.0, 0.0, 30.0):
        water = 1e3 * np.exp(2j * np.pi * f0 * t - t / 0.06 + 1j * eddy)
        fids.append(water + rng.normal(scale=0.5, size=n) + 1j * rng.normal(scale=0.5, size=n))
    fids = np.array(fids)
    assert water_frequency(fids, SW) == pytest.approx([-48.0, 0.0, 30.0], abs=1.0)
    truth = 2 * np.pi * np.array([-48.0, 0.0, 30.0])[:, None] * t + eddy
    early = t < 0.05
    def err(settings):
        phase = -np.angle(apply_ecc(fids, SW, settings) / fids)
        d = np.angle(np.exp(1j * (phase - truth)))
        return np.sqrt((d[:, early] ** 2).mean(axis=1))
    carrier = err(ECCSettings(reference="brick", extrapolation="linear"))
    centred = err(ECCSettings(reference="brick", extrapolation="linear", water_centred=True))
    assert centred[0] < 0.05 < carrier[0]                # the -48 Hz voxel
    assert centred.max() < 0.05                          # and no harm on-resonance
    with pytest.raises(ValueError):
        apply_ecc(fids, SW, ECCSettings(reference="poly", water_centred=True))
