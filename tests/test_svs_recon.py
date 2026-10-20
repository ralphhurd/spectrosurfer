"""Single-voxel reading and reconstruction.

The synthetic tests run everywhere. The ones touching real P-files skip unless
the example study is present, in the same style as ``test_integration.py`` — no
data is committed.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

DATA_DIR = Path(os.environ.get(
    "MRSI_SVS_TEST_DATA", "/Users/ralphh/Desktop/MRS_data/testcsi_test"))


def _pfile(series: int) -> Path | None:
    found = sorted((DATA_DIR / f"32599_{series}_1_pfile.7").glob("P*.7"))
    return found[0] if found else None


# --- frame alignment: the phase-cycling trap ------------------------------

def test_align_frames_recovers_a_phase_cycled_reference():
    """A 2-step cycle cancels on averaging; alignment must recover it.

    This is not hypothetical. Both example series carry an 8-frame water
    reference in two groups 180 degrees apart, and averaging it as acquired
    gives coherence 0.149 — the reference is destroyed, and with it every
    channel's phase and weight.
    """
    from mrsi_pipeline.svs.recon import align_frames, average_frames, coherence

    rng = np.random.default_rng(0)
    base = rng.normal(size=64) + 1j * rng.normal(size=64)
    base[0] = 10.0 + 3.0j  # a definite t=0 phase to cycle about
    cycle = np.array([0, 0, np.pi, np.pi, 0, 0, np.pi, np.pi])
    frames = base[None, :] * np.exp(1j * cycle)[:, None]

    assert coherence(frames) < 0.2          # as acquired: cancels
    assert coherence(align_frames(frames)) == pytest.approx(1.0)
    # and the recovered mean is the underlying frame, not a fraction of it
    assert np.allclose(average_frames(frames), base)


def test_align_frames_keeps_each_coil_on_its_own_phase():
    """Alignment must not rotate coils onto a common phase.

    Doing so would erase the inter-coil phase difference that the water-
    referenced combination exists to exploit — the combination would then sum
    channels that are already aligned and gain nothing.
    """
    from mrsi_pipeline.svs.recon import align_frames

    base = np.array([1.0 + 0j, 0.5, 0.25])
    for coil_phase in (0.0, 1.1, -2.4):
        frames = np.stack([base * np.exp(1j * coil_phase)] * 4)
        out = align_frames(frames)
        assert np.angle(out[0, 0]) == pytest.approx(coil_phase)


# --- the ECC split --------------------------------------------------------

def test_phase_from_water_matches_ecc_phase():
    """The refactor is behaviour-preserving for the MRSI path."""
    from mrsi_pipeline.recon.ecc import ecc_phase, phase_from_water, water_reference

    rng = np.random.default_rng(1)
    t = np.arange(512)
    fid = (np.exp(-t / 200.0) * np.exp(2j * np.pi * 0.001 * t)
           + 0.01 * (rng.normal(size=512) + 1j * rng.normal(size=512)))
    sw = 5000.0
    assert np.allclose(ecc_phase(fid, sw), phase_from_water(water_reference(fid, sw)))


# --- the box lattice ------------------------------------------------------

def test_sample_box_fractions_on_a_known_volume():
    """Half-and-half labelling gives a half fraction."""
    from mrsi_pipeline.imaging.dicom import Volume
    from mrsi_pipeline.segmentation.project import fractions, sample_box

    data = np.zeros((40, 40, 40), dtype=np.int16)
    data[:, 20:, :] = 17            # label 17 fills +y
    aff = np.eye(4); aff[:3, 3] = [-20, -20, -20]
    vol = Volume(data=data, affine=aff)

    # The box centre sits half a voxel below the label boundary (world y = 0) so
    # the 10 samples straddle it 5/5 with none landing *on* it. A sample exactly
    # on the boundary is resolved by np.rint's banker's rounding, which would
    # make this assertion about rounding rather than about sampling.
    got = sample_box(vol, [0.5, -0.5, 0.5], np.array([1.0, 0, 0]),
                     np.array([0, 1.0, 0]), np.array([0, 0, 1.0]),
                     (10.0, 10.0, 10.0), sample_mm=1.0)
    assert got.size == 1000
    assert fractions(got[None, :], {17})[0] == pytest.approx(0.5)


def test_sample_labels_still_uses_the_shared_lattice():
    """sample_labels must be the same measurement as sample_box, per cell."""
    from mrsi_pipeline.imaging.dicom import Volume
    from mrsi_pipeline.imaging.pfile import MRSIGeometry
    from mrsi_pipeline.segmentation.project import sample_box, sample_labels

    data = np.zeros((60, 60, 60), dtype=np.int16)
    data[25:35, 25:35, 25:35] = 11
    aff = np.eye(4); aff[:3, 3] = [-30, -30, -30]
    vol = Volume(data=data, affine=aff)
    geom = MRSIGeometry(
        center=np.zeros(3), row_dir=np.array([1.0, 0, 0]), col_dir=np.array([0, 1.0, 0]),
        normal=np.array([0, 0, 1.0]), fov=(32.0, 32.0), slice_thickness=10.0,
        matrix=(16, 16), zerofill=32, press_center=np.zeros(3),
        press_size=np.array([15.0, 15.0, 10.0]), psd="probe", revision=30.0,
    )
    grid = sample_labels(vol, geom)
    ix, iy = geom.analyzed_indices()[0]
    vx, vy = geom.voxel_size
    direct = sample_box(vol, geom.cell_center(ix, iy), geom.row_dir, geom.col_dir,
                        geom.normal, (vx, vy, geom.slice_thickness))
    assert np.array_equal(grid[0], direct)


# --- real data ------------------------------------------------------------

@pytest.mark.skipif(_pfile(8) is None, reason=f"SVS example data not under {DATA_DIR}")
def test_reads_the_real_frame_split():
    from mrsi_pipeline.svs.pfile import read_coil_frames, read_svs_layout, split_frames

    layout = read_svs_layout(_pfile(8))
    assert (layout.n_water, layout.n_average, layout.n_coils) == (8, 196, 32)
    water, metab = split_frames(read_coil_frames(_pfile(8), 0, layout), layout)
    assert water.shape == (8, 4096) and metab.shape == (196, 4096)


@pytest.mark.skipif(_pfile(5) is None, reason=f"MRSI example data not under {DATA_DIR}")
def test_mrsi_pfile_is_refused():
    """Reading a 16x16 acquisition as averages would average across space."""
    from mrsi_pipeline.svs.pfile import NotSingleVoxel, read_svs_layout

    with pytest.raises(NotSingleVoxel, match="16x16"):
        read_svs_layout(_pfile(5))


@pytest.mark.skipif(_pfile(8) is None, reason=f"SVS example data not under {DATA_DIR}")
def test_reconstruction_puts_naa_above_the_noise():
    """The end-to-end check that the phase cycle is handled.

    With the cycle left in, this spectrum has no NAA at all — every peak sits
    within 66 Hz of the carrier, i.e. is residual water. NAA being the tallest
    metabolite resonance is the cheapest statement that the recon is sound.
    """
    from mrsi_pipeline.recon.prewhiten import ppm_axis
    from mrsi_pipeline.svs.recon import reconstruct_pfile

    result = reconstruct_pfile(_pfile(8))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(result.fid)))
    ppm = ppm_axis(result.points, result.spectral_width, result.hzppm)
    noise = spectrum[(ppm > 9) & (ppm < 11)].std()

    def peak(lo, hi):
        return spectrum[(ppm > lo) & (ppm < hi)].max() / noise

    naa = peak(1.9, 2.15)
    assert naa > 10, f"NAA only {naa:.1f}x noise — check the frame alignment"
    assert naa > peak(3.15, 3.28), "NAA should exceed choline in brain"


# --- pure water subtraction ----------------------------------------------

def test_pws_cancels_metabolites_and_hits_the_target():
    """``W - S`` is water-only, so the subtraction is metabolite-neutral.

    Built from a synthetic water + metabolite pair where the answer is known:
    the reference holds the full water, the suppressed spectrum holds a known
    fraction of it, and both hold the *same* metabolite signal.
    """
    from mrsi_pipeline.svs.recon import pure_water_subtraction

    sw, n = 5000.0, 2048
    t = np.arange(n) / sw
    water = np.exp(-t * 8.0) * np.exp(2j * np.pi * 1.0 * t)      # at the carrier
    metab = 0.02 * np.exp(-t * 25.0) * np.exp(2j * np.pi * 340.0 * t)  # far off
    alpha = 0.065

    got, before, after = pure_water_subtraction(
        alpha * water + metab, water + metab, sw, target_residual=0.01)
    assert before == pytest.approx(alpha, rel=0.02)
    assert after == pytest.approx(0.01, rel=0.05)
    # The metabolite must survive untouched: it is common to both signals, so it
    # cancels in W - S and the subtraction cannot reach it. What is left is the
    # metabolite plus exactly the target residual water — not the metabolite
    # alone, which is what leaving 1 % by design means.
    # Tolerance is a few per cent, not machine precision, and the reason is in
    # the method: residual_fraction low-passes a reference that also contains
    # metabolites, so a little metabolite leaks into the water estimate and the
    # scale factor inherits ~1-2 % relative error. Real data has far more water
    # than this synthetic pair, so the leakage there is smaller still.
    expected = metab + 0.01 * water
    assert np.abs(got - expected).max() < 0.05 * np.abs(metab).max()


def test_pws_removes_a_phase_mismatched_residual():
    """A residual out of phase with the reference must still be subtracted.

    A CSF-null train's residual water is a different compartment from the
    unsuppressed reference, so the two are not on a common phase. The real scale
    ``(a - r)/(1 - a)`` removes only the in-phase part and leaves a dispersive,
    non-decaying residual -- the ringing that LCModel fit into NAA/MYO. The
    complex least-squares scale corrects the phase and removes it.
    """
    from mrsi_pipeline.svs.recon import pure_water_subtraction, residual_fraction

    sw, n = 5000.0, 2048
    t = np.arange(n) / sw
    water = np.exp(-t * 8.0).astype(complex)                          # at carrier
    metab = 0.02 * np.exp(-t * 25.0) * np.exp(2j * np.pi * 340.0 * t)  # far off
    alpha, phi = 0.06, 0.9   # residual water 0.9 rad out of phase with reference
    supp = alpha * np.exp(1j * phi) * water + metab
    ref = water + metab

    got, before, after = pure_water_subtraction(supp, ref, sw, target_residual=0.0)
    assert before == pytest.approx(alpha, rel=0.03)
    assert after < 0.05 * before                       # residual essentially gone

    # The old real-scalar subtraction would leave most of it (dispersive).
    beta = before / (1.0 - before)
    real_after = residual_fraction(supp - beta * (ref - supp), ref, sw)
    assert real_after > 0.5 * before and after < 0.1 * real_after

    # Metabolite is common to both, so it must survive the subtraction.
    assert np.abs(got - metab).max() < 0.05 * np.abs(metab).max()


def test_pws_declines_when_already_below_target():
    """Subtracting further would over-rotate — the baseline damage to avoid."""
    from mrsi_pipeline.svs.recon import pure_water_subtraction

    sw, n = 5000.0, 512
    t = np.arange(n) / sw
    water = np.exp(-t * 8.0).astype(complex)
    got, before, after = pure_water_subtraction(
        0.005 * water, water, sw, target_residual=0.01)
    assert before == after and np.allclose(got, 0.005 * water)


def test_pws_refuses_an_unsuppressed_input():
    """A residual at 100 % means water and metabolite frames were swapped."""
    from mrsi_pipeline.svs.recon import pure_water_subtraction

    sw, n = 5000.0, 512
    water = np.exp(-np.arange(n) / sw * 8.0).astype(complex)
    with pytest.raises(ValueError, match="not suppressed"):
        pure_water_subtraction(water, water, sw)


def test_frequency_alignment_keeps_the_voxel_offset():
    """Align to the median, not to zero.

    The water shift against NAA is the voxel temperature measurement; zeroing it
    here would discard it silently.
    """
    from mrsi_pipeline.svs.recon import align_frequency, frame_frequencies

    sw, n = 5000.0, 1024
    t = np.arange(n) / sw
    base = np.exp(-t * 10.0)
    offsets = 12.0 + np.array([-1.5, 0.0, 1.5, 0.5])   # 12 Hz voxel offset
    frames = np.stack([base * np.exp(2j * np.pi * f * t) for f in offsets])

    before = frame_frequencies(frames, sw)
    got = frame_frequencies(align_frequency(frames, sw), sw)
    # State the reduction, not an absolute floor: a low-pass on a short record
    # leaves a little edge effect, and pinning that would make the test about
    # the filter rather than about the alignment.
    assert got.std() < 0.25 * before.std()
    assert np.median(got) == pytest.approx(12.0, abs=0.5)   # voxel offset kept


def test_water_groups_only_claims_a_structure_it_knows():
    """Guessing a cycle structure would put the reference at the wrong phase."""
    from mrsi_pipeline.svs.pfile import SVSLayout, water_groups

    def layout(n_water):
        return SVSLayout(offset=0, n_coils=1, frames_per_coil=n_water + 2,
                         points=8, n_water=n_water, n_average=1)

    groups = water_groups(layout(8))
    assert groups["metab_phase"] == ([0, 1], [2, 3])
    assert groups["rx_tx"] == ([4, 5], [6, 7])
    assert water_groups(layout(4)) == {}      # unknown layout -> no claim
    assert water_groups(layout(16)) == {}


@pytest.mark.skipif(_pfile(8) is None, reason=f"SVS example data not under {DATA_DIR}")
def test_the_water_cycle_is_where_water_groups_says_it_is():
    """The documented pairs must match the file, or the note is fiction.

    Non-inverted pairs carry the metabolite phase; inverted ones sit ~180
    degrees away. Checked against the data because the structure came from a
    display, and a mislabelled pair would hand the combination a reference at
    the wrong phase.
    """
    from mrsi_pipeline.svs.pfile import (read_coil_frames, read_svs_layout,
                                         split_frames, water_groups)

    layout = read_svs_layout(_pfile(8))
    water, metab = split_frames(read_coil_frames(_pfile(8), 0, layout), layout)
    metab_phase = np.angle(metab[:, 0].mean())

    for name, (keep, flipped) in water_groups(layout).items():
        near = np.angle(np.exp(1j * (np.angle(water[keep, 0]) - metab_phase)))
        away = np.angle(np.exp(1j * (np.angle(water[flipped, 0]) - metab_phase)))
        assert np.all(np.abs(near) < np.pi / 3), f"{name}: non-inverted off phase"
        assert np.all(np.abs(away) > 2 * np.pi / 3), f"{name}: inverted not inverted"


def test_the_fit_gets_the_water_removed_and_the_measurement_keeps_it():
    """Default target is zero, and the pre-subtraction spectrum survives.

    The two uses pull opposite ways: LCModel wants no residual water (it only
    loads the spline), while voxel temperature and deoxy-Hb line shape are
    *measured on* that residual. Serving both means removing it from ``fid`` and
    retaining ``fid_before_pws`` — so a regression that dropped either would
    silently cost one of them.
    """
    from mrsi_pipeline.svs.recon import DEFAULT_TARGET_RESIDUAL, reconstruct

    assert DEFAULT_TARGET_RESIDUAL == 0.0

    sw, n = 5000.0, 1024
    t = np.arange(n) / sw
    water = np.exp(-t * 8.0) * np.exp(2j * np.pi * 1.0 * t)
    metab = 0.02 * np.exp(-t * 25.0) * np.exp(2j * np.pi * 340.0 * t)
    alpha = 0.05
    # One coil, the 4-pair water cycle, a handful of identical averages.
    cycle = np.array([0, 0, np.pi, np.pi, 0, 0, np.pi, np.pi])
    water_frames = (water + metab)[None, :] * np.exp(1j * cycle)[:, None]
    metab_frames = np.stack([alpha * water + metab] * 4)

    result = reconstruct([(water_frames, metab_frames)],
                         spectral_width=sw, hzppm=127.8)
    assert result.residual_before == pytest.approx(alpha, rel=0.05)
    assert result.residual_after < 0.01          # removed from the fit
    assert result.fid_before_pws is not None     # kept for the measurement
    from mrsi_pipeline.svs.recon import residual_fraction
    assert residual_fraction(result.fid_before_pws, result.water, sw) == \
        pytest.approx(alpha, rel=0.05)


# --- the lineshape ratio: a direct test of PWS's assumption ---------------

def test_lineshape_ratio_is_one_when_the_residual_is_a_scaled_copy():
    """Uniform suppression leaves the lineshape untouched, so the ratio is 1."""
    from mrsi_pipeline.svs.recon import lineshape_ratio

    sw, n, hz = 5000.0, 4096, 127.8
    t = np.arange(n) / sw
    water = np.exp(-t * 20.0) * np.exp(2j * np.pi * 0.0 * t)
    assert lineshape_ratio(0.03 * water, water, sw, hz) == pytest.approx(1.0, abs=0.02)


def test_lineshape_ratio_catches_compartment_selective_suppression():
    """Two water compartments, one suppressed harder — the ratio must move.

    This is the measured failure at caudate: the residual came back 2.06x the
    reference's linewidth because suppression stripped the narrow, long-T2
    component while the unsuppressed reference kept it. PWS subtracts a scaled
    ``W - S`` and is only valid when that cannot happen.
    """
    from mrsi_pipeline.svs.recon import lineshape_ratio

    sw, n, hz = 5000.0, 4096, 127.8
    t = np.arange(n) / sw
    narrow = np.exp(-t * 5.0).astype(complex)     # long T2, e.g. CSF
    broad = np.exp(-t * 40.0).astype(complex)     # short T2, e.g. tissue
    reference = narrow + broad
    # Suppression that removes the narrow component far more effectively.
    residual = 0.002 * narrow + 0.05 * broad
    assert lineshape_ratio(residual, reference, sw, hz) > 1.5


def test_reconstruct_reports_the_lineshape_ratio():
    from mrsi_pipeline.svs.recon import PWS_LINESHAPE_WARN, reconstruct

    sw, n = 5000.0, 2048
    t = np.arange(n) / sw
    water = np.exp(-t * 20.0).astype(complex)
    metab = 0.02 * np.exp(-t * 25.0) * np.exp(2j * np.pi * 340.0 * t)
    cycle = np.array([0, 0, np.pi, np.pi, 0, 0, np.pi, np.pi])
    result = reconstruct(
        [((water + metab)[None, :] * np.exp(1j * cycle)[:, None],
          np.stack([0.03 * water + metab] * 4))],
        spectral_width=sw, hzppm=127.8)
    assert result.lineshape_ratio == pytest.approx(1.0, abs=0.05)
    assert result.lineshape_ratio < PWS_LINESHAPE_WARN


# --- one study directory holding MRSI and SVS together --------------------

def test_discover_pfile_orders_series_numerically(tmp_path):
    """Lexical order puts series 11 before series 5 — and that picks the wrong file.

    Not cosmetic: with five series in one directory the MRSI recon would have
    reconstructed a single-voxel acquisition, silently.
    """
    from mrsi_pipeline.io.config import all_pfiles, series_number

    for series in (5, 8, 9, 11, 12):
        d = tmp_path / f"32599_{series}_1_pfile.7"
        d.mkdir()
        (d / f"P{series:05d}.7").write_bytes(b"")
    assert [series_number(p.parent)[0] for p in all_pfiles(tmp_path)] == [5, 8, 9, 11, 12]


@pytest.mark.skipif(_pfile(8) is None, reason=f"SVS example data not under {DATA_DIR}")
def test_the_two_tools_split_one_directory():
    """MRSI discovery skips single-voxel files and SVS discovery skips the MRSI."""
    from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
    from mrsi_pipeline.io.config import discover_pfile
    from mrsi_pipeline.svs.cli import discover_svs

    mrsi = discover_pfile(DATA_DIR)
    assert mrsi is not None
    assert read_mrsi_geometry(mrsi).matrix != (1, 1), "picked a single-voxel file"

    series = [s for s, _ in discover_svs(DATA_DIR)]
    assert series and mrsi.parent.name.split("_")[1] not in series


def test_is_single_voxel_distinguishes_unreadable_from_not_single(tmp_path):
    """None means "could not tell" — which must not be read as "not single voxel".

    That distinction is what stops a corrupt or truncated file from being
    silently adopted as the MRSI acquisition.
    """
    from mrsi_pipeline.svs.pfile import is_single_voxel

    junk = tmp_path / "P00000.7"
    junk.write_bytes(b"not a pfile")
    assert is_single_voxel(junk) is None


# --- per-coil ECC, from the acquired water reference ----------------------

def _coil(points=256, ramp=0.0, phase0=0.0, sw=5000.0):
    """One coil's (water, metabolite) frames sharing a phase trajectory.

    ``ramp`` is a linear phase in radians across the FID -- an eddy current as
    far as the correction is concerned. Both signals carry it, because it is a
    property of the channel and not of the suppression.
    """
    t = np.arange(points)
    traj = np.exp(1j * (phase0 + ramp * t / points))
    water = np.exp(-t / 120.0) * traj
    metab = 0.05 * np.exp(-t / 200.0) * np.exp(2j * np.pi * 0.02 * t) * traj
    # 8 water frames in two groups 180 apart, as the real cycle is
    cycle = np.array([1, 1, -1, -1, 1, 1, -1, -1])[:, None]
    return water[None, :] * cycle, np.repeat(metab[None, :], 4, axis=0)


def test_per_coil_ecc_is_phase_only():
    """It may rotate a channel; it may not reshape it."""
    from mrsi_pipeline.svs.recon import combine_with_water

    pairs = [_coil(ramp=2.0), _coil(ramp=-1.0, phase0=0.7)]
    plain, _, _ = combine_with_water(list(pairs))
    corrected, _, _ = combine_with_water(list(pairs), ecc_per_coil=True)
    # The COMBINATION may change amplitude -- that is the point, the channels
    # add differently. What must not change is any single channel's magnitude,
    # so check one coil on its own.
    one = [_coil(ramp=2.0)]
    a, _, _ = combine_with_water(list(one))
    b, _, _ = combine_with_water(list(one), ecc_per_coil=True)
    assert np.allclose(np.abs(a), np.abs(b))
    assert not np.allclose(a, b), "a channel with a phase ramp must be changed"
    assert plain.shape == corrected.shape


def test_per_coil_ecc_removes_the_trajectory_ONCE():
    """🔑 phi(0) is part of the trajectory, so the t=0 rotation must not also run.

    Correcting the zeroth order twice would leave the channel rotated by
    -phi(0) rather than landing at zero. One coil, so the combination cannot
    hide it: after correction the water reference must be real and positive
    across the whole FID, not merely at t=0.
    """
    from mrsi_pipeline.svs.recon import combine_with_water

    water, metab = _coil(ramp=3.0, phase0=1.1)
    _, w_out, _ = combine_with_water([(water, metab)], ecc_per_coil=True)
    ref = w_out.mean(axis=0)
    keep = np.abs(ref) > 0.01 * np.abs(ref).max()
    assert np.allclose(np.angle(ref[keep]), 0.0, atol=1e-6), (
        "residual phase means the trajectory was removed twice, or not at all")


def test_a_channel_with_a_flat_reference_is_left_alone():
    """No trajectory to remove ⟹ per-coil ECC must be a no-op."""
    from mrsi_pipeline.svs.recon import combine_with_water

    pair = _coil(ramp=0.0, phase0=0.0)
    plain, _, _ = combine_with_water([pair])
    corrected, _, _ = combine_with_water([pair], ecc_per_coil=True)
    assert np.allclose(plain, corrected)


def test_reconstruct_records_whether_reference_ecc_ran():
    """The default is coherent reference-based ECC; the legacy per-frame path and
    no-ECC both leave the reference-ECC flag off. The setting changes every
    number and nothing else would reveal it."""
    from mrsi_pipeline.svs.recon import reconstruct

    pairs = [_coil(ramp=1.5), _coil(ramp=-0.5)]
    r = reconstruct(list(pairs), spectral_width=5000.0, hzppm=127.8, pws=False)
    assert r.ecc_applied and r.ecc_per_coil is True     # coherent reference ECC
    r = reconstruct(list(pairs), spectral_width=5000.0, hzppm=127.8, pws=False,
                    ecc_per_frame=True)
    assert r.ecc_applied and r.ecc_per_coil is False    # legacy per-frame path
    r = reconstruct(list(pairs), spectral_width=5000.0, hzppm=127.8, pws=False,
                    ecc=False)
    assert not r.ecc_applied and r.ecc_per_coil is False



SPF_PFILE = Path.home() / "Desktop/piglet_3t3_5_7_24/P81408.7"
needs_spf = pytest.mark.skipif(not SPF_PFILE.exists(),
                               reason="SPF example not on this machine")


def test_spf_is_recognised_and_ordinary_acquisitions_are_not():
    """🔑 SPF looks like MRSI: the tell is a box smaller than one voxel.

    P81408.7 is 8x8 over a 240 mm FOV -- 30 mm voxels -- with a 7.9 x 9.9 mm
    box, i.e. 0.26 x 0.33 of a voxel. A real MRSI study is the other side of
    1.0 by a wide margin, so the test is nowhere near ambiguous.
    """
    from mrsi_pipeline.svs.pfile import is_spf

    if SPF_PFILE.exists():
        assert is_spf(SPF_PFILE)
    # ⚠️ Both negatives matter, and they fail for DIFFERENT reasons: a true
    # single voxel is 1x1 so there is no "smaller than a voxel" to test, while
    # the MRSI acquisition is phase-encoded with a box many voxels across.
    single = _pfile(9)                       # a real single-voxel series
    if single is not None:
        assert not is_spf(single)
    mrsi = _pfile(5)                         # the 16x16 MRSI acquisition
    if mrsi is not None:
        assert not is_spf(mrsi)


@needs_spf
def test_spf_ecc_must_come_before_the_average():
    """⚠️⚠️ The obvious argument for the opposite order is WRONG.

    A sub-voxel source ought to give flat k-space, making a plain average
    coherent. Measured, it does not: magnitude varies 0.41-1.00 across the 64
    encodes and the phase spreads 247 degrees. Averaging first and correcting
    after CANCELS the signal -- NAA S/N 3 against 76 the right way round.
    """
    import numpy as np
    from mrsi_pipeline.recon.ecc import ecc_phase
    from mrsi_pipeline.recon.pfile_data import iter_coil_kspace, read_layout
    from mrsi_pipeline.svs.recon import reconstruct_spf

    layout = read_layout(SPF_PFILE)
    sw = layout.spectral_width

    def snr(fid):
        spec = np.fft.fftshift(np.fft.fft(fid))
        hz = np.fft.fftshift(np.fft.fftfreq(len(fid), d=1.0 / sw))
        ppm = 4.7 - hz / 127.765093
        peak = np.abs(spec[(ppm >= 1.8) & (ppm <= 2.2)]).max()
        return peak / np.std(np.real(spec[ppm <= 0.0]))

    # the wrong order, built here so the failure mode is pinned, not described
    wrong = None
    for _, kspace in iter_coil_kspace(SPF_PFILE, layout):
        fid = kspace.mean(axis=(0, 1))
        fid = fid * np.exp(-1j * ecc_phase(fid, sw))
        wrong = fid if wrong is None else wrong + fid
    right = reconstruct_spf(SPF_PFILE).fid
    assert snr(right) > 40, snr(right)
    assert snr(right) > 5 * snr(wrong), (snr(right), snr(wrong))


@needs_spf
def test_spf_result_has_no_water_reference():
    """These files carry 64 encodes and no unsuppressed frames.

    So PWS cannot be applied and its diagnostics are ABSENT rather than zero --
    a lineshape ratio of 0.0 would read as a perfect reference.
    """
    import math

    from mrsi_pipeline.svs.recon import reconstruct_spf

    result = reconstruct_spf(SPF_PFILE)
    assert result.n_water == 0 and result.water.size == 0
    assert result.n_average == 64
    assert result.ecc_applied and result.ecc_per_coil
    assert math.isnan(result.lineshape_ratio)
    assert result.residual_after is None


def test_no_csde_water_frames_selects_the_on_water_half():
    """The alternating transmit gives 2-small-2-large water frames; the selector
    keeps the larger (on-water, no chemical-shift-displacement) half, and is
    inert when there is no such split or too few frames."""
    import numpy as np

    from mrsi_pipeline.svs.recon import no_csde_water_frames

    # 4/4 CSDE split (interleaved 2 small, 2 large): keep the 4 large, in order.
    frames = np.ones((8, 16), dtype=np.complex128)
    large = [2, 3, 6, 7]
    frames[large, 0] = 1.15
    kept = no_csde_water_frames(frames)
    assert kept.shape[0] == 4
    assert np.allclose(np.abs(kept[:, 0]), 1.15)

    # Uniform reference: no split -> every frame kept (byte-identical average).
    uniform = np.ones((8, 16), dtype=np.complex128)
    assert no_csde_water_frames(uniform).shape[0] == 8

    # Too few frames to split: kept as-is.
    assert no_csde_water_frames(np.ones((2, 16), dtype=np.complex128)).shape[0] == 2


def test_duplicate_series_are_named_per_acquisition():
    """Two acquisitions of one series get their pass number so they never
    collide; a lone series keeps its plain number; a bare P-file keeps its stem."""
    from pathlib import Path

    from mrsi_pipeline.svs.cli import _base_series, _disambiguate

    found = [
        (3, 1, "3", Path("a/20061_3_1_pfile.7/P13824.7")),   # default
        (3, 2, "3", Path("a/20061_3_2_pfile.7/P14336.7")),   # modified
        (8, 1, "8", Path("a/32599_8_1_pfile.7/P91136.7")),   # lone series
        (0, 0, "P58880", Path("a/P58880.7")),                # bare, non-canonical
    ]
    ids = {p.name: ident for ident, p in _disambiguate(found)}
    assert ids["P13824.7"] == "3_1" and ids["P14336.7"] == "3_2"   # disambiguated
    assert ids["P91136.7"] == "8"                                  # lone stays plain
    assert ids["P58880.7"] == "P58880"                             # bare keeps stem

    # a base series number reaches every acquisition of it; a full id, just one
    assert _base_series("3_1") == 3 and _base_series("3") == 3
    assert _base_series("P58880") == 0


# --- on-scanner averaged single voxel (slaser_cni, no water reference) ------

_ACDC = Path(os.environ.get("MRSI_ACDC_TEST_DATA", "/Users/ralphh/Desktop/MRS_data/ACDC"))


def _acdc(series: int) -> Path | None:
    found = sorted((_ACDC / f"34502_{series}_1_pfile.7").glob("P*.7"))
    return found[0] if found else None


@pytest.mark.skipif(_acdc(26) is None, reason=f"slaser_cni data not under {_ACDC}")
def test_pre_averaged_layout_is_read_from_a_self_consistent_header():
    """2 frames x 32 NEX = user4 64: averaged on the scanner, no water frames."""
    from mrsi_pipeline.svs.pfile import read_svs_layout

    layout = read_svs_layout(_acdc(26))
    assert layout.pre_averaged
    assert (layout.n_water, layout.n_average, layout.n_coils) == (0, 64, 46)
    assert layout.frames_per_coil == 3                     # padding + 2 NEX sums


@pytest.mark.skipif(_acdc(26) is None, reason=f"slaser_cni data not under {_ACDC}")
def test_pre_averaged_reconstruction_puts_naa_above_the_noise():
    from mrsi_pipeline.svs.recon import reconstruct_pfile

    r = reconstruct_pfile(_acdc(26))
    assert r.n_water == 0 and r.water.size == 0 and r.ecc_applied
    spec = np.fft.fftshift(np.fft.fft(r.fid))
    freq = np.fft.fftshift(np.fft.fftfreq(r.points, 1 / r.spectral_width))
    hz = lambda ppm: -(ppm - 4.68) * r.hzppm               # recon convention: f = -(ppm - 4.68) hzppm
    naa = np.abs(spec[np.abs(freq - hz(2.01)) < 4]).max()
    empty = np.abs(spec[(freq > hz(-1.0)) & (freq < hz(-2.0))]).max()   # no metabolites here
    assert naa > 5 * empty


def test_a_misread_split_is_still_refused_when_the_header_disagrees(monkeypatch, tmp_path):
    """Too few frames for user4, but nframes x nex does not add up: refuse."""
    from types import SimpleNamespace

    from mrsi_pipeline.svs import pfile as P

    hdr = SimpleNamespace(rhr_xcsi=1, rhr_ycsi=1, rhr_rdb_hdr_off_data=0,
                          rhr_rh_frame_size=8, rhr_rh_da_yres=3,
                          **{"rhr_rh_dab[0]_start_rcv": 0, "rhr_rh_dab[0]_stop_rcv": 0},
                          rhi_user4=64, rhr_rh_nframes=2, rhi_nex=16)
    monkeypatch.setattr(P, "_read_header", lambda p: hdr)
    f = tmp_path / "P1.7"
    f.write_bytes(b"\0" * (3 * 8 * 8))
    with pytest.raises(ValueError, match="frame split has been misread"):
        P.read_svs_layout(f)
