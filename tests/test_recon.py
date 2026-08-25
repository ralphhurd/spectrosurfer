"""P-file reconstruction: layout, filter, combination, transforms.

The decisive test is :func:`test_reconstructs_the_matlab_reference_voxel` — the
MATLAB produced ``P88064.7_16_16.out`` from the same P-file we read, so matching
it validates the whole chain at once with no basis or LCModel confound. Tests
needing that file or the P-files skip when they are absent (both hold subject
data and live outside the repo).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mrsi_pipeline.recon.combine import CoilAccumulator, combine_coils, phase_align
from mrsi_pipeline.recon.fermi import apply_fermi, fermi_axis, fermi_weights
from mrsi_pipeline.recon.spatial import (
    image_to_kspace,
    kspace_to_image,
    zerofill_image,
    zerofill_quadrants,
)

PFILE = Path(os.environ.get(
    "MRSI_TEST_PFILE",
    "/Users/ralphh/Desktop/mrsi_data/testcsi_test/32599_5_1_pfile.7/P88064.7",
))
REF_OUT = Path(os.environ.get(
    "MRSI_TEST_RECON_REF",
    Path.home() / "Desktop/local_lcmodel/P88064.7/P88064.7_16_16.out",
))
LEGACY_PFILE = Path(
    "/Users/ralphh/Desktop/mrsi_data/testcsi_legacy/25364_4_1_pfile.7/P60928.7"
)

needs_pfile = pytest.mark.skipif(not PFILE.exists(), reason=f"no P-file: {PFILE}")


# --- Fermi ---------------------------------------------------------------


def test_fermi_legacy_matches_the_matlab_form():
    """The as-written filter divides by kt *outside* the exponential."""
    w = fermi_axis(16, legacy=True)
    # distance 4 == cutoff -> 1/(1+exp(0)/2) = 2/3, not the standard 1/2.
    assert w[16 // 2 + 4] == pytest.approx(1 / (1 + 1 / 2))
    assert w[16 // 2] == pytest.approx(1 / (1 + np.exp(-4) / 2))


def test_fermi_standard_differs_sharply_at_the_edge():
    """Why the bug matters: ~3.4x lower edge weight than intended."""
    legacy = fermi_axis(16, legacy=True)
    standard = fermi_axis(16, legacy=False)
    assert legacy[0] == pytest.approx(0.035, abs=5e-4)
    assert standard[0] == pytest.approx(0.119, abs=5e-4)
    # Sharper transition: flatter centre, harder edge.
    assert legacy[8] > standard[8]
    assert legacy[0] < standard[0]


def test_corrected_fermi_is_the_default():
    """Reproducing the bug must be asked for, not inherited.

    Correcting it gains sub-voxels at no cost (72 % vs 64 % passing the <7 gate
    on testcsi53, identical CRLB/SNR/linewidth), so the corrected form is the
    quiet path and `legacy=True` is the deliberate one.
    """
    assert fermi_axis(16) == pytest.approx(fermi_axis(16, legacy=False))
    assert fermi_axis(16)[0] == pytest.approx(0.119, abs=5e-4)  # not 0.035
    assert fermi_weights((16, 16)) == pytest.approx(
        fermi_weights((16, 16), legacy=False))


def test_matlab_fixed_parameters_are_a_50_percent_diameter():
    """cutoff = matrix/4 is a RADIUS, so the diameter is half the matrix.

    Reading it as a diameter is how this filter came to be written up as an
    aggressive "25 %" one when the lab's own numbers describe a soft, wide
    roll-off. The comparison arm against the MATLAB has to be its real geometry.
    """
    from mrsi_pipeline.recon.fermi import matlab_percentages, sage_parameters

    diameter, transition = matlab_percentages(16)
    assert diameter == pytest.approx(50.0)
    assert transition == pytest.approx(54.93, abs=0.01)

    # Round-trips back to the MATLAB's literals.
    cutoff, kt = sage_parameters(diameter, transition, 16)
    assert (cutoff, kt) == (pytest.approx(4.0), pytest.approx(2.0))

    # The diameter is matrix-independent (cutoff = N/4 scales with N) but the
    # transition is NOT: kt = 2 is a fixed number of *samples*, so as a
    # percentage it goes as 1/N. testcsi25's 14 matrix therefore gets a wider
    # relative roll-off than testcsi53's 16 — the MATLAB never applied one
    # filter, it applied one that drifts with matrix size.
    d14, t14 = matlab_percentages(14)
    assert d14 == pytest.approx(50.0)
    assert t14 == pytest.approx(62.78, abs=0.01)
    assert t14 > transition


def test_the_as_written_form_is_a_fermi_at_other_parameters():
    """1/(1 + e^(f-c)/kt) == 1/(1 + e^((f - (c + ln kt))/1)), exactly.

    So the slip is not an unprincipled curve — it is the wrong filter, and
    naming the parameters it really applies is what lets the two be compared
    honestly instead of one being tuned against the other.
    """
    from mrsi_pipeline.recon.fermi import as_written_equivalent, sage_percentages

    cutoff, kt = 4.0, 2.0
    c_eff, kt_eff = as_written_equivalent(cutoff, kt)
    assert fermi_axis(16, cutoff=cutoff, kt=kt, legacy=True) == pytest.approx(
        fermi_axis(16, cutoff=c_eff, kt=kt_eff, legacy=False), abs=1e-15)

    diameter, transition = sage_percentages(c_eff, kt_eff, 16)
    assert diameter == pytest.approx(58.66, abs=0.01)   # intended 50.0
    assert transition == pytest.approx(27.47, abs=0.01)  # intended 54.93


def test_fermi_weights_are_separable():
    w = fermi_weights((16, 16))
    assert w.shape == (16, 16)
    assert w == pytest.approx(np.outer(fermi_axis(16), fermi_axis(16)))


def test_apply_fermi_scales_without_moving_energy():
    k = np.ones((16, 16, 4), dtype=complex)
    out = apply_fermi(k)
    assert out.shape == k.shape
    assert np.abs(out).max() <= 1.0 + 1e-9  # weights never exceed 1
    with pytest.raises(ValueError, match="nx, ny, t"):
        apply_fermi(np.ones((16, 16)))


# --- coil combination ----------------------------------------------------


def test_phase_align_makes_the_first_point_real_positive():
    rng = np.random.default_rng(0)
    fid = rng.normal(size=(2, 2, 8)) + 1j * rng.normal(size=(2, 2, 8))
    aligned = phase_align(fid)
    assert np.allclose(aligned[..., 0].imag, 0, atol=1e-12)
    assert np.all(aligned[..., 0].real > 0)
    # Only the phase changes.
    assert np.allclose(np.abs(aligned), np.abs(fid))


def test_combination_is_weighted_by_squared_first_point():
    """A strong channel should dominate a weak one, in |s|^2 proportion."""
    strong = np.full((1, 1, 4), 10.0 + 0j)
    weak = np.full((1, 1, 4), 1.0 + 0j)
    combined = combine_coils([strong, weak])
    expected = (100 * 10 + 1 * 1) / (100 + 1)
    assert combined[0, 0, 0].real == pytest.approx(expected)


def test_combination_cancels_a_per_coil_phase_offset():
    """Channels differing only by zero-order phase must add coherently."""
    base = np.full((1, 1, 4), 3.0 + 0j)
    rotated = base * np.exp(1j * 2.0)
    combined = combine_coils([base, rotated])
    assert np.abs(combined[0, 0, 0]) == pytest.approx(3.0)


def test_accumulator_matches_a_single_pass():
    rng = np.random.default_rng(1)
    vols = [rng.normal(size=(3, 3, 5)) + 1j * rng.normal(size=(3, 3, 5))
            for _ in range(4)]
    acc = CoilAccumulator(shape=vols[0].shape, dtype=np.dtype(complex))
    for v in vols:
        acc.add(v)
    assert np.allclose(acc.result(), combine_coils(vols))
    assert acc.n_coils == 4


def test_dead_voxel_stays_zero_rather_than_nan():
    """A voxel with no signal anywhere must not poison the volume with NaN."""
    vol = np.zeros((2, 2, 3), dtype=complex)
    vol[0, 0] = 1.0
    out = combine_coils([vol])
    assert np.isfinite(out).all()
    assert out[1, 1].sum() == 0


def test_accumulator_rejects_mismatched_shapes():
    acc = CoilAccumulator(shape=(2, 2, 3))
    with pytest.raises(ValueError, match="does not match"):
        acc.add(np.zeros((3, 3, 3), dtype=complex))


# --- spatial -------------------------------------------------------------


def test_zerofill_places_quadrants_in_the_corners():
    k = np.arange(16, dtype=complex).reshape(4, 4, 1)
    out = zerofill_quadrants(k, 8)
    assert out.shape == (8, 8, 1)
    assert out[:2, :2, 0] == pytest.approx(k[:2, :2, 0])
    assert out[-2:, -2:, 0] == pytest.approx(k[2:, 2:, 0])
    assert out[-2:, :2, 0] == pytest.approx(k[2:, :2, 0])
    assert out[:2, -2:, 0] == pytest.approx(k[:2, 2:, 0])
    # Everything between the corners is untouched zero.
    assert out[2:6, 2:6, 0] == pytest.approx(0)


def test_zerofill_preserves_total_kspace_energy():
    rng = np.random.default_rng(2)
    k = rng.normal(size=(4, 4, 2)) + 1j * rng.normal(size=(4, 4, 2))
    assert np.abs(zerofill_quadrants(k, 8)).sum() == pytest.approx(np.abs(k).sum())


def test_zerofill_interpolates_without_moving_the_image():
    """Zero-filled sub-voxels must sit on the acquired ones, not between them."""
    rng = np.random.default_rng(3)
    image = rng.normal(size=(4, 4, 3)) + 1j * rng.normal(size=(4, 4, 3))
    doubled = zerofill_image(image, 8)
    # 2x interpolation: even indices reproduce the acquired grid (x4 for the
    # unnormalised inverse transform over 4x the points).
    assert np.allclose(doubled[::2, ::2] * 4, image, atol=1e-9)


def test_zerofill_rejects_shrinking_or_odd_matrices():
    with pytest.raises(ValueError, match="cannot zerofill"):
        zerofill_quadrants(np.zeros((8, 8, 1), dtype=complex), 4)
    with pytest.raises(ValueError, match="must be even"):
        zerofill_quadrants(np.zeros((3, 3, 1), dtype=complex), 8)


def test_image_to_kspace_pairs_with_the_inverse_transform():
    """`image_to_kspace` is a *forward* fft on both axes, not an inverse.

    That looks wrong and is what the MATLAB does — it is precisely why the
    `ifft` after zero-filling lands back in image space. It therefore round-trips
    with `kspace_to_image_inverse`, and *not* with `kspace_to_image` (which
    additionally shifts axis 1).
    """
    from mrsi_pipeline.recon.spatial import kspace_to_image_inverse

    rng = np.random.default_rng(4)
    image = rng.normal(size=(4, 4, 3)) + 1j * rng.normal(size=(4, 4, 3))
    assert np.allclose(kspace_to_image_inverse(image_to_kspace(image)), image,
                       atol=1e-9)


def test_kspace_to_image_moves_k0_to_index_0_before_transforming():
    """🔑 k=0 sits at n/2, so it must reach index 0 before an unshifted FFT.

    Omitting the shift does not move the image — a k-space roll is phase-only —
    it multiplies the image by a LINEAR PHASE RAMP. Measured against SAGE's own
    export: 180 deg per row, 157.5 deg per column. 180 deg between adjacent rows
    is why summing sub-voxels cancelled.

    The OUTPUT ordering stays asymmetric (fftshift on axis 1 only); that is a
    separate, deliberate thing and symmetrising it moves the image (§3.5).
    """
    rng = np.random.default_rng(5)
    k = rng.normal(size=(4, 4, 2)) + 1j * rng.normal(size=(4, 4, 2))
    shifted = np.fft.ifftshift(k, axes=(0, 1))
    both = np.fft.fft(np.fft.fft(shifted, axis=0), axis=1)
    assert np.allclose(kspace_to_image(k), np.fft.fftshift(both, axes=1))
    # magnitudes are untouched by the shift — only phases move
    unshifted = np.fft.fft(np.fft.fft(k, axis=0), axis=1)
    assert np.allclose(np.abs(kspace_to_image(k)),
                       np.abs(np.fft.fftshift(unshifted, axes=1)))
    assert not np.allclose(kspace_to_image(k), np.fft.fftshift(unshifted, axes=1))


# --- against the real P-file --------------------------------------------


@needs_pfile
def test_layout_is_read_from_the_header():
    from mrsi_pipeline.recon.pfile_data import read_layout

    layout = read_layout(PFILE)
    assert layout.n_coils == 32  # from the receiver range, never hardcoded
    assert layout.points == 4096
    assert layout.matrix == (16, 16)
    assert layout.frames_per_coil == 257  # 16^2 + 1 padding frame
    assert layout.expected_size() == PFILE.stat().st_size


@needs_pfile
def test_padding_frame_is_skipped_and_is_not_a_noise_reference():
    """Frame 0 is zeros, so it cannot supply coil noise covariance (§3.10)."""
    from mrsi_pipeline.recon.pfile_data import read_layout

    layout = read_layout(PFILE)
    raw = np.fromfile(PFILE, dtype="<i4", count=layout.points * 2,
                      offset=layout.offset)
    assert not raw.any(), "frame 0 was expected to be all zeros"


@pytest.mark.skipif(not LEGACY_PFILE.exists(), reason="legacy P-file not present")
def test_non_square_study_layout():
    """The 140-FOV study is 14x14 -> 197 frames; the shape must not be assumed."""
    from mrsi_pipeline.recon.pfile_data import read_layout

    layout = read_layout(LEGACY_PFILE)
    assert layout.matrix == (14, 14)
    assert layout.frames_per_coil == 197
    assert layout.n_coils == 32
    assert layout.expected_size() == LEGACY_PFILE.stat().st_size


@pytest.mark.skipif(
    not (PFILE.exists() and REF_OUT.exists()),
    reason="P-file or MATLAB reference output not available",
)
def test_reconstructs_the_matlab_reference_voxel():
    """The hard gate: reproduce the MATLAB's own output for its voxel (16,16).

    Validates the int32 read, the skipped frame, the ky flip, the legacy Fermi,
    the asymmetric fftshift, the coil combination and the quadrant zerofill in
    one shot — with neither basis nor LCModel version involved.

    🔑 **The MATLAB numbers 1-32 and we number 0-31** (RH), so its label M is
    our label M-1: its ``_16_16.out`` is our ``voxel(15, 15)``, and its
    isocenter — 17,17 — is our 16,16. The two agree on which cell is the
    centre; only the names differ. Asking for ``voxel(16, 16)`` here would
    compare the isocenter against the MATLAB's neighbour and fail by one voxel,
    which is exactly the off-by-one this file's indexing carried until
    2026-08-25.
    """
    from mrsi_pipeline.recon.recon import reconstruct

    raw = np.fromfile(REF_OUT, dtype="<f4")
    reference = raw[0::2] + 1j * raw[1::2]

    got = reconstruct(PFILE, fermi=True, fermi_legacy=True).voxel(15, 15)

    assert got.shape == reference.shape
    # The reference is stored as float32, so agreement is to that precision.
    tolerance = 10 * np.abs(reference).max() * np.finfo(np.float32).eps
    # ⚠️ MAGNITUDES still match EXACTLY. The pre-FFT origin shift added in
    # kspace_to_image (k=0 sits at n/2, not 0 -- SAGE's pc_time correction) is
    # phase-only, so nothing about the amplitude moves: measured drift here is
    # 1.6e-07 of the peak, inside float32.
    assert np.abs(np.abs(got) - np.abs(reference)).max() < tolerance
    # ...and the FID is identical once ONE global phase is removed: 1.4e-07.
    # The MATLAB omits that shift, so it carries a linear phase ramp across the
    # grid (180 deg per row, 157.5 deg per column, measured against SAGE's own
    # export). This gate is a single voxel, so the ramp shows up here as one
    # constant -- which is why the phase is divided out rather than asserted.
    z = np.vdot(reference, got)
    assert np.abs(got * np.conj(z / abs(z)) - reference).max() < tolerance


@needs_pfile
def test_recon_output_feeds_the_fit_loop():
    """FIDs come back shaped and ordered the way fit_grid expects."""
    from mrsi_pipeline.lcmodel.study import positions
    from mrsi_pipeline.recon.recon import reconstruct

    result = reconstruct(PFILE, fermi=True)
    grid = result.physical_grid()
    fids = result.fids()

    assert fids.shape == (grid.n_subvoxels, result.layout.points)
    assert (grid.n_cols, grid.n_rows) == result.geometry.analyzed_shape()
    # Raster order, columns inner loop — FID i belongs to positions()[i].
    coords = positions(grid)
    assert np.allclose(fids[0], result.voxel(*coords[0]))
    assert np.allclose(fids[-1], result.voxel(*coords[-1]))


@needs_pfile
def test_voxel_axis_order_matches_the_matlab():
    """Row is the volume's first axis, column its second.

    The MATLAB writes ``csi_3d_2x_fid(row, col, :)`` into ``<col>_<row>.out``
    while *building* k-space as ``fid_4d(kx, ...)``. Getting this backwards
    transposes the whole grid — and because the reference voxel (16,16) is on
    the diagonal, the `.out` gate is invariant to it and cannot catch it. Found
    only by correlating per-voxel FWHM/SNR maps against a reference study.
    """
    from mrsi_pipeline.recon.recon import reconstruct

    result = reconstruct(PFILE, fermi=True)
    # An off-diagonal pair must not be interchangeable.
    a = result.voxel(14, 18)
    b = result.voxel(18, 14)
    assert not np.allclose(a, b), "grid is symmetric — axis order is untestable here"
    # voxel(col, row) indexes volume[row, col] — the labels ARE the array
    # indices, with no -1; see ReconResult.voxel.
    assert np.allclose(a, result.volume[18, 14])
    assert np.allclose(b, result.volume[14, 18])


@needs_pfile
def test_physical_grid_is_centred_on_the_isocenter():
    """The analysed window must sit where the acquisition put it: 12..20.

    Regression guard. Using the CSV's *label* centre (17) as a physical index
    shifts the window one voxel diagonally and produces plausible numbers for
    the wrong voxels — see label_grid's docstring.
    """
    from mrsi_pipeline.recon.recon import reconstruct

    result = reconstruct(PFILE, fermi=True)
    physical = result.physical_grid()
    assert result.geometry.center_index == 16
    assert (physical.col_min, physical.col_max) == (12, 20)
    assert (physical.row_min, physical.row_max) == (12, 20)
    # The first analysed FID is the physical corner, not the labelled one.
    assert np.allclose(result.fids()[0], result.voxel(12, 12))


@needs_pfile
def test_label_grid_relabels_without_moving_voxels():
    """testcsi53's CSV reads 13..21 for the physical voxels at 12..20."""
    from mrsi_pipeline.recon.recon import reconstruct

    result = reconstruct(PFILE, fermi=True)
    labels = result.label_grid(center=17)
    assert (labels.col_min, labels.col_max) == (13, 21)
    # Same shape and same count as the physical grid — only the names differ.
    assert labels.n_subvoxels == result.physical_grid().n_subvoxels
    assert (labels.n_cols, labels.n_rows) == (
        result.physical_grid().n_cols, result.physical_grid().n_rows)
    # Default is no relabelling at all.
    assert result.label_grid() == result.physical_grid()


def test_press_mask_is_centred_on_n_over_2_not_the_array_midpoint():
    """🔑 k=0 is sampled and an even phase-encode count is asymmetric about it.

    So the samples run -n/2 .. n/2-1 and the DFT puts isocenter at index n/2,
    NOT at the array midpoint (n-1)/2. Centring on the midpoint put the mask
    half a voxel low on both axes.

    Measured against a sub-voxel PRESS box at isocenter (piglet P58880.7, 8x8):
    the point source lands at acquired index (4,4) = n/2.
    """
    import types
    from mrsi_pipeline.recon.qc import press_mask

    # A box 4 voxels across on a 16 grid: rows/cols 6..9 if centred at 7.5,
    # 6..10 if centred at 8.0 (the half-voxel is the whole point).
    geom = types.SimpleNamespace(fov=(160.0, 160.0), press_size=(40.0, 40.0, 10.0))
    mask = press_mask(geom, (16, 16))
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    centre_r = (rows[0] + rows[-1]) / 2.0
    centre_c = (cols[0] + cols[-1]) / 2.0
    assert centre_r == 8.0, f"mask rows {rows} centre {centre_r}, expected 8.0"
    assert centre_c == 8.0, f"mask cols {cols} centre {centre_c}, expected 8.0"
