

# --- sub-voxels that disagree about phase -------------------------------


def test_a_coherent_stack_is_left_bit_for_bit_alone():
    """The property that makes phase alignment safe to apply by default."""
    import numpy as np

    from mrsi_pipeline.lcmodel.regional import align_phase

    rng = np.random.default_rng(0)
    base = rng.normal(size=64) + 1j * rng.normal(size=64)
    stack = np.array([base * 1.0, base * 2.0, base * 0.5])
    out, misalignment = align_phase(stack, np.array([1.0, 1.0, 1.0]))
    assert np.array_equal(out, stack)
    assert misalignment == 0.0


def test_an_inverted_sub_voxel_stops_cancelling_the_others():
    """⚠️ The sum is COMPLEX: 180 deg apart means subtraction, not addition."""
    import numpy as np

    from mrsi_pipeline.lcmodel.regional import align_phase

    rng = np.random.default_rng(1)
    base = rng.normal(size=64) + 1j * rng.normal(size=64)
    stack = np.array([base, base, -base])
    weights = np.array([1.0, 1.0, 1.0])

    naive = np.abs((stack * weights[:, None]).sum(axis=0)).sum()
    aligned, misalignment = align_phase(stack, weights)
    fixed = np.abs((aligned * weights[:, None]).sum(axis=0)).sum()

    assert fixed > 2.9 * naive, "one of three inverted throws away 2/3 of the sum"
    assert misalignment > 0.5


def test_alignment_is_phase_only():
    """It may rotate a sub-voxel; it may never change its magnitude."""
    import numpy as np

    from mrsi_pipeline.lcmodel.regional import align_phase

    rng = np.random.default_rng(2)
    stack = rng.normal(size=(5, 64)) + 1j * rng.normal(size=(5, 64))
    out, _ = align_phase(stack, np.ones(5))
    assert np.allclose(np.abs(out), np.abs(stack))


def test_alignment_is_measured_on_metabolites_not_on_water():
    """⚠️ The trap that made the first version a no-op.

    Residual water is comparable to or larger than the metabolites, and ECC
    leaves it coherent across sub-voxels by construction. A whole-FID inner
    product therefore locks onto water and reports "already aligned" while the
    metabolites are scattered — on testcsi50 series 8 it read 0.000 against a
    true metabolite spread of 0.368.
    """
    import numpy as np

    from mrsi_pipeline.lcmodel.regional import align_phase

    sw, hzppm, points = 5000.0, 127.8, 512
    hz = np.fft.fftshift(np.fft.fftfreq(points, d=1.0 / sw))
    ppm = 4.7 - hz / hzppm

    def make(metab_phase: float) -> np.ndarray:
        spec = np.zeros(points, dtype=complex)
        # water: huge, and the SAME phase in every sub-voxel (post-ECC)
        spec[np.argmin(np.abs(ppm - 4.7))] = 50.0
        # metabolite: small, and the phase differs between sub-voxels
        spec[np.argmin(np.abs(ppm - 2.0))] = 1.0 * np.exp(1j * metab_phase)
        return np.fft.ifft(np.fft.ifftshift(spec))

    stack = np.array([make(0.0), make(np.pi)])   # metabolites 180 deg apart
    weights = np.array([1.0, 1.0])

    _, water_blind = align_phase(stack, weights)                     # no axis
    _, on_metab = align_phase(stack, weights, sw=sw, hzppm=hzppm)    # with axis

    assert water_blind < 0.01, "whole-FID alignment sees only the water"
    assert on_metab > 0.5, "the metabolite band sees the inversion"
