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
