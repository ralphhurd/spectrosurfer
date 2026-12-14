"""The ideal-pulse density-matrix simulator behind the simulated basis entries (2HG).

Checked against facts that do not depend on the GE sequence timing: a singlet lands at
its chemical shift with the LCModel basis-file frequency convention, carries 0.5 per
proton at the echo, and the sLASER echo condition refocuses chemical shift for any
legal (t1, b). Needs FID-A's spinSystems.mat.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "basis_sim"))
from densitymatrix import SPIN_SYSTEMS, simulate_fid, slaser_events  # noqa: E402
from slaser_add_metabolite import e13  # noqa: E402

pytestmark = pytest.mark.skipif(not SPIN_SYSTEMS.exists(), reason="FID-A spin systems not found")

HZ, DW, N = 127.765, 1e-4, 8192


def _peak_ppm(fid):
    spec = np.fft.fft(fid)
    f = np.fft.fftfreq(len(fid), DW)
    ppm = 4.65 - f / HZ
    win = (ppm > 0.5) & (ppm < 4.3)
    return ppm[win][np.argmax(np.abs(spec[win]))]


@pytest.mark.parametrize("t1,b", [(3.75, 7.5), (4.5, 6.0), (2.0, 9.0)])
def test_creatine_singlet_refocused_at_its_shift(t1, b):
    fid = simulate_fid("Cr", slaser_events(30, t1, b), hzppm=HZ, dwell=DW, points=N, lw_hz=2)
    assert _peak_ppm(fid) == pytest.approx(3.027, abs=0.01)
    # FID-A's Cr: CH3 (3H) + CH2 (2H) + the exchangeable NH (6.65 ppm), all singlets,
    # 0.5 per proton fully refocused at the echo (scaleFactor 1), whatever the timing
    assert abs(fid[0]) == pytest.approx(3.0, rel=0.02)


def test_lactate_doublet_at_1p31():
    # a 6.9 Hz doublet about 1.314: its tallest line is one of 1.287 / 1.341
    fid = simulate_fid("Lac", slaser_events(30, 4.5, 6.0), hzppm=HZ, dwell=DW, points=N, lw_hz=2)
    assert _peak_ppm(fid) == pytest.approx(1.314, abs=0.035)


def test_2hg_spin_system_is_present_and_lands_in_glx_region():
    fid = simulate_fid("bHG", slaser_events(30, 4.5, 6.0), hzppm=HZ, dwell=DW, points=N, lw_hz=2)
    assert 1.8 < _peak_ppm(fid) < 2.35


def test_impossible_timing_refused():
    with pytest.raises(ValueError):
        slaser_events(30, 10.0, 8.0)


@pytest.mark.parametrize("x", [0.0, 1.0, -1.0, 12345.678, -0.00042, 9.999996e4])
def test_e13_is_13_wide_and_reads_back(x):
    s = e13(x)
    assert len(s) == 13
    assert float(s) == pytest.approx(x, rel=5e-5, abs=1e-12)  # 5 significant digits
