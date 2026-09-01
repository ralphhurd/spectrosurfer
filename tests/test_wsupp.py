"""Tests for the water-suppression design tool (``mrsi-wsupp``).

These pin the physics (steady-state recovery, the CSF-vs-parenchyma separation
that is the whole point) and smoke-test the CLI. The optimizer is exercised on
CHESS only -- it is 3-dimensional and fast; VAPOR is 8-D and slow, and its stock
pattern is T1-flat by design anyway.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.wsupp import (
    SCHEMES,
    T1_3T,
    residual_curve,
    steady_state_read,
    worst_case_stats,
)
from mrsi_pipeline.wsupp.cli import main as cli_main
from mrsi_pipeline.wsupp.design import optimize_tip_angles
from mrsi_pipeline.wsupp.model import DEG

CHESS = SCHEMES["CHESS"]
# the recommended soft-null CHESS design at TR 2000
SOFT_TIPS = np.array([100.3, 71.7, 122.6])


def test_steady_state_converges():
    """m_R is stable well before the default iteration count (geometric)."""
    tips = np.full(3, 90.0) * DEG
    ref = steady_state_read(tips, CHESS, 4000.0, 1.0, 2000.0, n_iter=400)
    short = steady_state_read(tips, CHESS, 4000.0, 1.0, 2000.0, n_iter=40)
    assert abs(ref - short) < 1e-4


def test_residual_is_a_fraction():
    """0 <= m_R <= 1 for a plausible design across the tissue T1 range."""
    tips = SOFT_TIPS * DEG
    y = residual_curve(tips, CHESS, np.linspace(400, 5000, 30), 1.0, 2000.0)
    assert np.all(y >= -0.05) and np.all(y <= 1.0)


def test_longer_t1_gives_less_recovery_at_fixed_flips():
    """With fixed uniform flips, residual is monotone decreasing in T1: CSF < GM/WM.

    This is the mechanism the design exploits -- CSF's long T1 leaves it low.
    """
    tips = np.full(3, 90.0) * DEG
    gm = steady_state_read(tips, CHESS, T1_3T["GM"].t1_c, 1.0, 2000.0)
    csf = steady_state_read(tips, CHESS, T1_3T["CSF"].t1_c, 1.0, 2000.0)
    assert csf < gm


def test_soft_design_keeps_parenchyma_and_nulls_csf():
    """The recommended CHESS soft-null design meets its worst-case targets."""
    stats = worst_case_stats(SOFT_TIPS, CHESS, 2000.0)
    # GM/WM residual sits in the usable 2-5% band, all positive (consistent phase)
    assert 1.9 <= stats["GM"].lo and stats["GM"].hi <= 5.05
    assert 1.9 <= stats["WM"].lo and stats["WM"].hi <= 5.05
    # CSF is suppressed well below parenchyma
    assert stats["CSF"].abs_max < stats["GM"].lo
    assert stats["CSF"].abs_max < 2.0


@pytest.mark.slow
def test_optimizer_finds_in_band_solution():
    """A fresh soft optimization lands GM/WM in band with CSF below them."""
    res = optimize_tip_angles(CHESS, 2000.0, "soft", maxiter=120, popsize=20, seed=3)
    stats = worst_case_stats(res.tips_deg, CHESS, 2000.0)
    assert 1.8 <= stats["GM"].lo and stats["GM"].hi <= 5.1
    assert stats["CSF"].abs_max < stats["GM"].lo


def test_cli_evaluate(capsys):
    rc = cli_main(["evaluate", "--scheme", "CHESS", "--tr", "2000",
                   "--tips", "100.3,71.7,122.6"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "CHESS" in out and "CSF" in out


def test_cli_evaluate_wrong_pulse_count(capsys):
    rc = cli_main(["evaluate", "--scheme", "CHESS", "--tr", "2000",
                   "--tips", "90,90"])
    assert rc == 2
    assert "3 pulses" in capsys.readouterr().err


def test_cli_t1_override_changes_result(capsys):
    cli_main(["evaluate", "--scheme", "CHESS", "--tr", "2000",
              "--tips", "100.3,71.7,122.6"])
    base = capsys.readouterr().out
    cli_main(["evaluate", "--scheme", "CHESS", "--tr", "2000",
              "--tips", "100.3,71.7,122.6", "--t1", "CSF:4300:4000:4600"])
    changed = capsys.readouterr().out
    assert base != changed


def test_cli_plot_writes_png(tmp_path):
    out = tmp_path / "chess.png"
    rc = cli_main(["plot", "--scheme", "CHESS", "--tr", "2000",
                   "--tips", "100.3,71.7,122.6", "--out", str(out)])
    assert rc == 0 and out.exists() and out.stat().st_size > 0


def test_cli_plot_compare_tips(tmp_path):
    out = tmp_path / "chess_cmp.png"
    rc = cli_main(["plot", "--scheme", "CHESS", "--tr", "2000",
                   "--tips", "100.3,71.7,122.6", "--compare-tips", "105,80,145",
                   "--out", str(out)])
    assert rc == 0 and out.exists() and out.stat().st_size > 0


def test_cli_plot_compare_tips_wrong_count(tmp_path, capsys):
    rc = cli_main(["plot", "--scheme", "CHESS", "--tr", "2000",
                   "--tips", "100.3,71.7,122.6", "--compare-tips", "105,80",
                   "--out", str(tmp_path / "x.png")])
    assert rc == 2 and "3 pulses" in capsys.readouterr().err


def test_offresonance_df0_matches_onres():
    """df=0 must reproduce the on-resonance model exactly, for any pulse_ms."""
    tips = SOFT_TIPS * DEG
    on = steady_state_read(tips, CHESS, 1350.0, 1.0, 2000.0)
    off0a = steady_state_read(tips, CHESS, 1350.0, 1.0, 2000.0, df_hz=0.0, pulse_ms=25.0)
    off0b = steady_state_read(tips, CHESS, 1350.0, 1.0, 2000.0, df_hz=0.0, pulse_ms=40.0)
    assert abs(on - off0a) < 1e-12 and abs(on - off0b) < 1e-12


def test_offresonance_changes_residual():
    """A nonzero Δf changes the residual (water drifts toward the pulse stop-band)."""
    tips = np.array([60, 60, 106.7, 60, 95.1, 60, 106.7, 106.7]) * DEG
    on = steady_state_read(tips, SCHEMES["VAPOR"], 4000.0, 1.0, 2000.0, df_hz=0.0)
    off = steady_state_read(tips, SCHEMES["VAPOR"], 4000.0, 1.0, 2000.0, df_hz=25.0, pulse_ms=25.0)
    assert abs(off - on) > 0.005


def test_cli_map_writes_png(tmp_path):
    out = tmp_path / "chess_map.png"
    rc = cli_main(["map", "--scheme", "CHESS", "--tr", "2000",
                   "--tips", "105,80,145", "--t1-ms", "1350", "--out", str(out)])
    assert rc == 0 and out.exists() and out.stat().st_size > 0


def test_cli_map_wrong_pulse_count(tmp_path, capsys):
    rc = cli_main(["map", "--scheme", "VAPOR", "--tr", "2000",
                   "--tips", "60,60,106.7", "--out", str(tmp_path / "x.png")])
    assert rc == 2 and "8 pulses" in capsys.readouterr().err


def test_cli_plot_compare_tr(tmp_path):
    out = tmp_path / "vapor_tr.png"
    rc = cli_main(["plot", "--scheme", "VAPOR", "--tr", "2000", "--compare-tr", "5000",
                   "--tips", "60,60,106.7,60,95.1,60,106.7,106.7", "--out", str(out)])
    assert rc == 0 and out.exists() and out.stat().st_size > 0


def test_vapor_tr_independent_chess_not():
    """VAPOR's multi-pulse train makes its residual ~TR-independent; CHESS retains
    TR memory (CSF residual rises appreciably with TR)."""
    v = np.array([60, 60, 106.7, 60, 95.1, 60, 106.7, 106.7]) * DEG
    c = np.array([100.3, 71.7, 122.6]) * DEG
    from mrsi_pipeline.wsupp import SCHEMES
    csf = T1_3T["CSF"].t1_c
    v2 = steady_state_read(v, SCHEMES["VAPOR"], csf, 1.0, 2000.0)
    v5 = steady_state_read(v, SCHEMES["VAPOR"], csf, 1.0, 5000.0)
    c2 = steady_state_read(c, SCHEMES["CHESS"], csf, 1.0, 2000.0)
    c5 = steady_state_read(c, SCHEMES["CHESS"], csf, 1.0, 5000.0)
    assert abs(v5 - v2) < 0.01          # VAPOR CSF residual barely moves with TR
    assert (c5 - c2) > 0.005            # CHESS CSF residual rises with TR
