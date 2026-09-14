"""Residual-water measurement: synthetic logic + real-P-file integration.

The synthetic tests run everywhere; the ones on real P-files skip unless the
example study is present (same convention as ``test_svs_recon``).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mrsi_pipeline.residual_water import (
    _frame_water_amp, _label_for, main, measure_mrsi_residual_water,
    measure_svs_residual_water,
)

DATA_DIR = Path(os.environ.get("MRSI_SVS_TEST_DATA",
                               "/Users/ralphh/Desktop/MRS_data/testcsi_test"))


def _pfile(series: int) -> Path | None:
    found = sorted((DATA_DIR / f"32599_{series}_1_pfile.7").glob("P*.7"))
    return found[0] if found else None


def test_frame_water_amp_isolates_the_carrier():
    """The low-pass keeps water (at the carrier) and rejects off-carrier metabolites."""
    sw, n = 5000.0, 512
    t = np.arange(n) / sw
    water = 100.0 * np.ones(n, dtype=complex)            # DC == the carrier
    metab = 40.0 * np.exp(2j * np.pi * 500.0 * t)        # 500 Hz off-carrier
    frames = np.stack([water + metab, water + metab])
    amp = _frame_water_amp(frames, sw, lowpass_hz=40.0)
    assert abs(amp - 100.0) < 3.0                        # water recovered, metab rejected


def test_frame_water_amp_uses_magnitude_so_phase_cycling_cannot_cancel():
    """Two water frames of opposite sign must not average to zero."""
    sw, n = 5000.0, 256
    frames = np.stack([50.0 * np.ones(n, complex), -50.0 * np.ones(n, complex)])
    assert _frame_water_amp(frames, sw, 40.0) == pytest.approx(50.0, abs=1.0)


def test_labels_default_to_default_then_modified():
    assert _label_for(0, None) == "default"
    assert _label_for(1, None) == "modified"
    assert _label_for(0, ["stock", "new"]) == "stock"


@pytest.mark.skipif(_pfile(8) is None, reason=f"SVS example data not under {DATA_DIR}")
def test_svs_residual_water_is_a_small_positive_fraction():
    r = measure_svs_residual_water(_pfile(8))
    assert 0.0 < r.residual_pct < 20.0                   # a plausible Mz/M0
    assert r.residual_amp < r.unsuppressed_amp           # residual below the reference
    assert r.n_water >= 1 and r.n_average > r.n_water


@pytest.mark.skipif(_pfile(5) is None, reason=f"MRSI example data not under {DATA_DIR}")
def test_mrsi_residual_water_is_finite_everywhere_including_low_naa():
    r = measure_mrsi_residual_water(_pfile(5))
    assert r.water_iu.shape == (r.grid.n_rows, r.grid.n_cols)
    assert np.all(r.water_iu > 0) and np.all(np.isfinite(r.water_iu))
    # IU is finite where NAA is weakest; /NAA is larger there (its whole failing).
    lo = r.naa_iu < np.median(r.naa_iu) * 0.5
    if lo.any():
        assert np.all(np.isfinite(r.water_iu[lo]))


@pytest.mark.skipif(_pfile(8) is None, reason=f"SVS example data not under {DATA_DIR}")
def test_cli_svs_compare_runs(capsys):
    rc = main(["svs", str(_pfile(8)), str(_pfile(8)), "--labels", "stock", "mod"])
    out = capsys.readouterr().out
    assert rc == 0 and "delta" in out and "0.00 %-points" in out   # same file -> zero


@pytest.mark.skipif(_pfile(5) is None, reason=f"MRSI example data not under {DATA_DIR}")
def test_cli_mrsi_runs(capsys):
    rc = main(["mrsi", str(_pfile(5))])
    assert rc == 0 and "residual water IU median" in capsys.readouterr().out


def test_csf_fraction_is_the_tissue_remainder_mapped_row_major(tmp_path):
    """CSF = clip(1 - gm - wm - subcort); mask_value 1..N maps row-major to the grid."""
    from mrsi_pipeline.grid.reconcile import GridSpec
    from mrsi_pipeline.residual_water import csf_fraction_grid

    def write(token, vals):
        (tmp_path / f"scan_percentages_{token}.txt").write_text(
            "mask_value tissue%\n" + "\n".join(f"{i + 1} {v:.3f}" for i, v in enumerate(vals)))
    write("gm", [0.5, 0.2, 0.0, 0.9])
    write("wm", [0.1, 0.1, 0.0, 0.6])          # mask 4: gm+wm = 1.5 -> clips to 0
    write("subcort", [0.0, 0.0, 0.0, 0.0])
    grid = GridSpec(col_min=1, col_max=2, row_min=1, row_max=2)   # 2x2, masks 1..4
    csf = csf_fraction_grid(tmp_path, grid)
    assert csf[0, 0] == pytest.approx(0.4)     # mask 1: 1 - 0.6
    assert csf[0, 1] == pytest.approx(0.7)     # mask 2: 1 - 0.3
    assert csf[1, 0] == pytest.approx(1.0)     # mask 3: no tissue -> all CSF
    assert csf[1, 1] == pytest.approx(0.0)     # mask 4: over-1 clips to 0


def test_csf_slope_is_the_within_sequence_regression():
    """slope < 0 when residual water falls with CSF fraction; nan on degenerate input."""
    from mrsi_pipeline.residual_water import csf_slope

    csf = np.array([[0.0, 0.25], [0.5, 1.0]])
    water = 6.0 - 4.0 * csf              # exact slope -4, perfect negative correlation
    slope, r = csf_slope(water, csf)
    assert slope == pytest.approx(-4.0) and r == pytest.approx(-1.0)
    # a constant CSF fraction has no slope to fit
    flat, _ = csf_slope(water, np.full_like(csf, 0.3))
    assert np.isnan(flat)


_SEG = Path("/Users/ralphh/Desktop/out")


@pytest.mark.skipif(_pfile(5) is None or not (_SEG / "testcsi53_percentages_gm.txt").exists(),
                    reason="MRSI P-file or testcsi53 segmentation absent")
def test_cli_mrsi_tissue_split_runs(capsys):
    rc = main(["mrsi", str(_pfile(5)), "--segmentation", str(_SEG)])
    out = capsys.readouterr().out
    assert rc == 0 and "tissue split" in out and "CSF-rich" in out
