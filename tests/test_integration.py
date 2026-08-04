"""End-to-end integration test on a real scan.

Skipped unless the reference scan is present (no data is committed). Point at a
scan directory with ``MRSI_TEST_DATA`` or rely on the default dev path.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from mrsi_pipeline.analysis.gates import in_structure
from mrsi_pipeline.io.config import DEFAULT_CSV_SUFFIX, PipelineConfig, resolve_csv_path
from mrsi_pipeline.pipeline import run_pipeline

DATA_DIR = Path(os.environ.get("MRSI_TEST_DATA", "/Users/ralphh/Desktop/mrsi_data/testcsi_test"))
SCAN_ID = "testcsi53"

def _reference_csv_present() -> bool:
    """Whether this machine holds the reference scan's imported CSV.

    Accepts either the normal ``_r_subcort.csv`` or the legacy ``_fixed`` name.
    ``resolve_csv_path`` *raises* when a directory holds no LCModel CSV, so
    calling it bare here turned "no reference data" into a collection error —
    and a study directory holding only a P-file, a T1 and a phase map is
    exactly that case now that the fits are produced rather than imported.
    """
    try:
        return resolve_csv_path(DATA_DIR, SCAN_ID, DEFAULT_CSV_SUFFIX).exists()
    except (ValueError, OSError):
        return False


pytestmark = pytest.mark.skipif(
    not _reference_csv_present(),
    reason=f"reference scan CSV not found under {DATA_DIR}",
)


@pytest.fixture(scope="module")
def result():
    cfg = PipelineConfig.from_scan_dir(DATA_DIR, SCAN_ID)
    return run_pipeline(cfg)


def test_grid_is_9x9(result):
    assert (result.grid.n_cols, result.grid.n_rows, result.grid.n_subvoxels) == (9, 9, 81)


def test_mask_value_join_direction(result):
    """Columns are the inner loop — asserted *relative* to the grid origin.

    The absolute Col/Row labels are a recon convention, not a pipeline invariant:
    the 2026-07-24 re-export moved this study's isocenter from (16,16) to (17,17)
    and shifted every label by +1. `derive_grid` is offset-invariant, so
    mask_value and every result were unchanged — but an assertion pinned to
    absolute labels broke. Pin the raster order instead, which is the real
    contract, and check the isocenter separately (below).
    """
    g = result.grid
    row = result.long[(result.long.mask_value == 23) & (result.long.metabolite == "NAA")].iloc[0]
    # mask 23 on a 9-wide grid = row offset 2, col offset 4 (columns inner loop).
    assert (int(row.Col) - g.col_min, int(row.Row) - g.row_min) == (4, 2)
    assert g.mask_value(int(row.Col), int(row.Row)) == 23
    assert result.segmentation.structures["put"].loc[23] == pytest.approx(1.0)


def test_isocenter_is_grid_center(result):
    """Cheap QC gate from recon-plan §3.5: isocenter must sit at the grid center.

    Currently (17,17) for this study after the recon-numbering fix. This is the
    assertion that catches an upstream regression — an off-by-one here produces
    entirely plausible numbers, so it must be checked explicitly rather than
    inferred from results looking reasonable.
    """
    g = result.grid
    assert (g.col_min + g.col_max) / 2 == pytest.approx(17.0)
    assert (g.row_min + g.row_max) / 2 == pytest.approx(17.0)


def test_caudate_selection_matches_workbook(result):
    # The workbook's Caud tab includes sub-voxels with tissue% > 0.1:
    # {7, 8, 16, 17, 26}; mask 25 (tissue == 0.1) is excluded by the strict gate.
    from mrsi_pipeline.io.config import Gates

    caud = result.segmentation.structures["caud"]
    got = sorted(caud[in_structure(caud, Gates())].index.tolist())
    assert got == [7, 8, 16, 17, 26]


def test_outputs_finite_and_plausible(result):
    core = result.results
    assert set(result.metabolites) == {"NAA", "Gln", "Glu", "Glu+Gln"}
    means = core["weighted_mean"].dropna()
    assert len(means) > 0
    assert means.between(0.1, 5.0).all()  # metab/(Cre+PCr) physiological band
    naa = core[core.metabolite == "NAA"]["weighted_mean"].dropna()
    assert naa.between(0.3, 2.0).all()
    assert not any(math.isinf(v) for v in core["weighted_mean"].dropna())
