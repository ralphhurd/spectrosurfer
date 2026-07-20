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

# Accept either the normal _r_subcort.csv or the legacy _fixed name.
pytestmark = pytest.mark.skipif(
    not resolve_csv_path(DATA_DIR, SCAN_ID, DEFAULT_CSV_SUFFIX).exists(),
    reason=f"reference scan not found under {DATA_DIR}",
)


@pytest.fixture(scope="module")
def result():
    cfg = PipelineConfig.from_scan_dir(DATA_DIR, SCAN_ID)
    return run_pipeline(cfg)


def test_grid_is_9x9(result):
    assert (result.grid.n_cols, result.grid.n_rows, result.grid.n_subvoxels) == (9, 9, 81)


def test_mask_value_join_direction(result):
    # Columns are the inner loop: mask 23 <-> (Col 16, Row 14), putamen tissue 1.0.
    row = result.long[(result.long.mask_value == 23) & (result.long.metabolite == "NAA")].iloc[0]
    assert (int(row.Col), int(row.Row)) == (16, 14)
    assert result.segmentation.structures["put"].loc[23] == pytest.approx(1.0)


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
