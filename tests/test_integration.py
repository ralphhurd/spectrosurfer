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
#: Where the recon put this study's fits. Kept separate from DATA_DIR because
#: that is now the real division: the study directory holds the acquisition
#: (P-file, T1, phase map), everything analysable is produced into an out-dir.
OUT_DIR = Path(os.environ.get("MRSI_TEST_OUT",
                             "/Users/ralphh/Desktop/out/manual_testcsi53"))
SCAN_ID = "testcsi53"

def _reference_csv_present() -> bool:
    """Whether this machine holds the reference scan's fits.

    Accepts either the normal ``_r_subcort.csv`` or the legacy ``_fixed`` name,
    in the out-dir or the study directory. ``resolve_csv_path`` *raises* when
    neither holds an LCModel CSV, so calling it bare here turned "no reference
    data" into a collection error — and a study directory holding only a P-file,
    a T1 and a phase map is exactly that case now that the fits are produced
    rather than imported.
    """
    try:
        return resolve_csv_path(DATA_DIR, SCAN_ID, DEFAULT_CSV_SUFFIX, OUT_DIR).exists()
    except (ValueError, OSError):
        return False


pytestmark = pytest.mark.skipif(
    not _reference_csv_present(),
    reason=f"reference scan CSV not found under {DATA_DIR}",
)


@pytest.fixture(scope="module")
def result():
    cfg = PipelineConfig.from_scan_dir(DATA_DIR, SCAN_ID, generated_dir=OUT_DIR)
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
    # Corroboration only: mask 23 sits deep in putamen, so its fraction is near
    # unity. Not pinned exactly — the fraction depends on *which* segmentation
    # produced the lists, and this study now carries locally generated ones
    # (0.992) where it used to carry the other site's (1.000).
    assert result.segmentation.structures["put"].loc[23] > 0.9


def test_isocenter_is_grid_center(result):
    """Cheap QC gate from recon-plan §3.5: isocenter must sit at the grid center.

    🔑 **It is (16,16), and that is geometry rather than convention.**
    ``center_index`` is ``zerofill // 2`` = 16 for a 32x32 grid, and
    ``cell_center(16, 16)`` lands **0.000 mm** from the P-file's prescription
    centre; cell (17,17) is 7.07 mm away, one diagonal voxel.

    ⚠️ This test asserted **17** until 2026-08-15, and passed — because
    ``MRSI_TEST_OUT`` pointed at an output directory from 30 July whose labels
    were written under a different numbering. Current code produces 12..20.
    A test reading a stale artifact validates the artifact, not the code; the
    default now points at a freshly reconstructed output.

    An off-by-one here produces entirely plausible numbers, which is why it is
    checked explicitly rather than inferred from results looking reasonable.
    """
    g = result.grid
    assert (g.col_min + g.col_max) / 2 == pytest.approx(16.0)
    assert (g.row_min + g.row_max) / 2 == pytest.approx(16.0)


def test_caudate_selection_matches_workbook():
    """The gate reproduces the workbook's Caud tab — on the workbook's own input.

    ⚠️ Read against ``received_from_site``, not the study directory. What this
    test validates is the *gate and parser*, and the only list that can be
    compared to the workbook is the one the workbook was built from. The study
    now carries locally generated lists (see ``docs/segmentation-local.md``),
    which legitimately select a slightly different set — checked separately in
    ``test_local_lists_agree_with_site_broadly``.

    The workbook's Caud tab includes sub-voxels with tissue% > 0.1:
    {7, 8, 16, 17, 26}; mask 25 (tissue == 0.1) is excluded by the strict gate.
    """
    from mrsi_pipeline.io.config import Gates
    from mrsi_pipeline.io.segmentation_txt import parse_segmentation_txt

    site = DATA_DIR / "received_from_site" / f"{SCAN_ID}_percentages_caud.txt"
    if not site.exists():
        pytest.skip(f"site-supplied lists not present at {site}")
    caud = parse_segmentation_txt(site)
    got = sorted(caud[in_structure(caud, Gates())].index.tolist())
    assert got == [7, 8, 16, 17, 26]


def test_local_lists_agree_with_site_broadly(result):
    """Locally generated caudate overlaps the site's, without being identical.

    The two segmentations are different pipelines on the same anatomy, so exact
    agreement is not the claim and never was. The claim is that the local list
    *contains* the site's selection — anything else means the structure has
    moved, not merely softened at its edges.
    """
    from mrsi_pipeline.io.config import Gates

    caud = result.segmentation.structures["caud"]
    got = set(caud[in_structure(caud, Gates())].index.tolist())
    assert {7, 8, 16, 17, 26} <= got


def test_outputs_finite_and_plausible(result):
    from mrsi_pipeline.io.config import CORE_METABOLITES

    core = result.results
    # The core set is tolerant: names absent from a given fit are dropped with a
    # warning, so an older export legitimately yields a subset. Pin the three
    # this study has always reported, and that nothing outside the core appears.
    assert {"NAA", "Gln", "Glu"} <= set(result.metabolites) <= set(CORE_METABOLITES)
    means = core["weighted_mean"].dropna()
    assert len(means) > 0

    # ⚠️ Gln is exempt from the lower bound, and this is a finding rather than a
    # loosened assertion. Gln is conditioning-limited, not noise-limited (88 %SD
    # even on the 9x9 sum), so LCModel drives it onto its own non-negativity
    # floor in small or poorly-conditioned ROIs: put reports 0.072 and the
    # single surviving middle3x3 sub-voxel reports exactly 0. Those are LCModel
    # outputs faithfully carried through, so requiring >= 0.1 here would assert
    # that a real behaviour of the fit is a bug in this pipeline.
    well_conditioned = core[core.metabolite != "Gln"]["weighted_mean"].dropna()
    assert well_conditioned.between(0.1, 5.0).all()  # metab/(Cre+PCr) band
    gln = core[core.metabolite == "Gln"]["weighted_mean"].dropna()
    assert gln.between(0.0, 5.0).all()

    naa = core[core.metabolite == "NAA"]["weighted_mean"].dropna()
    assert naa.between(0.3, 2.0).all()
    assert not any(math.isinf(v) for v in core["weighted_mean"].dropna())
