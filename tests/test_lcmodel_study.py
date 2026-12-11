"""The per-sub-voxel fitting loop.

Most of these stub out the LCModel invocation: the binary is exercised elsewhere,
and what matters here is the pairing between FIDs and grid positions. That
pairing has no numerical symptom when it is wrong — every metabolite simply
lands on the wrong anatomy — so it is checked directly.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mrsi_pipeline.grid.reconcile import GridSpec, derive_grid
from mrsi_pipeline.io.lcmodel_csv import parse_lcmodel_csv
from mrsi_pipeline.lcmodel import study as study_mod
from mrsi_pipeline.lcmodel.control import LCModelControl
from mrsi_pipeline.lcmodel.runner import default_binary
from mrsi_pipeline.lcmodel.study import (
    centered_grid,
    fit_grid,
    fit_study,
    positions,
    summarize,
)

BENCH = Path(
    os.environ.get("MRSI_TEST_BENCH", Path.home() / "Desktop/local_lcmodel/bench")
)
BASIS = Path(
    os.environ.get(
        "MRSI_TEST_BASIS",
        Path.home()
        / "Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22.basis",
    )
)


@pytest.fixture
def stub_lcmodel(monkeypatch):
    """Write plausible .csv/.tab outputs instead of running LCModel.

    The fake encodes the FID's first sample into the concentration, so a test can
    prove which FID reached which grid position.
    """
    def fake_run(control, *, binary=None, timeout=None, keep_scratch=False):
        from mrsi_pipeline.lcmodel.raw import read_raw

        fid, _ = read_raw(control.raw)
        marker = float(fid[0].real)
        control.csv.write_text(
            "Row, Col, NAA, NAA %SD, NAA/Cre+PCr\n"
            f"  1,  1, {marker:.4f},  5, {marker:.4f}\n"
        )
        control.tab.write_text(
            " LCModel (Version 6.3-1N)\n title\n\n"
            "$$CONC 2 lines\n"
            "    Conc.  %SD /Cre+PC  Metabolite\n"
            f" {marker:.4E}   5%   1.000 NAA\n"
            "$$MISC 1 lines\n"
            "  FWHM = 0.050 ppm    S/N =  20\n"
        )
        if control.ps is not None:
            control.ps.write_text("%!PS\n")
        return None

    monkeypatch.setattr(study_mod, "run_control", fake_run)


def _fids(n: int, points: int = 8) -> np.ndarray:
    """FID i is identifiable by its first real sample == i."""
    fids = np.zeros((n, points), dtype=complex)
    for i in range(n):
        fids[i] = complex(i, 0)
    return fids


def _template(tmp_path: Path) -> LCModelControl:
    return LCModelControl(basis=tmp_path / "b.basis", raw=tmp_path / "x.RAW",
                          title="template")


# --- ordering ------------------------------------------------------------


def test_positions_are_columns_inner_loop():
    grid = GridSpec(col_min=13, col_max=15, row_min=20, row_max=21)
    assert positions(grid) == [
        (13, 20), (14, 20), (15, 20),
        (13, 21), (14, 21), (15, 21),
    ]


def test_centered_grid_matches_the_export_labelling():
    # 2026-07-24 re-export: 9x9 centred on 17 -> 13..21.
    grid = centered_grid(9, 9, center=17)
    assert (grid.col_min, grid.col_max) == (13, 21)
    assert (grid.row_min, grid.row_max) == (13, 21)
    # The pre-fix labelling centred on 16 -> 12..20, same voxels.
    assert centered_grid(9, 9, center=16).col_min == 12
    # 9x11 legacy: 9 columns, 11 rows.
    legacy = centered_grid(9, 11, center=17)
    assert (legacy.n_cols, legacy.n_rows) == (9, 11)
    assert (legacy.row_min, legacy.row_max) == (12, 22)


def test_centered_grid_rejects_even_dimensions():
    with pytest.raises(ValueError, match="odd"):
        centered_grid(8, 9, center=17)


def test_fid_count_must_match_the_grid(tmp_path):
    with pytest.raises(ValueError, match="refusing to guess"):
        fit_grid(_fids(80), centered_grid(9, 9, 17), _template(tmp_path), tmp_path)


def test_each_fid_lands_on_its_own_grid_position(tmp_path, stub_lcmodel):
    """The load-bearing check: FID i must reach positions()[i].

    A mis-pairing puts every metabolite on the wrong anatomy while every number
    stays plausible, so nothing downstream would catch it.
    """
    grid = GridSpec(col_min=13, col_max=15, row_min=20, row_max=21)
    fits = fit_grid(_fids(6), grid, _template(tmp_path), tmp_path, scan_id="s")

    by_position = {(f.col, f.row): float(f.values[0]) for f in fits}
    for index, (col, row) in enumerate(positions(grid)):
        assert by_position[(col, row)] == pytest.approx(index), (col, row)


# --- the loop ------------------------------------------------------------


def test_fit_grid_writes_reusable_intermediates(tmp_path, stub_lcmodel):
    grid = GridSpec(col_min=13, col_max=14, row_min=13, row_max=13)
    fit_grid(_fids(2), grid, _template(tmp_path), tmp_path, scan_id="testcsi53")

    fits_dir = tmp_path / "testcsi53_fits"
    for stem in ("testcsi53_c13_r13", "testcsi53_c14_r13"):
        # .RAW re-runs a fit without repeating the recon; .CONTROL records how.
        assert (fits_dir / f"{stem}.RAW").exists()
        assert (fits_dir / f"{stem}.CONTROL").exists()
        assert (fits_dir / f"{stem}.tab").exists()


def test_reuse_existing_skips_completed_voxels(tmp_path, stub_lcmodel):
    grid = GridSpec(col_min=13, col_max=14, row_min=13, row_max=13)
    kw = dict(scan_id="s", template=_template(tmp_path))
    fit_grid(_fids(2), grid, kw["template"], tmp_path, scan_id="s")

    seen: list = []
    fit_grid(_fids(2), grid, kw["template"], tmp_path, scan_id="s",
             reuse_existing=True, progress=seen.append)
    assert all(p.reused for p in seen)

    seen.clear()
    fit_grid(_fids(2), grid, kw["template"], tmp_path, scan_id="s",
             reuse_existing=False, progress=seen.append)
    assert not any(p.reused for p in seen)


def test_workers_do_not_change_the_result(tmp_path, stub_lcmodel):
    """Concurrency must not perturb which FID lands where."""
    grid = centered_grid(3, 3, center=17)
    serial = fit_grid(_fids(9), grid, _template(tmp_path), tmp_path / "a",
                      scan_id="s", workers=1)
    parallel = fit_grid(_fids(9), grid, _template(tmp_path), tmp_path / "b",
                        scan_id="s", workers=4)
    key = lambda fits: sorted((f.col, f.row, f.values[0]) for f in fits)
    assert key(serial) == key(parallel)


def test_fit_study_writes_a_discoverable_csv(tmp_path, stub_lcmodel):
    """Default name is what resolve_csv_path already finds in a study folder."""
    grid = centered_grid(3, 3, center=17)
    out = fit_study(_fids(9), grid, _template(tmp_path), tmp_path,
                    scan_id="testcsi53")
    assert out.name == "testcsi53_r_subcort.csv"

    table = parse_lcmodel_csv(out)
    assert derive_grid(table.coords).n_subvoxels == 9
    assert table.extra_names == ["fwhm_ppm", "snr"]


def test_summarize_reports_ranges(tmp_path, stub_lcmodel):
    grid = centered_grid(3, 3, center=17)
    fits = fit_grid(_fids(9), grid, _template(tmp_path), tmp_path, scan_id="s")
    text = summarize(fits)
    assert "9 sub-voxels" in text and "FWHM" in text and "S/N" in text


# --- against the real binary --------------------------------------------


@pytest.mark.skipif(
    not (default_binary().exists() and BASIS.exists()
         and (BENCH / "bench_base.RAW").exists()),
    reason="LCModel binary or reference files not available",
)
def test_real_fit_of_a_small_grid(tmp_path):
    """End-to-end on the real binary, kept to 2 sub-voxels for speed."""
    from mrsi_pipeline.lcmodel.raw import read_raw

    fid, _ = read_raw(BENCH / "bench_base.RAW")
    grid = GridSpec(col_min=13, col_max=14, row_min=13, row_max=13)
    # The pinned FWHM comes from a fit with the metabolite priors on (off by default
    # since 0.11.7; off reads 0.048) -- this tests the driver, not that default.
    template = LCModelControl(basis=BASIS, raw=tmp_path / "x", title="t", ratio_priors=True)

    out = fit_study(np.array([fid, fid]), grid, template, tmp_path,
                    scan_id="real", workers=2)
    table = parse_lcmodel_csv(out)
    assert table.n_subvoxels == 2
    # Same FID twice -> identical fits, and the known reference values.
    assert table.extras["fwhm_ppm"].tolist() == pytest.approx([0.053, 0.053])
    assert table.extras["snr"].tolist() == pytest.approx([19.0, 19.0])


# --- a voxel LCModel refuses to fit --------------------------------------


#: The $$DIAG block from testcsi30_c12_r21, the corner sub-voxel that made a
#: 99-voxel study abort. Reproduced verbatim: TWOREG is FATAL there while it is
#: only "info" in 37 other cells of the same study, so the severity — not the
#: presence of the code — is what distinguishes a failure.
FATAL_TAB = (
    " LCModel (Version 6.3-1N)\n testcsi30 col=12 row=21\n\n"
    "$$DIAG  4 lines in following diagnostic table:\n"
    "   1 warning   MYBASI  8\n"
    "   1 info      RFALSI  5\n"
    "   1 warning   RFALSI  9\n"
    "   1 FATAL     TWOREG  4\n"
)


def test_a_fatal_voxel_is_reported_not_raised(tmp_path):
    """LCModel's FATAL raises NoConcentrations, carrying its diagnostic."""
    from mrsi_pipeline.lcmodel.tab import NoConcentrations, parse_tab

    tab = tmp_path / "testcsi30_c12_r21.tab"
    tab.write_text(FATAL_TAB)
    with pytest.raises(NoConcentrations) as caught:
        parse_tab(tab)
    assert "TWOREG" in str(caught.value)
    assert caught.value.diagnostics == ["1 FATAL TWOREG 4"]


def test_a_malformed_tab_is_still_a_hard_error(tmp_path):
    """Only an abandoned fit is demoted; a format change must still raise.

    The two used to be the same bare ValueError. Distinguishing them is the
    whole point: one sub-voxel to skip, versus the parser reading a file it no
    longer understands.
    """
    from mrsi_pipeline.lcmodel.tab import NoConcentrations, parse_tab

    tab = tmp_path / "broken.tab"
    tab.write_text(" LCModel\n t\n\n$$CONC 2 lines\n"
                   "    Conc.  %SD /Cre+PC  Metabolite\n nonsense row\n")
    with pytest.raises(ValueError) as caught:
        parse_tab(tab)
    assert not isinstance(caught.value, NoConcentrations)


def test_one_fatal_voxel_does_not_lose_the_others(tmp_path, monkeypatch):
    """98 good fits survive one bad one, and the bad one is reported."""
    from mrsi_pipeline.lcmodel.study import FailedFit

    real = study_mod.run_control

    def fake_run(control, *, binary=None, timeout=None, keep_scratch=False):
        from mrsi_pipeline.lcmodel.raw import read_raw

        fid, _ = read_raw(control.raw)
        if float(fid[0].real) == 1.0:          # one designated bad sub-voxel
            control.tab.write_text(FATAL_TAB)
            control.csv.write_text("")
            return None
        control.csv.write_text(
            "Row, Col, NAA, NAA %SD, NAA/Cre+PCr\n  1,  1, 1.0,  5, 1.0\n")
        control.tab.write_text(
            " LCModel (Version 6.3-1N)\n t\n\n$$CONC 2 lines\n"
            "    Conc.  %SD /Cre+PC  Metabolite\n"
            " 1.0000E+00   5%   1.000 NAA\n"
            "$$MISC 1 lines\n  FWHM = 0.050 ppm    S/N =  20\n")
        return None

    monkeypatch.setattr(study_mod, "run_control", fake_run)
    grid = GridSpec(col_min=1, col_max=3, row_min=1, row_max=1)
    failures: list[FailedFit] = []
    fits = fit_grid(_fids(3), grid, _template(tmp_path), tmp_path,
                    scan_id="s", failures=failures)

    assert [(f.col, f.row) for f in failures] == [(2, 1)]
    assert "TWOREG" in failures[0].reason

    # The RECTANGLE IS INTACT: the bad voxel is present and blank, not absent.
    # A hole here would make derive_grid refuse the study, and worse, any code
    # pairing rows with anatomy by position would silently shift.
    assert len(fits) == 3
    bad = next(f for f in fits if (f.col, f.row) == (2, 1))
    assert bad.failed and not any(v for v in bad.values or [""])
    assert all(not f.failed for f in fits if (f.col, f.row) != (2, 1))
    assert real is not None


def test_a_failed_voxel_writes_a_blank_row(tmp_path):
    """It reaches the CSV as blanks under the study header, keeping the shape."""
    import csv as _csv

    from mrsi_pipeline.lcmodel.assemble import VoxelFit, write_assembled_csv

    good = VoxelFit(col=1, row=1,
                    columns=["NAA", "NAA %SD", "NAA/Cre+PCr"],
                    values=["1.0", "5", "1.0"], fwhm_ppm=0.05, snr=20.0)
    fits = [good, VoxelFit.unfitted(2, 1)]
    path = write_assembled_csv(fits, tmp_path / "s.csv")
    rows = list(_csv.reader(path.open()))

    assert rows[0][2:5] == ["NAA", "NAA %SD", "NAA/Cre+PCr"]
    assert len(rows) == 3, "both sub-voxels must have a row"
    blank = rows[2]
    assert blank[:2] == ["2", "1"]
    assert all(cell == "" for cell in blank[2:]), \
        "values, FWHM and S/N all blank -- the gates are what exclude it"
