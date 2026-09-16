"""Average-then-fit: one spectrum per anatomical region."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mrsi_pipeline.io.config import Gates
from mrsi_pipeline.lcmodel.regional import combine_regions, summary_frame
from mrsi_pipeline.segmentation.structures import Segmentation


def _seg(**structures) -> Segmentation:
    out = {}
    for name, values in structures.items():
        s = pd.Series(values)
        s.index.name = "mask_value"
        out[name] = s
    return Segmentation(structures=out, gm_fraction=None)


def _fids(n=4, points=8):
    """FID i is identifiable: every sample equals i."""
    return np.array([np.full(points, float(i), dtype=complex) for i in range(1, n + 1)])


def test_combination_is_tissue_weighted():
    seg = _seg(put={1: 1.0, 2: 0.5})
    got = combine_regions(_fids(), seg, Gates())[0]
    # (1*1.0 + 2*0.5) / 1.5
    assert got.fid[0].real == pytest.approx(2.0 / 1.5)
    assert got.n_voxels == 2
    assert got.effective_voxels == pytest.approx(1.5)


def test_tissue_threshold_excludes_without_recording_a_reason():
    """Below the tissue threshold is 'not in the structure', not a quality failure."""
    seg = _seg(put={1: 1.0, 2: 0.05})
    got = combine_regions(_fids(), seg, Gates(tissue_threshold=0.1))[0]
    assert got.mask_values == [1]
    assert got.excluded == {}


def test_denominator_crlb_gates_and_records_why():
    seg = _seg(put={1: 1.0, 2: 1.0, 3: 1.0})
    denom = pd.Series({1: 3.0, 2: 40.0, 3: 5.0})
    got = combine_regions(_fids(), seg, Gates(denom_crlb_limit=7.0), denom)[0]
    assert got.mask_values == [1, 3]
    assert 2 in got.excluded and "Cre+PCr" in got.excluded[2]


def test_gating_uses_the_reference_not_the_metabolite_under_study():
    """§3.2 (Kreis): gating on the study metabolite's CRLB discards the finding.

    combine_regions only ever sees the denominator's CRLB — there is no argument
    by which a metabolite's own %SD could enter.
    """
    import inspect

    from mrsi_pipeline.lcmodel import regional

    params = inspect.signature(regional.combine_regions).parameters
    assert "denom_sd" in params
    assert not any("metab" in p for p in params)


def test_empty_region_is_reported_not_dropped():
    seg = _seg(nacc={1: 0.0, 2: 0.0})
    got = combine_regions(_fids(), seg, Gates())[0]
    assert got.region == "nacc" and got.n_voxels == 0
    assert got.effective_voxels == 0.0


@pytest.mark.parametrize("workers", [1, 4])
def test_progress_counts_only_the_regions_actually_fitted(
    tmp_path, monkeypatch, workers
):
    """The bar has to move within the regional stage, and an empty region is
    skipped rather than counted. Region order must not depend on the worker
    count: the summary frame and manifest follow this dict."""
    from pathlib import Path

    from mrsi_pipeline.lcmodel import regional
    from mrsi_pipeline.lcmodel.control import LCModelControl
    from mrsi_pipeline.lcmodel.tab import TabResult

    seg = _seg(put={1: 1.0}, caud={2: 1.0}, nacc={3: 0.0, 4: 0.0})
    combos = combine_regions(_fids(), seg, Gates())
    assert [c.n_voxels for c in combos] == [1, 1, 0]

    monkeypatch.setattr(regional, "run_control", lambda control, binary=None: None)
    monkeypatch.setattr(
        regional, "parse_tab",
        lambda path: TabResult(concentrations=[], fwhm_ppm=0.05, snr=20.0),
    )

    seen = []
    got = regional.fit_regions(
        combos,
        LCModelControl(basis=Path("/dev/null"), raw=Path("/dev/null"), title="t"),
        tmp_path, scan_id="s", render=False, workers=workers,
        progress=lambda done, total, region: seen.append((done, total, region)),
    )
    assert seen == [(1, 2, "put"), (2, 2, "caud")]
    assert list(got) == ["put", "caud"]


def test_water_reference_turns_on_dows_and_writes_h2o(tmp_path, monkeypatch):
    """A combination with a water reference gets a .H2O and DOWS water scaling;
    without one the control is unchanged (no FILH2O/DOWS)."""
    from pathlib import Path

    from mrsi_pipeline.lcmodel import regional
    from mrsi_pipeline.lcmodel.control import LCModelControl
    from mrsi_pipeline.lcmodel.regional import RegionCombination
    from mrsi_pipeline.lcmodel.tab import TabResult

    monkeypatch.setattr(regional, "run_control", lambda control, binary=None: None)
    monkeypatch.setattr(
        regional, "parse_tab",
        lambda path: TabResult(concentrations=[], fwhm_ppm=0.05, snr=20.0),
    )

    fid = np.full(8, 1.0, dtype=complex)
    water = np.full(8, 5.0, dtype=complex)
    scaled = RegionCombination(region="svs3", fid=fid, mask_values=[1], weights=[1.0],
                               water=water, wconc=36111.0, atth2o=0.53, attmet=1.0)
    plain = RegionCombination(region="svs4", fid=fid, mask_values=[1], weights=[1.0])

    regional.fit_regions(
        [scaled, plain],
        LCModelControl(basis=Path("/dev/null"), raw=Path("/dev/null"), title="t"),
        tmp_path, scan_id="s", render=False,
    )

    assert (tmp_path / "s_svs3.H2O").is_file()          # water reference written
    assert not (tmp_path / "s_svs4.H2O").exists()       # none for the plain fit

    scaled_ctrl = (tmp_path / "s_svs3.CONTROL").read_text()
    assert "DOWS=.TRUE." in scaled_ctrl
    assert "WCONC=" in scaled_ctrl and "ATTH2O=" in scaled_ctrl
    assert "FILH2O='" in scaled_ctrl and "s_svs3.H2O" in scaled_ctrl

    plain_ctrl = (tmp_path / "s_svs4.CONTROL").read_text()
    assert "DOWS" not in plain_ctrl and "FILH2O" not in plain_ctrl


def test_weights_frame_records_included_and_excluded():
    seg = _seg(put={1: 1.0, 2: 1.0})
    denom = pd.Series({1: 3.0, 2: 40.0})
    frame = combine_regions(_fids(), seg, Gates(), denom)[0].weights_frame()
    assert len(frame) == 2
    included = frame[frame.included]
    assert list(included.mask_value) == [1]
    assert frame[~frame.included].exclude_reason.iloc[0] != ""


def test_mask_values_outside_the_grid_are_ignored():
    """A segmentation from a different grid must not index past the FIDs."""
    seg = _seg(put={1: 1.0, 99: 1.0})
    got = combine_regions(_fids(n=4), seg, Gates())[0]
    assert got.mask_values == [1]


def test_summary_frame_uses_af_suffixes():
    """§3.3: suffixed columns, not a `method` column that doubles the rows."""
    from mrsi_pipeline.lcmodel.tab import Concentration, TabResult

    combos = combine_regions(_fids(), _seg(put={1: 1.0}), Gates())
    tab = TabResult(
        concentrations=[Concentration("NAA", 10.0, 4.0, 1.5)],
        fwhm_ppm=0.05, snr=20.0,
    )
    frame = summary_frame(combos, {"put": tab}, ["NAA"])
    assert set(frame.columns) >= {"ratio_af", "crlb_af", "fwhm_af", "snr_af"}
    assert "method" not in frame.columns
    row = frame.iloc[0]
    assert row.ratio_af == pytest.approx(1.5) and row.crlb_af == pytest.approx(4.0)
