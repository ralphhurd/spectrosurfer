"""Pfile-derived pipeline behaviour: auto interp factor + grid cross-check.

These exercise the wiring with a lightweight fake geometry, so they run without
the optional ``imaging`` extra or a real P-file.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mrsi_pipeline.grid.reconcile import GridSpec
from mrsi_pipeline.pipeline import _assert_grid_matches_pfile, _load_geometry


def _grid(n_cols: int, n_rows: int) -> GridSpec:
    return GridSpec(col_min=1, col_max=n_cols, row_min=1, row_max=n_rows)


def _geom(shape, interp=2.0):
    return SimpleNamespace(analyzed_shape=lambda: shape, interp_factor=interp)


def test_grid_cross_check_passes_on_match():
    # 9x11 legacy grid vs pfile-analyzed (9, 11): no error.
    _assert_grid_matches_pfile(_grid(9, 11), _geom((9, 11)))


def test_grid_cross_check_catches_uniform_truncation():
    # A whole-row-truncated export (9x8) is a valid rectangle on its own but
    # disagrees with the pfile's 9x11 — exactly the stale-file case to catch.
    with pytest.raises(ValueError, match="does not match the pfile"):
        _assert_grid_matches_pfile(_grid(9, 8), _geom((9, 11)))


def test_load_geometry_none_when_absent(tmp_path):
    assert _load_geometry(None) is None
    assert _load_geometry(tmp_path / "nope.7") is None


def test_pipeline_auto_derives_interp_from_pfile(monkeypatch, synthetic_scan):
    """No manual factor + a discoverable pfile -> factor comes from the header."""
    import mrsi_pipeline.pipeline as pipe
    from mrsi_pipeline.io.config import PipelineConfig

    data_dir, scan = synthetic_scan
    # Pretend a pfile exists and parses to a 2.5x, correctly-shaped geometry.
    cfg = PipelineConfig.from_scan_dir(data_dir, scan, pfile_path=data_dir / "fake.7")
    grid_shape = {}

    def fake_load(path, zerofill=None):
        return _geom((grid_shape["n_cols"], grid_shape["n_rows"]), interp=2.5)

    # Capture the grid the pipeline derives so the fake geometry matches it.
    real_derive = pipe.derive_grid

    def spy_derive(coords):
        g = real_derive(coords)
        grid_shape["n_cols"], grid_shape["n_rows"] = g.n_cols, g.n_rows
        return g

    monkeypatch.setattr(pipe, "derive_grid", spy_derive)
    monkeypatch.setattr(pipe, "_load_geometry", fake_load)

    result = pipe.run_pipeline(cfg)
    assert result.interp_factor == pytest.approx(2.5)
    assert result.interp_factor_source == "pfile"


def test_manual_interp_factor_overrides_pfile(monkeypatch, synthetic_scan):
    import mrsi_pipeline.pipeline as pipe
    from mrsi_pipeline.io.config import PipelineConfig

    data_dir, scan = synthetic_scan
    cfg = PipelineConfig.from_scan_dir(
        data_dir, scan, interp_factor=3.0, pfile_path=data_dir / "fake.7"
    )
    grid_shape = {}
    real_derive = pipe.derive_grid

    def spy_derive(coords):
        g = real_derive(coords)
        grid_shape["s"] = (g.n_cols, g.n_rows)
        return g

    monkeypatch.setattr(pipe, "derive_grid", spy_derive)
    monkeypatch.setattr(pipe, "_load_geometry",
                        lambda p, zerofill=None: _geom(grid_shape["s"], interp=2.0))

    result = pipe.run_pipeline(cfg)
    assert result.interp_factor == pytest.approx(3.0)
    assert result.interp_factor_source == "manual"


def test_no_pfile_leaves_interp_unset(synthetic_scan):
    from mrsi_pipeline.io.config import PipelineConfig
    from mrsi_pipeline.pipeline import run_pipeline

    data_dir, scan = synthetic_scan
    cfg = PipelineConfig.from_scan_dir(data_dir, scan)  # synthetic dir has no pfile
    assert cfg.pfile_path is None
    result = run_pipeline(cfg)
    assert result.interp_factor is None
    assert result.interp_factor_source == "unset"
