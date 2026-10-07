"""End-to-end pipeline orchestration shared by the CLI and the GUI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .analysis.aggregate import aggregate
from .grid.reconcile import GridSpec, attach_mask_values, derive_grid, validate_segmentation_extent
from .io.config import PipelineConfig
from .io.lcmodel_csv import parse_lcmodel_csv
from .metabolites.table import metabolite_frame, resolve_metabolite_set
from .segmentation.structures import Segmentation, load_segmentation


@dataclass
class PipelineResult:
    results: pd.DataFrame  # one row per (structure, metabolite)
    grid: GridSpec
    metabolites: list[str]
    long: pd.DataFrame  # LCModel long form with mask_value
    segmentation: Segmentation
    #: Per-sub-voxel extras from the CSV (e.g. fwhm_ppm, snr), indexed by mask_value.
    extras: pd.DataFrame | None = None
    #: Interpolation factor actually used for ``snr_roi_effective`` (the manual
    #: value, or one auto-derived from the pfile), and where it came from.
    interp_factor: float | None = None
    interp_factor_source: str = "unset"  # "manual" | "pfile" | "unset"
    #: True when N_independent was measured from FIDs rather than modelled.
    n_independent_measured: bool = False


def _load_geometry(pfile_path: Path | None, zerofill: int | None = None):
    """Read the P-file geometry, or ``None`` if unavailable.

    Best-effort: the ``imaging`` extra (spec2nii/pydicom) may not be installed,
    and a scan may ship without raw data. Either way the pfile-derived features
    (auto interp factor, grid-shape cross-check) are simply skipped rather than
    made a hard requirement of the tabular pipeline.
    """
    if not pfile_path or not Path(pfile_path).exists():
        return None
    try:
        from .imaging.pfile import read_mrsi_geometry

        return read_mrsi_geometry(pfile_path, zerofill)
    except Exception:
        return None


def _assert_grid_matches_pfile(grid: GridSpec, geom) -> None:
    """QC gate: the CSV's grid must match the pfile's analyzed grid shape.

    A complete-rectangle check alone cannot catch a *uniformly* truncated export
    (whole trailing rows dropped still looks like a smaller complete grid); the
    pfile's PRESS-box-derived shape is the independent ground truth that does.
    """
    expected = geom.analyzed_shape()  # (n_cols_RL, n_rows_AP)
    actual = (grid.n_cols, grid.n_rows)
    if actual != expected:
        raise ValueError(
            f"grid shape {actual[0]}x{actual[1]} from the LCModel CSV does not "
            f"match the pfile's analyzed grid {expected[0]}x{expected[1]}; the "
            f"CSV may be truncated or from a different scan"
        )


def run_pipeline(config: PipelineConfig, spatial_noise=None) -> PipelineResult:
    """Run one scan end-to-end and return the per-ROI weighted summary.

    ``spatial_noise`` is an optional measured inter-sub-voxel noise covariance
    (:class:`mrsi_pipeline.recon.neff.SpatialNoise`). Supplied by the recon path,
    where the FIDs are in hand, it replaces the geometric
    ``effective_voxels / interp_factor²`` estimate with a per-ROI measurement.
    Absent — the legacy CSV path — the estimate is used, which is correct there
    because nothing acted on the noise after zero-filling.
    """
    table = parse_lcmodel_csv(config.csv_path)
    grid = derive_grid(table.coords)
    long = attach_mask_values(table.long, grid)

    # The pfile, when present, both validates the grid shape and supplies the
    # interpolation factor — read it once and use it for both.
    geom = _load_geometry(config.pfile_path, config.zerofill)
    if geom is not None:
        _assert_grid_matches_pfile(grid, geom)

    interp_factor = config.interp_factor
    interp_source = "unset"
    if interp_factor is not None:
        interp_source = "manual"
    elif geom is not None:
        interp_factor = geom.interp_factor
        interp_source = "pfile"

    # Region files are normalized against the grid here: full _percentages_ files
    # must span it exactly; reduced selection files are zero-filled to it.
    segmentation = load_segmentation(config, n_subvoxels=grid.n_subvoxels)
    if segmentation.gm_fraction is not None:
        validate_segmentation_extent(grid, len(segmentation.gm_fraction), "gm/(gm+wm)")

    metabolites = resolve_metabolite_set(table.metabolites, config)
    denom_sd = metabolite_frame(long, config.denominator)["sd"]

    # Per-sub-voxel extras (FWHM/SNR) keyed by mask_value, if the CSV carries them.
    extras = None
    if table.extras is not None:
        extras = attach_mask_values(table.extras, grid).set_index("mask_value")
        extras = extras.drop(columns=["Col", "Row"]).sort_index()

    results = aggregate(long, segmentation, denom_sd, metabolites, config.gates,
                        extras=extras, interp_factor=interp_factor,
                        spatial_noise=spatial_noise)
    return PipelineResult(
        results=results,
        grid=grid,
        metabolites=metabolites,
        long=long,
        segmentation=segmentation,
        extras=extras,
        interp_factor=interp_factor,
        interp_factor_source=interp_source,
        n_independent_measured=spatial_noise is not None,
    )
