"""End-to-end pipeline orchestration shared by the CLI and the GUI."""

from __future__ import annotations

from dataclasses import dataclass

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


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Run one scan end-to-end and return the per-ROI weighted summary."""
    table = parse_lcmodel_csv(config.csv_path)
    grid = derive_grid(table.coords)
    long = attach_mask_values(table.long, grid)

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
                        extras=extras, interp_factor=config.interp_factor)
    return PipelineResult(
        results=results,
        grid=grid,
        metabolites=metabolites,
        long=long,
        segmentation=segmentation,
        extras=extras,
    )
