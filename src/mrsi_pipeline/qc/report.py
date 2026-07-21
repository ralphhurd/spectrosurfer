"""Quality-control summaries derived from a pipeline run."""

from __future__ import annotations

from ..pipeline import PipelineResult


def scan_summary(result: PipelineResult) -> dict:
    """Scan-level QC facts."""
    grid = result.grid
    seg = result.segmentation
    return {
        "grid": f"{grid.n_cols}x{grid.n_rows}",
        "n_subvoxels": grid.n_subvoxels,
        "n_structures": len(seg.structures),
        "n_metabolites": len(result.metabolites),
        "metabolites": list(result.metabolites),
        "gm_fraction_available": seg.gm_fraction is not None,
    }
