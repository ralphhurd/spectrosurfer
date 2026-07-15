"""Quality-control summaries derived from a pipeline run."""

from __future__ import annotations

import pandas as pd

from ..pipeline import PipelineResult


def qc_frame(result: PipelineResult) -> pd.DataFrame:
    """Per (structure, metabolite) QC: how many sub-voxels were kept vs dropped."""
    qc = result.results[
        ["structure", "metabolite", "n_in_structure", "n_voxels", "effective_voxels"]
    ].copy()
    qc = qc.rename(columns={"n_voxels": "n_included"})
    qc["n_excluded_quality"] = qc["n_in_structure"] - qc["n_included"]
    return qc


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
