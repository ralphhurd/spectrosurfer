"""Tissue-fraction-weighted ROI aggregation.

For each (structure, metabolite), over sub-voxels that belong to the structure
(``tissue% > threshold``) and pass the quality gates, compute a tissue-fraction
weighted mean and weighted SD of the ``metab/(Cre+PCr)`` ratio::

    weight  wᵢ = structure tissue%ᵢ
    value   rᵢ = metab/(Cre+PCr)ᵢ
    mean    = Σ(wᵢ·rᵢ) / Σ wᵢ
    sd      = sqrt( Σ wᵢ(rᵢ − mean)² / Σ wᵢ )
"""

from __future__ import annotations

import math

import pandas as pd

from ..io.config import Gates
from ..metabolites.table import metabolite_frame
from ..segmentation.structures import Segmentation
from .gates import in_structure, quality_pass

RESULT_COLUMNS = [
    "structure",
    "metabolite",
    "weighted_mean",
    "weighted_sd",
    "n_voxels",
    "effective_voxels",
    "n_in_structure",
    "n_excluded_quality",
]


def weighted_stats(values: pd.Series, weights: pd.Series) -> tuple[float, float, int, float]:
    """Return (weighted_mean, weighted_sd, n, effective_voxels).

    ``weighted_sd`` is the population weighted SD; it is ``NaN`` when fewer than
    two sub-voxels contribute. ``mean`` is ``NaN`` when none do.
    """
    n = int(len(values))
    effective_voxels = float(weights.sum())
    if n == 0 or effective_voxels <= 0:
        return math.nan, math.nan, n, effective_voxels
    mean = float((weights * values).sum() / effective_voxels)
    if n < 2:
        return mean, math.nan, n, effective_voxels
    var = float((weights * (values - mean) ** 2).sum() / effective_voxels)
    return mean, math.sqrt(max(var, 0.0)), n, effective_voxels


def aggregate(
    long: pd.DataFrame,
    segmentation: Segmentation,
    denom_sd: pd.Series,
    metabolites: list[str],
    gates: Gates,
) -> pd.DataFrame:
    """Aggregate every (structure, metabolite) into one weighted summary row.

    ``long`` must already carry a ``mask_value`` column (see
    :func:`mrsi_pipeline.grid.reconcile.attach_mask_values`).
    """
    records: list[dict] = []
    for structure, tissue in segmentation.structures.items():
        members = in_structure(tissue, gates)
        n_in_structure = int(members.sum())
        for metab in metabolites:
            mf = metabolite_frame(long, metab)
            quality = quality_pass(mf["sd"], denom_sd, segmentation.gm_fraction, gates)
            ratio = mf["ratio"]
            selected = members & quality.reindex(members.index, fill_value=False) & ratio.reindex(members.index).notna()
            idx = selected[selected].index
            mean, sd, n, effective_voxels = weighted_stats(
                ratio.reindex(idx), tissue.reindex(idx)
            )
            records.append(
                {
                    "structure": structure,
                    "metabolite": metab,
                    "weighted_mean": mean,
                    "weighted_sd": sd,
                    "n_voxels": n,
                    "effective_voxels": effective_voxels,
                    "n_in_structure": n_in_structure,
                    "n_excluded_quality": n_in_structure - n,
                }
            )
    return pd.DataFrame.from_records(records, columns=RESULT_COLUMNS)
