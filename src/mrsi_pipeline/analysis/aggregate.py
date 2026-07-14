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
    "coverage",
    "n_in_structure",
]


def weighted_stats(values: pd.Series, weights: pd.Series) -> tuple[float, float, int, float]:
    """Return (weighted_mean, weighted_sd, n, coverage).

    ``weighted_sd`` is the population weighted SD; it is ``NaN`` when fewer than
    two sub-voxels contribute. ``mean`` is ``NaN`` when none do.
    """
    n = int(len(values))
    coverage = float(weights.sum())
    if n == 0 or coverage <= 0:
        return math.nan, math.nan, n, coverage
    mean = float((weights * values).sum() / coverage)
    if n < 2:
        return mean, math.nan, n, coverage
    var = float((weights * (values - mean) ** 2).sum() / coverage)
    return mean, math.sqrt(max(var, 0.0)), n, coverage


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
            mean, sd, n, coverage = weighted_stats(
                ratio.reindex(idx), tissue.reindex(idx)
            )
            records.append(
                {
                    "structure": structure,
                    "metabolite": metab,
                    "weighted_mean": mean,
                    "weighted_sd": sd,
                    "n_voxels": n,
                    "coverage": coverage,
                    "n_in_structure": n_in_structure,
                }
            )
    return pd.DataFrame.from_records(records, columns=RESULT_COLUMNS)
