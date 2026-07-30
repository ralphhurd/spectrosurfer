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
    "weighted_se",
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


def effective_snr(mean_snr: float, effective_voxels: float,
                  interp_factor: float | None) -> float:
    """Estimated SNR of the ROI-averaged measurement: ``mean_snr × √N_independent``.

    Averaging N spectra improves SNR by √N **only if their noise is independent**.
    Recon sub-voxels are not: the grid is zero-filled (e.g. 14×14 → 32×32), so
    neighbouring sub-voxels are correlated by the interpolation. ``interp_factor``
    is the number of recon sub-voxels per acquired voxel *per axis*
    (``zerofill / matrix``), so the independent count is

        N_independent = effective_voxels / interp_factor²

    With ``interp_factor`` unknown this returns ``NaN`` rather than the optimistic
    √N — quoting a √9 gain for a 3×3 block of a 2×-interpolated grid would
    overstate the true improvement by about 2×.
    """
    if not interp_factor or not math.isfinite(mean_snr) or effective_voxels <= 0:
        return math.nan
    n_independent = effective_voxels / (interp_factor ** 2)
    return mean_snr * math.sqrt(max(n_independent, 1.0))


def weighted_se(sd: float, effective_voxels: float,
                interp_factor: float | None) -> float:
    """Standard error of the weighted mean, corrected for zero-fill correlation.

    The obvious ``weighted_sd / √effective_voxels`` is **wrong here**, for the
    same reason :func:`effective_snr` cannot use √N: sub-voxels are interpolated
    from a coarser acquired grid and are not independent. Using the same
    ``N_independent = effective_voxels / interp_factor²``,

        SE = weighted_sd / √N_independent = weighted_sd × interp_factor / √effective_voxels

    so the naive form understates the SE by roughly ``interp_factor`` (≈2.0–2.3
    on current protocols). Returns ``NaN`` when the factor is unknown rather than
    emitting an uncorrected SE — a blank is honest, an optimistic error bar is not.
    """
    if not interp_factor or not math.isfinite(sd) or effective_voxels <= 0:
        return math.nan
    n_independent = effective_voxels / (interp_factor ** 2)
    return sd / math.sqrt(max(n_independent, 1.0))


def aggregate(
    long: pd.DataFrame,
    segmentation: Segmentation,
    denom_sd: pd.Series,
    metabolites: list[str],
    gates: Gates,
    extras: pd.DataFrame | None = None,
    interp_factor: float | None = None,
) -> pd.DataFrame:
    """Aggregate every (structure, metabolite) into one weighted summary row.

    ``long`` must already carry a ``mask_value`` column (see
    :func:`mrsi_pipeline.grid.reconcile.attach_mask_values`).

    ``extras`` (indexed by ``mask_value``, e.g. ``fwhm_ppm`` / ``snr`` from the
    LCModel CSV) are averaged over the same gated sub-voxels as the row, so they
    describe exactly the data behind that metabolite's mean. When ``snr`` is
    present, an effective ROI SNR is also estimated — see :func:`effective_snr`.
    """
    extra_cols = list(extras.columns) if extras is not None else []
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
            weights = tissue.reindex(idx)
            mean, sd, n, effective_voxels = weighted_stats(ratio.reindex(idx), weights)
            row = {
                "structure": structure,
                "metabolite": metab,
                "weighted_mean": mean,
                "weighted_sd": sd,
                "weighted_se": weighted_se(sd, effective_voxels, interp_factor),
                "n_voxels": n,
                "effective_voxels": effective_voxels,
                "n_in_structure": n_in_structure,
                "n_excluded_quality": n_in_structure - n,
            }
            for col in extra_cols:  # tissue-weighted mean over the same sub-voxels
                vals = extras[col].reindex(idx)
                row[col], *_ = weighted_stats(vals, weights)
            if "snr" in extra_cols:
                row["snr_roi_effective"] = effective_snr(
                    row["snr"], effective_voxels, interp_factor
                )
            records.append(row)

    columns = list(RESULT_COLUMNS) + extra_cols
    if "snr" in extra_cols:
        columns.append("snr_roi_effective")
    return pd.DataFrame.from_records(records, columns=columns)
