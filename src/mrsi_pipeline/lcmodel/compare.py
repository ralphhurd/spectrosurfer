"""Compare the two estimators: fit-then-average against average-then-fit.

They measure **different quantities** and are expected to differ (§3.1)::

    fit-then-average  =  mean of ratios   =  Σwᵢ(Mᵢ/Cᵢ) / Σwᵢ
    average-then-fit  =  ratio of means   =  (ΣwᵢMᵢ) / (ΣwᵢCᵢ)

They coincide only when the denominator is constant across the region; otherwise
Jensen's inequality puts the mean of ratios above the ratio of means, by an
amount that grows with the *variance of Cre+PCr* over the region. So a nonzero
delta is not by itself a fault — it is the quantity §3.1 says has to be measured
and the endpoint decided against.

What *is* diagnostic is a delta far larger than the measurement uncertainty. §3.7:
"the regional plot is the diagnostic for whether ROI combination worked:
imperfect alignment shows as **structured residual under the peaks**, not as a
worse CRLB. First thing to look at when the two estimators diverge."

Hence ``z``: the delta in units of the two estimators' combined uncertainty. Small
|z| means the difference is Jensen and noise; large |z| means look at the plot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: |z| beyond which the divergence is worth explaining rather than assuming.
DEFAULT_Z_FLAG = 3.0

COMPARISON_COLUMNS = [
    "structure", "metabolite",
    "mean_of_ratios", "ratio_of_means", "delta", "pct_delta", "z",
    "n_voxels", "effective_voxels",
    "se_fa", "se_af", "crlb_af",
    "fwhm_fa", "fwhm_af", "snr_roi_effective", "snr_af",
]


def compare_estimators(
    per_voxel: pd.DataFrame,
    regional: pd.DataFrame,
    *,
    z_flag: float = DEFAULT_Z_FLAG,
) -> pd.DataFrame:
    """Join the two result tables and quantify how far apart they land.

    ``per_voxel`` is the fit-then-average table (``weighted_mean`` etc.) and
    ``regional`` the average-then-fit one (``ratio_af`` etc.), joined on
    ``(structure, metabolite)``. Regions absent from either side are dropped —
    a region with no surviving sub-voxels has no regional fit at all.
    """
    if per_voxel.empty or regional.empty:
        # A study where every region was gated out still has to produce a table,
        # not an exception — the caller reports "nothing comparable" and moves on.
        out = pd.DataFrame(columns=COMPARISON_COLUMNS)
        out.attrs["z_flag"] = z_flag
        return out

    left = per_voxel.rename(columns={
        "weighted_mean": "mean_of_ratios",
        "weighted_se": "se_fa",
        "fwhm_ppm": "fwhm_fa",
    })
    right = regional.rename(columns={"ratio_af": "ratio_of_means"})

    merged = left.merge(
        right[["structure", "metabolite", "ratio_of_means", "crlb_af",
               "fwhm_af", "snr_af"]],
        on=["structure", "metabolite"], how="inner",
    )

    # The regional fit reports uncertainty as a CRLB percentage; convert so the
    # two are on the same scale before combining them.
    merged["se_af"] = merged["ratio_of_means"] * merged["crlb_af"] / 100.0
    merged["delta"] = merged["ratio_of_means"] - merged["mean_of_ratios"]

    with np.errstate(divide="ignore", invalid="ignore"):
        merged["pct_delta"] = 100.0 * merged["delta"] / merged["mean_of_ratios"]
        combined = np.sqrt(
            merged["se_fa"].fillna(0) ** 2 + merged["se_af"].fillna(0) ** 2
        )
        merged["z"] = np.where(combined > 0, merged["delta"] / combined, np.nan)

    columns = [c for c in COMPARISON_COLUMNS if c in merged.columns]
    out = merged[columns].sort_values(["structure", "metabolite"])
    out.attrs["z_flag"] = z_flag
    return out.reset_index(drop=True)


def divergent(comparison: pd.DataFrame, z_flag: float | None = None) -> pd.DataFrame:
    """Rows whose divergence exceeds the flag — the ones worth a plot."""
    limit = z_flag if z_flag is not None else comparison.attrs.get("z_flag", DEFAULT_Z_FLAG)
    return comparison[comparison["z"].abs() > limit]


def summary(comparison: pd.DataFrame, z_flag: float | None = None) -> str:
    """One line for the console: are the estimators telling the same story?"""
    if comparison.empty:
        return "no (structure, metabolite) pairs in common"
    limit = z_flag if z_flag is not None else comparison.attrs.get("z_flag", DEFAULT_Z_FLAG)
    flagged = divergent(comparison, limit)
    median = comparison["pct_delta"].abs().median()
    text = (f"{len(comparison)} pairs | median |Δ| {median:.1f}% | "
            f"{len(flagged)} beyond |z|>{limit:g}")
    if len(flagged):
        worst = flagged.reindex(flagged["z"].abs().sort_values(ascending=False).index)
        names = ", ".join(f"{r.structure}/{r.metabolite}" for r in worst.head(3).itertuples())
        text += f" — check the regional .PS for {names}"
    return text
