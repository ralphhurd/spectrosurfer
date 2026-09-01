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

Column naming
-------------
🔑 **Every column says which estimator it came from, in words.** The two are
``fit_of_avg`` (fit the averaged spectrum — average-then-fit) and
``avg_of_fits`` (average the per-voxel ratios — fit-then-average).

⚠️ **They are spelled out on purpose, and short suffixes must not come back.**
This file sits in the same directory as ``<scan>_regional_results.csv``, whose
``ratio_af``/``crlb_af``/``fwhm_af``/``snr_af`` are the **fit-of-average**
columns — ``af`` there abbreviates *average-then-fit*. Reading ``af`` as
*average of fits*, which is the natural expansion, gives exactly the opposite
estimator. A short suffix here would therefore mean the opposite of the same
suffix in the neighbouring file. RH raised the confusion; this is the fix.

``<scan>_estimator_comparison_key.txt`` is written beside the CSV saying the
same thing, for anyone opening the table without the source to hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: |z| beyond which the divergence is worth explaining rather than assuming.
DEFAULT_Z_FLAG = 3.0

#: The two estimators, named in full wherever they appear. See the module
#: docstring for why these are not abbreviated.
FIT_OF_AVG = "fit_of_avg"      # average-then-fit: fit the averaged spectrum
AVG_OF_FITS = "avg_of_fits"    # fit-then-average: average the per-voxel ratios

COMPARISON_COLUMNS = [
    "structure", "metabolite",
    # the two estimates of the same ratio, and how far apart they land
    f"ratio_{FIT_OF_AVG}", f"ratio_{AVG_OF_FITS}", "delta", "pct_delta", "z",
    # ...then each quality measure side by side, same order every time
    f"crlb_pct_{FIT_OF_AVG}", f"crlb_pct_{AVG_OF_FITS}",
    f"se_{FIT_OF_AVG}", f"se_{AVG_OF_FITS}",
    f"fwhm_ppm_{FIT_OF_AVG}", f"fwhm_ppm_{AVG_OF_FITS}",
    f"snr_{FIT_OF_AVG}", f"snr_{AVG_OF_FITS}", "snr_roi_effective",
    "n_voxels", "effective_voxels",
]

#: Written beside the CSV. Short enough to read, and it names the trap.
KEY_TEXT = """\
Estimator comparison — column key

Two estimators of the same metabolite ratio, per (structure, metabolite):

  fit_of_avg    the averaged spectrum is fitted once   (average-then-fit)
                = (sum w.M) / (sum w.C)
  avg_of_fits   each sub-voxel is fitted, then the ratios are averaged
                = sum w.(M/C) / sum w                  (fit-then-average)

They measure different quantities and are EXPECTED to differ: Jensen's
inequality puts avg_of_fits above fit_of_avg by an amount that grows with the
variance of Cre+PCr across the region. A nonzero delta is not a fault.

  delta      fit_of_avg - avg_of_fits
  pct_delta  the same, as a percentage of avg_of_fits
  z          delta in units of the two estimators' combined uncertainty.
             Small |z| is Jensen and noise; large |z| means open the regional
             plot and look for structured residual under the peaks.

Quality measures carry the same two suffixes, so each pair is directly
comparable: crlb_pct, se, fwhm_ppm, snr. crlb_pct and se are two views of one
number (crlb_pct = 100 * se / ratio); both are given because LCModel reports
the first and the aggregation the second.

snr_roi_effective is the ROI-level SNR after accounting for the number of
INDEPENDENT sub-voxels, which is not the same as the mean of the per-voxel
SNRs (snr_avg_of_fits). It belongs to the avg_of_fits side.

WARNING: <scan>_regional_results.csv, in this same directory, uses ratio_af /
crlb_af / fwhm_af / snr_af for the FIT_OF_AVG estimator -- there "af"
abbreviates average-then-fit. Read as "average of fits" it means the opposite.
That is why the columns here are spelled out.
"""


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

    A = AVG_OF_FITS
    F = FIT_OF_AVG
    left = per_voxel.rename(columns={
        "weighted_mean": f"ratio_{A}",
        "weighted_se": f"se_{A}",
        "fwhm_ppm": f"fwhm_ppm_{A}",
        "snr": f"snr_{A}",
    })
    right = regional.rename(columns={
        "ratio_af": f"ratio_{F}",
        "crlb_af": f"crlb_pct_{F}",
        "fwhm_af": f"fwhm_ppm_{F}",
        "snr_af": f"snr_{F}",
    })

    merged = left.merge(
        right[["structure", "metabolite", f"ratio_{F}", f"crlb_pct_{F}",
               f"fwhm_ppm_{F}", f"snr_{F}"]],
        on=["structure", "metabolite"], how="inner",
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        # 🔑 CRLB% and SE are two views of one number, and each side reports a
        # different one: LCModel gives the regional fit a CRLB percentage, the
        # aggregation gives the per-voxel mean a standard error. Convert each
        # into the other so BOTH pairs are directly comparable, which is what
        # reading them side by side requires.
        merged[f"se_{F}"] = (
            merged[f"ratio_{F}"] * merged[f"crlb_pct_{F}"] / 100.0
        )
        merged[f"crlb_pct_{A}"] = np.where(
            merged[f"ratio_{A}"] != 0,
            100.0 * merged[f"se_{A}"] / merged[f"ratio_{A}"],
            np.nan,
        )

        merged["delta"] = merged[f"ratio_{F}"] - merged[f"ratio_{A}"]
        merged["pct_delta"] = 100.0 * merged["delta"] / merged[f"ratio_{A}"]
        combined = np.sqrt(
            merged[f"se_{A}"].fillna(0) ** 2 + merged[f"se_{F}"].fillna(0) ** 2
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
