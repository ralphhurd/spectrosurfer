"""Which sub-voxels passed the gates, and why the rest did not.

The ROI table reports ``n_in_structure`` and ``n_excluded_quality``, which says
*how many* voxels a structure lost but never *which*, and never why. When a
region comes back empty — as ``put``, ``caud``, ``pal`` and ``thal`` all do on
``testcsi_legacy`` at the default gates — that is the only question worth
asking, and answering it currently means opening 99 ``.tab`` files by hand.

Everything here is derived from the same :func:`~mrsi_pipeline.analysis.gates.
quality_pass` and :func:`~mrsi_pipeline.analysis.gates.in_structure` that
:func:`~mrsi_pipeline.analysis.aggregate.aggregate` uses. That is the point: a
report that could disagree with the aggregation about which sub-voxels counted
would be worse than no report at all, and the disagreement would be invisible.
:func:`voxel_gate_report` is therefore deliberately *not* a reimplementation of
the gate logic — it records what the gate functions returned.
"""

from __future__ import annotations

import pandas as pd

from ..grid.reconcile import GridSpec
from ..io.config import Gates
from ..metabolites.table import metabolite_frame
from ..segmentation.structures import Segmentation
from .gates import in_structure, quality_pass

#: Column order, so the CSV and the on-screen table read the same way.
LEADING_COLUMNS = ("structure", "col", "row", "mask_value", "tissue_frac",
                   "in_structure")


def _coordinates(mask_values: pd.Index, grid: GridSpec) -> pd.DataFrame:
    """``mask_value`` back to (col, row) — the inverse of ``GridSpec.mask_value``.

    Columns are the inner loop, so a mask value divides by ``n_cols``. Labels
    come from the grid's own origin, so the report speaks in whatever Col/Row
    numbering the study's CSV uses rather than in raster indices.
    """
    zero_based = pd.Index(mask_values).astype(int) - 1
    return pd.DataFrame(
        {
            "col": grid.col_min + (zero_based % grid.n_cols),
            "row": grid.row_min + (zero_based // grid.n_cols),
        },
        index=mask_values,
    )


def voxel_gate_report(
    long: pd.DataFrame,
    segmentation: Segmentation,
    denom_sd: pd.Series,
    metabolites: list[str],
    gates: Gates,
    grid: GridSpec,
    denominator: str = "Cre+PCr",
) -> pd.DataFrame:
    """One row per (structure, sub-voxel): its numbers, its verdict, and the reason.

    A sub-voxel appears once per structure it belongs to, because membership is
    a tissue-fraction gate rather than a partition — the 3×3 pseudo-anatomy
    blocks overlap the real structures by design.

    ``passed_<metabolite>`` is per metabolite, since the metabolite CRLB gate is
    too: a voxel can carry a usable NAA and an unusable Gln. ``reason`` names
    the first gate that failed, in the order they are applied.
    """
    denom_sd = pd.Series(denom_sd)
    gm_fraction = segmentation.gm_fraction
    rows: list[pd.DataFrame] = []

    for structure, tissue in segmentation.structures.items():
        members = in_structure(tissue, gates)
        frame = _coordinates(tissue.index, grid)
        frame.insert(0, "structure", structure)
        frame["tissue_frac"] = tissue
        frame["in_structure"] = members
        frame[f"sd_{denominator}"] = denom_sd.reindex(tissue.index)

        reasons = pd.Series("", index=tissue.index, dtype=object)
        reasons[~members] = f"tissue% <= {gates.tissue_threshold:g}"
        if gates.gm_gate_enabled and gm_fraction is not None:
            gm_fail = members & ~(gm_fraction.reindex(tissue.index) > gates.gm_min)
            reasons[gm_fail & (reasons == "")] = f"gm fraction <= {gates.gm_min:g}"
        denom_fail = ~(denom_sd.reindex(tissue.index) < gates.denom_crlb_limit)
        reasons[members & denom_fail.fillna(True) & (reasons == "")] = (
            f"{denominator} %SD >= {gates.denom_crlb_limit:g}"
        )

        for metabolite in metabolites:
            mf = metabolite_frame(long, metabolite)
            quality = quality_pass(mf["sd"], denom_sd, gm_fraction, gates)
            usable = mf["ratio"].reindex(tissue.index).notna()
            passed = (
                members
                & quality.reindex(tissue.index, fill_value=False)
                & usable
            )
            frame[f"sd_{metabolite}"] = mf["sd"].reindex(tissue.index)
            frame[f"passed_{metabolite}"] = passed

        # Only reached when the shared gates passed, so this really is the
        # metabolite's own CRLB (or a missing ratio) and not a repeat of the above.
        metab_cols = [f"passed_{m}" for m in metabolites]
        none_passed = ~frame[metab_cols].any(axis=1)
        if gates.metab_crlb_limit is not None:
            reasons[members & none_passed & (reasons == "")] = "metabolite %SD"
        else:
            # With no metabolite gate the only way to fail here is a missing
            # ratio, which is a failed fit rather than a threshold.
            reasons[members & none_passed & (reasons == "")] = "no usable ratio"

        frame["passed_any"] = frame[metab_cols].any(axis=1)
        frame["reason"] = reasons
        rows.append(frame)

    if not rows:
        return pd.DataFrame(columns=list(LEADING_COLUMNS))

    report = pd.concat(rows).reset_index(names="mask_value")
    ordered = [c for c in LEADING_COLUMNS if c in report.columns]
    return report[ordered + [c for c in report.columns if c not in ordered]]


def gate_summary(report: pd.DataFrame) -> str:
    """One line per structure: how many sub-voxels survived, and the usual reason."""
    if report.empty:
        return "no structures"
    lines = []
    for structure, frame in report.groupby("structure", sort=False):
        members = frame[frame["in_structure"]]
        passed = int(frame["passed_any"].sum())
        excuse = ""
        failed = members[~members["passed_any"]]["reason"]
        if not failed.empty and failed.mode().size:
            excuse = f" (mostly {failed.mode().iloc[0]})"
        lines.append(
            f"{structure}: {passed}/{len(members)} sub-voxels passed{excuse}"
        )
    return "\n".join(lines)
