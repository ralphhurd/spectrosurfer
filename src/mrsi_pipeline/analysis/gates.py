"""Sub-voxel quality gating.

All gates follow the workbook conventions: a sub-voxel passes when its metabolite
CRLB and the denominator CRLB are strictly below their limits, and (optionally)
the gray-matter fraction exceeds ``gm_min``. The ``999`` ``%SD`` sentinel fails
the CRLB gate automatically.
"""

from __future__ import annotations

import pandas as pd

from ..io.config import Gates

#: Regions that override the shared ``tissue_threshold`` with a higher purity
#: floor. ``wm75`` is the white-matter labels (identical fractions to ``wm``)
#: restricted to sub-voxels that are >75% WM — a clean WM reference spectrum, as
#: opposed to ``wm``'s partial-volume >10% (:data:`Gates.tissue_threshold`).
REGION_MIN_PURITY: dict[str, float] = {"wm75": 0.75}


def region_min(region: str, gates: Gates) -> float:
    """The tissue-fraction floor for one region: its purity override, else the
    shared ``tissue_threshold``. Always at least the shared threshold."""
    return max(gates.tissue_threshold, REGION_MIN_PURITY.get(region, 0.0))


def quality_pass(
    metab_sd: pd.Series,
    denom_sd: pd.Series,
    gm_fraction: pd.Series | None,
    gates: Gates,
) -> pd.Series:
    """Boolean Series (indexed by ``mask_value``) of sub-voxels passing quality gates.

    NaN CRLB values fail the gate (comparison with NaN is False).
    """
    mask = denom_sd < gates.denom_crlb_limit
    if gates.metab_crlb_limit is not None:
        # Selection on the metabolite under study — off by default, because it
        # selects on the value rather than the quality. See Gates.
        mask = mask & (metab_sd < gates.metab_crlb_limit)
    if gates.gm_gate_enabled:
        if gm_fraction is None:
            raise ValueError("gm gate enabled but no gm/(gm+wm) fraction was provided")
        mask = mask & (gm_fraction.reindex(mask.index) > gates.gm_min)
    return mask.fillna(False)


def in_structure(tissue: pd.Series, gates: Gates, region: str | None = None) -> pd.Series:
    """Boolean Series of sub-voxels belonging to a structure (tissue% > threshold).

    ``region`` applies that region's purity floor (:func:`region_min`) — e.g.
    ``wm75`` at 0.75 — instead of the shared ``tissue_threshold``.
    """
    return tissue > (region_min(region, gates) if region else gates.tissue_threshold)
