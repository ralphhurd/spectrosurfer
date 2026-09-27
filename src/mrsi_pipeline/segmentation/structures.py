"""Load per-structure tissue fractions and the gm/(gm+wm) fraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..io.config import REDUCED_SUFFIX, PipelineConfig
from ..io.segmentation_txt import parse_segmentation_txt


@dataclass
class Segmentation:
    """Tissue fractions for one scan, keyed by ``mask_value``."""

    structures: dict[str, pd.Series]  # region token -> tissue fraction (0..1)
    gm_fraction: pd.Series | None  # gm/(gm+wm), NaN where gm+wm == 0
    sources: dict[str, Path] = field(default_factory=dict)  # token -> file used
    #: Tissue classes per mask_value -- ``gm``, ``wm``, ``csf``, each present
    #: only if its percentages file exists. Not regions: they describe what a
    #: regional fit's sub-voxels contain (lcmodel.regional.region_tissue).
    tissue: dict[str, pd.Series] = field(default_factory=dict)

    def n_subvoxels(self) -> int:
        return len(next(iter(self.structures.values())))


def is_reduced(path: Path) -> bool:
    """True for a ``*_subvoxel_value_selection.txt`` (sparse, non-zero only) file."""
    return path.name.endswith(REDUCED_SUFFIX)


def fill_reduced(series: pd.Series, n_subvoxels: int, name: str) -> pd.Series:
    """Expand a sparse selection Series to the full grid, zero-filling absentees."""
    highest = int(series.index.max())
    if highest > n_subvoxels:
        raise ValueError(
            f"segmentation '{name}' references mask_value {highest} but the grid "
            f"has only {n_subvoxels} sub-voxels"
        )
    full = series.reindex(range(1, n_subvoxels + 1), fill_value=0.0)
    full.index.name = "mask_value"
    full.name = series.name
    return full


def gm_over_gm_plus_wm(gm: pd.Series, wm: pd.Series) -> pd.Series:
    """Compute gm/(gm+wm) per mask_value; NaN where gm+wm == 0."""
    total = gm.add(wm, fill_value=0.0)
    frac = gm.divide(total).where(total > 0)
    frac.name = "gm/(gm+wm)"
    return frac


def load_segmentation(
    config: PipelineConfig, n_subvoxels: int | None = None
) -> Segmentation:
    """Load all region files (and gm/wm if configured) for a scan.

    Full ``_percentages_`` files must span the whole grid; reduced selection
    files are sparse and are zero-filled to the grid when ``n_subvoxels`` is
    given (the pipeline passes it once the grid is known).
    """
    structures: dict[str, pd.Series] = {}
    for name, path in config.structure_paths.items():
        reduced = is_reduced(path)
        series = parse_segmentation_txt(path, require_contiguous=not reduced)
        if n_subvoxels is not None:
            if reduced:
                series = fill_reduced(series, n_subvoxels, name)
            elif len(series) != n_subvoxels:
                raise ValueError(
                    f"segmentation '{name}' has {len(series)} entries but the "
                    f"grid has {n_subvoxels} sub-voxels"
                )
        structures[name] = series

    gm_fraction = None
    tissue: dict[str, pd.Series] = {}
    for name, path in (("gm", config.gm_path), ("wm", config.wm_path),
                       ("csf", getattr(config, "csf_path", None))):
        if path is not None:
            tissue[name] = parse_segmentation_txt(path)
    wm = tissue.get("wm")
    if "gm" in tissue and wm is not None:
        gm_fraction = gm_over_gm_plus_wm(tissue["gm"], wm)

    # A high-purity white-matter region: the same WM fractions, gated at >75% in
    # aggregation (analysis.gates.REGION_MIN_PURITY) rather than the shared >10%.
    # Synthesised here so it needs no separate `_percentages_` file and flows
    # through the regional spectra and the aggregate like any region. ``wm`` is a
    # RESERVED token (io.config.RESERVED_TOKENS) — it is never a discovered region
    # in ``structure_paths``, only ``config.wm_path`` — so the fractions come from
    # there; a caller that registers ``wm`` as a structure supplies them instead.
    if "wm75" not in structures:
        wm_src = structures.get("wm")
        if wm_src is None and wm is not None:
            wm_src = wm
        if wm_src is not None:
            wm75 = wm_src.copy()
            wm75.name = "wm75"
            structures["wm75"] = wm75
    return Segmentation(
        structures=structures,
        gm_fraction=gm_fraction,
        sources=dict(config.structure_paths),
        tissue=tissue,
    )
