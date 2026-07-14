"""Load per-structure tissue fractions and the gm/(gm+wm) fraction."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..io.config import PipelineConfig
from ..io.segmentation_txt import parse_segmentation_txt


@dataclass
class Segmentation:
    """Tissue fractions for one scan, keyed by ``mask_value``."""

    structures: dict[str, pd.Series]  # canonical name -> tissue fraction (0..1)
    gm_fraction: pd.Series | None  # gm/(gm+wm), NaN where gm+wm == 0

    def n_subvoxels(self) -> int:
        return len(next(iter(self.structures.values())))


def gm_over_gm_plus_wm(gm: pd.Series, wm: pd.Series) -> pd.Series:
    """Compute gm/(gm+wm) per mask_value; NaN where gm+wm == 0."""
    total = gm.add(wm, fill_value=0.0)
    frac = gm.divide(total).where(total > 0)
    frac.name = "gm/(gm+wm)"
    return frac


def load_segmentation(config: PipelineConfig) -> Segmentation:
    """Load all structure files (and gm/wm if configured) for a scan."""
    structures = {
        name: parse_segmentation_txt(path)
        for name, path in config.structure_paths.items()
    }
    gm_fraction = None
    if config.gm_path is not None and config.wm_path is not None:
        gm = parse_segmentation_txt(config.gm_path)
        wm = parse_segmentation_txt(config.wm_path)
        gm_fraction = gm_over_gm_plus_wm(gm, wm)
    return Segmentation(structures=structures, gm_fraction=gm_fraction)
