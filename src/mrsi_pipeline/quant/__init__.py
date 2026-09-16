"""Absolute quantification: turn LCModel ratios into concentrations.

The single-voxel fit already has a CSDE-free unsuppressed water reference
(:attr:`~mrsi_pipeline.svs.recon.SVSResult.water`). Water scaling turns the
metabolite/water area ratio into millimolar concentrations; doing it *correctly*
means accounting for how much visible water the voxel holds (tissue content) and
how much of each signal has relaxed away by the echo (T1/T2). This package holds
the literature 3T relaxation constants and the tissue-water model that feed
LCModel's ``WCONC``/``ATTH2O`` and the per-metabolite post-correction.
"""

from .relaxation import (
    METAB_RELAX_3T,
    PURE_WATER_MM,
    WATER_DENSITY,
    WATER_RELAX_3T,
    WaterScale,
    metabolite_factor,
    relax_att,
    water_scaling,
)

__all__ = [
    "METAB_RELAX_3T",
    "PURE_WATER_MM",
    "WATER_DENSITY",
    "WATER_RELAX_3T",
    "WaterScale",
    "metabolite_factor",
    "relax_att",
    "water_scaling",
]
