"""Metabolite-set resolution and per-metabolite lookups.

The pipeline reports the ``metab/(Cre+PCr)`` ratio, so the denominator metabolite
must always be present, but it is not itself reported (its ratio is trivially 1).
"""

from __future__ import annotations

import warnings

import pandas as pd

from ..io.config import CORE_METABOLITES, PipelineConfig


def resolve_metabolite_set(available: list[str], config: PipelineConfig) -> list[str]:
    """Resolve the configured metabolite set against the CSV's actual columns.

    Returns the ordered list of metabolites to report. Raises ``ValueError`` if
    the denominator is missing, or if an **explicitly requested** (``alt``)
    metabolite is absent.

    ``core`` is deliberately the exception: it is a default the user did not
    type, so a CSV that lacks one of its names is reported on without it, with a
    warning naming what was dropped. Being strict here would mean that widening
    ``CORE_METABOLITES`` retroactively breaks every older CSV — which is exactly
    what happened when ``GPC`` and ``MYO`` were added on 2026-08-10.
    """
    denom = config.denominator
    if denom not in available:
        raise ValueError(
            f"denominator {denom!r} not present in CSV metabolites {available!r}"
        )

    if config.metabolite_set == "core":
        wanted = [m for m in CORE_METABOLITES if m in available]
        absent = [m for m in CORE_METABOLITES if m not in available]
        if absent:
            warnings.warn(
                f"core metabolites not in this CSV, so not reported: {absent}. "
                f"Present: {wanted}.",
                RuntimeWarning,
                stacklevel=2,
            )
        if not wanted:
            raise ValueError(
                f"none of the core metabolites {CORE_METABOLITES!r} are in this "
                f"CSV; its metabolites are {available!r}"
            )
    elif config.metabolite_set == "alt":
        if not config.alt_metabolites:
            raise ValueError("metabolite_set='alt' but alt_metabolites is empty")
        # Alt names are user-typed, so match case-insensitively and resolve to the
        # CSV's canonical casing.
        canonical = {}
        for name in available:
            canonical.setdefault(name.strip().casefold(), name)
        wanted = []
        missing = []
        for requested in config.alt_metabolites:
            match = canonical.get(requested.strip().casefold())
            if match is None:
                missing.append(requested)
            else:
                wanted.append(match)
        if missing:
            raise ValueError(f"requested metabolites not in CSV: {missing}")
    else:  # "all"
        wanted = [m for m in available if m != denom]

    missing = [m for m in wanted if m not in available]
    if missing:
        raise ValueError(f"requested metabolites not in CSV: {missing}")
    # Never report the denominator against itself.
    return [m for m in wanted if m != denom]


def metabolite_frame(long: pd.DataFrame, metabolite: str) -> pd.DataFrame:
    """Return value/sd/ratio for one metabolite, indexed by ``mask_value``."""
    sub = long[long["metabolite"] == metabolite]
    if sub.empty:
        raise ValueError(f"metabolite {metabolite!r} not found in table")
    return (
        sub.set_index("mask_value")[["value", "sd", "ratio"]].sort_index()
    )
