"""Tissue-resolved truth: pure grey and white matter from two regional truths.

The ideal ACC and wm75 truths (``~/Desktop/truth/ideal_{acc,wm75}.COORD``,
five-session averages, GSSG omitted) are each a mixture. With their regions'
tissue fractions (grey share of tissue ``g = gm / (gm + wm)``), every metabolite
and the non-metabolite composite is unmixed by a 2x2 linear solve:

    c_acc  = g_acc  * GM + (1 - g_acc)  * WM
    c_wm75 = g_wm75 * GM + (1 - g_wm75) * WM

in each region's own **mM per tissue volume**: ratio to tCr x the region's tCr
(the SVS anchor carried to its tissue mix, GM/WM tCr 1.3 -- the same rule as
``quant/anchor``). The composite is unmixed the same way, as a curve on the
shared ppm axis in tCr-normalised units x that tCr, so a voxel of any GM/WM mix
gets a matching non-metabolite part. :func:`remix` is the inverse and the test.

CSF carries no metabolite signal (water only, via the CSF pool model).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..sim.coord import read_coord
from ..sim.truth import truth_from_coord


@dataclass
class TissueTruth:
    """Metabolite mM (per tissue volume) and a composite curve, on ``ppm``."""

    ppm: np.ndarray
    mM: dict[str, float]
    composite: np.ndarray                     # mM-equivalent spectral units
    unit_curves: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    clipped: list[str] = field(default_factory=list)


def region_truth(coord_path, tcr_mm: float) -> TissueTruth:
    """A regional truth in that region's mM (ratios to tCr x its tCr)."""
    t = truth_from_coord(read_coord(coord_path))
    tcr = t.amplitudes["Cre"] + t.amplitudes["PCr"]
    scale = tcr_mm / tcr
    return TissueTruth(ppm=np.asarray(t.ppm), mM={m: a * scale for m, a in t.amplitudes.items()},
                       composite=np.asarray(t.composite) * scale, unit_curves=t.unit_curves)


def _on(ppm_to, ppm_from, y):
    o = np.argsort(ppm_from)
    return np.interp(ppm_to, np.asarray(ppm_from)[o], np.asarray(y)[o])


def unmix(a: TissueTruth, g_a: float, b: TissueTruth, g_b: float) -> tuple[TissueTruth, TissueTruth]:
    """(GM, WM) from two mixtures with grey shares ``g_a`` and ``g_b``.

    Negative unmixed concentrations (noise in a weakly determined metabolite)
    are clipped to 0 and listed in ``clipped``.
    """
    m = np.array([[g_a, 1 - g_a], [g_b, 1 - g_b]])
    if abs(np.linalg.det(m)) < 0.2:
        raise ValueError(f"grey shares {g_a:.2f} and {g_b:.2f} are too close to unmix")
    inv = np.linalg.inv(m)
    names = sorted(set(a.mM) | set(b.mM))
    gm, wm, clipped = {}, {}, []
    for n in names:
        x = inv @ np.array([a.mM.get(n, 0.0), b.mM.get(n, 0.0)])
        if (x < 0).any():
            clipped.append(n)
        gm[n], wm[n] = float(max(x[0], 0.0)), float(max(x[1], 0.0))
    comp_b = _on(a.ppm, b.ppm, b.composite)
    cg, cw = inv @ np.vstack([a.composite, comp_b])
    curves = {**b.unit_curves, **a.unit_curves}
    return (TissueTruth(a.ppm, gm, cg, curves, clipped),
            TissueTruth(a.ppm, wm, cw, curves, clipped))


def remix(gm: TissueTruth, wm: TissueTruth, g: float) -> TissueTruth:
    """The mixture with grey share ``g`` (the inverse of :func:`unmix`)."""
    mM = {n: g * gm.mM.get(n, 0.0) + (1 - g) * wm.mM.get(n, 0.0)
          for n in set(gm.mM) | set(wm.mM)}
    return TissueTruth(gm.ppm, mM, g * gm.composite + (1 - g) * wm.composite, gm.unit_curves)


def remix_parts(parts: list[tuple[TissueTruth, float]]) -> TissueTruth:
    """The mixture of several tissue truths by weight (normalised to their sum):
    the three-tissue (cortical GM, subcortical GM, WM) form of :func:`remix`."""
    tot = sum(w for _t, w in parts)
    parts = [(t, w / tot) for t, w in parts if w > 0]
    names = set().union(*(t.mM for t, _ in parts))
    mM = {n: sum(w * t.mM.get(n, 0.0) for t, w in parts) for n in names}
    first = parts[0][0]
    comp = sum(w * _on(first.ppm, t.ppm, t.composite) for t, w in parts)
    curves = {k: v for t, _ in reversed(parts) for k, v in t.unit_curves.items()}
    return TissueTruth(first.ppm, mM, comp, curves)


def tissue_tcr_check(gm: TissueTruth, wm: TissueTruth) -> float:
    """GM/WM tCr of the unmixed pair (the anchor rule assumes 1.3)."""
    t = lambda x: x.mM.get("Cre", 0.0) + x.mM.get("PCr", 0.0)  # noqa: E731
    return t(gm) / t(wm)
