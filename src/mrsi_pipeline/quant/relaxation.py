"""Literature 3T relaxation constants and the tissue-water scaling model.

Absolute water-referenced quantification follows Gasparovic et al., *MRM* 55:1219
(2006): the unsuppressed water in a voxel is a mixture of grey matter, white
matter and CSF, each with its own visible-water content and relaxation, and the
metabolites live only in the parenchyma (GM+WM), not the CSF. Expressed in
LCModel's ``WCONC``/``ATTH2O`` (water side) with ``ATTMET=1`` and a per-metabolite
post-correction (metabolite side), the Gasparovic tissue-water concentration is::

    R^w_t = (1 - e^{-TR/T1^w_t}) * e^{-TE/T2^w_t}          # water, per tissue t
    WCONC  = PURE_WATER_MM * sum_t f_t d_t / (1 - f_csf)   # fully-relaxed visible water
    ATTH2O = sum_t f_t d_t R^w_t / sum_t f_t d_t            # signal-weighted water attenuation
    Conc_M = (S_M / S_W) * WCONC * ATTH2O                   # LCModel output (apparent, ATTMET=1)
    conc_mM(M) = Conc_M / R^m_M,  R^m_M = e^{-TE/T2^m}       # T2 only — see metabolite_factor

The ``(1 - f_csf)`` factor puts the metabolite concentration on a *parenchymal*
basis (per unit tissue that actually holds metabolites), which is the standard
CSF-corrected concentration.

**Why the metabolite side is a post-correction, not ``ATTMET``.** LCModel accepts
a single ``ATTMET`` for all metabolites, but NAA, Cr and Cho have quite different
3T T2, so one value would bias their ratios. Leaving ``ATTMET=1`` keeps the fit's
relative areas clean, and dividing each metabolite by its own relaxation factor
afterwards (:func:`metabolite_factor`) gives a correct per-metabolite correction.

The constants below are literature point estimates, gathered here so they are easy
to find and to override. They are *assumptions*, not measurements from the scan.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

#: Pure water molar concentration, mmol/L (of water *molecules*, ~55.5 M at body
#: temperature). LCModel's own ``WCONC`` default of 35880 is ~0.646 * this, i.e.
#: it assumes a 64.6 %-water (white-matter-like) voxel; deriving WCONC from tissue
#: content reproduces that default for pure WM (0.65 * 55556 = 36111).
PURE_WATER_MM = 55556.0

#: Visible water content by tissue, as a fraction of pure water (Gasparovic 2006,
#: Table 1 / Ernst 1993). Volume fraction of NMR-visible water in each tissue.
WATER_DENSITY: dict[str, float] = {
    "gm": 0.78,
    "wm": 0.65,
    "csf": 0.97,
}

#: Water (T1, T2) in ms at 3 T, per tissue. WM/GM from Wansapura 1999 (T2) and
#: Stanisz 2005 (T1); CSF long and only weakly attenuating at short TE (Piechnik
#: 2009 / Lu 2005). The exact CSF T2 barely matters here: at TE 30 ms,
#: e^{-30/1442} = 0.98.
WATER_RELAX_3T: dict[str, tuple[float, float]] = {
    "gm": (1331.0, 99.0),
    "wm": (832.0, 69.0),
    "csf": (3817.0, 1442.0),
}

#: Metabolite (T1, T2) in ms at 3 T, keyed by LCModel output name. Values are
#: pooled point estimates from Mlynarik 2001, Traber 2004 and Wyss 2018 (all 3 T),
#: except creatine (Deelchand 2018 LASER; see METAB_T2_GROUPS); the
#: singlets (NAA, creatine, choline) are well determined, the coupled spins
#: (Glu/Gln, myo-inositol) less so. A metabolite absent from this table is left
#: uncorrected (its factor is reported as NaN so the omission is visible, never a
#: silent 1.0) — that is deliberate for the macromolecule/lipid components and for
#: spins (GABA, GSH, Glc, Tau...) whose 3T T2 is too uncertain to publish.
#:
#: ⚠️ Keys must match the **basis's** metabolite names exactly. Our sLASER basis
#: writes creatine ``Cre``, choline ``Pch``, myo-inositol ``MYO``; the generic
#: spellings (``Cr``, ``PCh``, ``Ins``, ``Cho``, ``Glx``) are kept as aliases so
#: the table also serves other bases.
METAB_RELAX_3T: dict[str, tuple[float, float]] = {
    "NAA": (1470.0, 295.0),
    "NAAG": (1470.0, 295.0),
    # creatine: CH3 (3.0 ppm) T2 from Deelchand 2018 (LASER, 3 T) -- the factor
    # itself combines CH3 and CH2, see METAB_T2_GROUPS
    "Cre": (1460.0, 195.0),
    "Cr": (1460.0, 195.0),
    "PCr": (1460.0, 195.0),
    # choline
    "GPC": (1300.0, 207.0),
    "Pch": (1300.0, 207.0),
    "PCh": (1300.0, 207.0),
    "Cho": (1300.0, 207.0),
    # myo-inositol
    "MYO": (1010.0, 197.0),
    "Ins": (1010.0, 197.0),
    # glutamate / glutamine
    "Glu": (1270.0, 180.0),
    "Gln": (1270.0, 180.0),
    "Glx": (1270.0, 180.0),
    "Lac": (1500.0, 250.0),
}

#: Metabolites whose groups relax differently: ``((protons, T2 ms), ...)``. The T2
#: factor is then the proton-weighted signal remaining,
#: ``sum(n_i e^{-TE/T2_i}) / sum(n_i)`` -- the whole molecule's signal loss, since
#: LCModel fits one amplitude to both groups of the basis spectrum.
#:
#: Creatine (RH, 2026-09-30): Deelchand et al. 2018 (MRM 79:1260, Table 1), LASER at
#: 3 T in prefrontal cortex, n = 5 -- chosen because LASER's adiabatic refocusing
#: matches our sLASER: CH3 (3.0 ppm) 195 +/- 6 ms, CH2 (3.9 ppm) 161 +/- 6 ms. PRESS
#: in the same subjects gave 175 / 128 ms; the previous pooled value was 152 ms.
#: At TE 30 the factor is 0.846 (effective T2 ~180 ms): tCr mM x1.181 (was x1.218).
#: Other metabolites keep their pooled values (tCr only, RH's choice).
METAB_T2_GROUPS: dict[str, tuple[tuple[int, float], ...]] = {
    "Cre": ((3, 195.0), (2, 161.0)),
    "Cr": ((3, 195.0), (2, 161.0)),
    "PCr": ((3, 195.0), (2, 161.0)),
}


def _t2_factor(name: str, t2_ms: float, te_ms: float) -> float:
    """``e^{-TE/T2}``, or the proton-weighted sum for a multi-group metabolite."""
    groups = METAB_T2_GROUPS.get(name)
    if groups:
        total = sum(n for n, _ in groups)
        return sum(n * math.exp(-te_ms / t2) for n, t2 in groups) / total
    return math.exp(-te_ms / t2_ms)


#: T2 (ms) assumed for a metabolite the table does not list (GABA, GSH, Tau, Gly,
#: Glc, ...), so every metabolite gets a conc_mM estimate (collaborator request,
#: 2026-09-29). The median of the table's DISTINCT metabolite T2s (aliases not
#: double-counted) -- about 200 ms. At TE 30 ms the whole correction is ~15 %, so a
#: T2 wrong by half moves the estimate by ~7 %. Every value it produces is marked
#: "assumed T2" in the results, never silent.
ASSUMED_T2_MS: float = float(statistics.median(
    {t2 for _t1, t2 in METAB_RELAX_3T.values()}))


def is_macromolecule_or_lipid(name: str) -> bool:
    """MM / lipid components and their sums, and LCModel's -CrCH2 correction term.

    These are LCModel's own simulated baseline components, not metabolites with a
    concentration in mM, so they never get conc_mM.
    """
    parts = name.split("+")
    return name.startswith("-") or any(p.startswith(("MM", "Lip")) for p in parts)


def metabolite_factor_or_assumed(name: str, te_ms: float) -> tuple[float | None, str]:
    """``(factor, source)``: the literature T2 factor, else the assumed-T2 one.

    ``source`` is ``"literature"`` or ``"assumed T2"``; MM/lipid names give
    ``(None, "")``. Sums are not handled here -- they are summed from their parts.
    """
    if is_macromolecule_or_lipid(name):
        return None, ""
    relax = METAB_RELAX_3T.get(name)
    if relax is not None:
        return _t2_factor(name, relax[1], te_ms), "literature"
    return math.exp(-te_ms / ASSUMED_T2_MS), "assumed T2"


#: Tissue classes the water model knows relaxation and density for. ``gm`` from
#: the segmentation already folds in subcortical grey (see
#: ``segmentation/project.py``), so ``subcort`` must NOT be added again.
_TISSUES = ("gm", "wm", "csf")
#: Tumor classes from a hand-drawn ROI (``segmentation.tumor``), which override
#: FastSurfer so they are disjoint from gm/wm/csf. Their water content comes from
#: the ROI's sidecar (``DEFAULT_TUMOR_WATER`` unless edited) -- assumptions, not
#: measurements. ⚠️ They count as parenchyma in the ``(1 - f_csf)`` denominator,
#: necrosis included: a necrotic core holds little metabolite, so a voxel that is
#: mostly necrotic reports diluted concentrations rather than CSF-corrected ones.
_TUMOR_TISSUES = ("tumor_enh", "tumor_nec", "tumor_edema")


def relax_att(t1_ms: float, t2_ms: float, te_ms: float, tr_ms: float) -> float:
    """Signal fraction remaining after T1 saturation and T2 decay.

    ``(1 - e^{-TR/T1}) * e^{-TE/T2}``. A fully-relaxed, TE-0 acquisition returns
    1.0; either mechanism only attenuates.
    """
    sat = 1.0 - math.exp(-tr_ms / t1_ms) if t1_ms > 0 else 1.0
    decay = math.exp(-te_ms / t2_ms) if t2_ms > 0 else 1.0
    return sat * decay


@dataclass(frozen=True)
class WaterScale:
    """LCModel water-scaling inputs derived from a voxel's tissue composition."""

    wconc: float   #: fully-relaxed visible-water concentration, mM (parenchymal basis)
    atth2o: float  #: signal-weighted mean water attenuation (0..1)
    #: The GM/WM/CSF fractions actually used, after normalising over the three
    #: tissues. Kept for provenance / the run log.
    fractions: dict[str, float]
    #: True when the composition covered little of the box (poor segmentation
    #: overlap) and the normalisation is therefore unreliable.
    low_coverage: bool = False


#: Below this GM+WM+CSF coverage of the box, the tissue normalisation is shaky
#: and the caller is warned.
MIN_TISSUE_COVERAGE = 0.5


def water_scaling(fractions: dict[str, float], te_ms: float, tr_ms: float,
                  tumor_water: dict[str, float] | None = None) -> WaterScale:
    """Tissue-weighted ``WCONC``/``ATTH2O`` for one voxel (Gasparovic 2006).

    ``fractions`` are the composition tokens from
    :func:`mrsi_pipeline.svs.compose.compose` — ``gm``/``wm``/``csf`` are read and
    renormalised to sum to 1 (the rest of the box is skull/air, which carries no
    water-reference signal). CSF is included in the water reference but excluded
    from the metabolite basis via the ``(1 - f_csf)`` denominator.

    Tumor classes (``tumor_enh``/``tumor_nec``/``tumor_edema``) join the mixture
    when present, with water content ``tumor_water`` (default
    ``segmentation.tumor.DEFAULT_TUMOR_WATER``). A voxel without them gives exactly
    the three-tissue result.
    """
    tissues = _TISSUES + tuple(t for t in _TUMOR_TISSUES
                               if float(fractions.get(t, 0.0) or 0.0) > 0.0)
    raw = {t: max(0.0, float(fractions.get(t, 0.0))) for t in tissues}
    total = sum(raw.values())
    if total <= 0.0:
        # No tissue at all: fall back to a white-matter voxel so scaling is defined.
        return _fallback_scale(te_ms, tr_ms)
    f = {t: raw[t] / total for t in tissues}

    dens = dict(WATER_DENSITY)
    if len(tissues) > len(_TISSUES):
        from ..segmentation.tumor import DEFAULT_TUMOR_WATER
        dens.update(DEFAULT_TUMOR_WATER)
        dens.update(tumor_water or {})
    weight = {t: f[t] * dens[t] for t in tissues}          # f_t d_t
    denom = sum(weight.values())
    # 🔑 ATTH2O = 1, matching cpb-mrs (RH). The acquired water reference is taken
    # at face value rather than being corrected back to a fully-relaxed signal —
    # the same convention cpb uses with its calibrated WCONC (44000 = 88 M protons,
    # ATTH2O=ATTMET=1) on this shared 37 °C sLASER basis. Applying an explicit water
    # relaxation attenuation here double-counted what that calibration already holds
    # and pulled the absolute concentrations ~1.5× low. WATER_RELAX_3T is kept for
    # reference/QC but is no longer used to scale the water.
    atth2o = 1.0

    parenchyma = 1.0 - f["csf"]
    if parenchyma <= 1e-3:
        # An essentially all-CSF voxel has no metabolites to normalise to;
        # report the water content undivided and let the caller flag it.
        wconc = PURE_WATER_MM * denom
    else:
        wconc = PURE_WATER_MM * denom / parenchyma

    return WaterScale(wconc=wconc, atth2o=atth2o, fractions=f,
                      low_coverage=total < MIN_TISSUE_COVERAGE)


def _fallback_scale(te_ms: float, tr_ms: float) -> WaterScale:
    """A pure white-matter voxel — the scale to use when segmentation is absent.

    WM is the conventional default (LCModel's own ``WCONC`` default assumes it),
    and it is the least surprising choice for an unlabelled voxel.
    """
    f = {"gm": 0.0, "wm": 1.0, "csf": 0.0}
    d = WATER_DENSITY["wm"]
    return WaterScale(wconc=PURE_WATER_MM * d, atth2o=1.0, fractions=f,
                      low_coverage=True)


def fallback_scaling(te_ms: float, tr_ms: float) -> WaterScale:
    """Public alias: the WM-default water scale for voxels with no segmentation."""
    return _fallback_scale(te_ms, tr_ms)


def metabolite_factor(name: str, te_ms: float, tr_ms: float) -> float | None:
    """T2 relaxation factor ``e^{-TE/T2}`` for one metabolite, or ``None``.

    Divide LCModel's concentration by this to correct for metabolite T2 decay.
    ``None`` means the metabolite has no 3T literature T2 here and must be left
    uncorrected rather than silently divided by 1.

    🔑 **T2 only — no T1 saturation term — to stay consistent with the water
    reference.** The water is scaled at ``ATTH2O=1`` (taken at face value, no T1/T2
    correction, the cpb-mrs convention on this basis), so correcting the metabolites
    for T1 saturation against an *uncorrected* water double-counts and over-boosts
    the concentrations (it inflated tNAA ~1.3x). Water and metabolites are acquired
    at the same TR, so their T1 saturations largely cancel in the ratio; the
    residual is the T2 difference, which this corrects. ``tr_ms`` is accepted for
    API symmetry but unused. At TE 30 ms this correction is small (~10 %).
    """
    relax = METAB_RELAX_3T.get(name)
    if relax is None:
        return None
    return _t2_factor(name, relax[1], te_ms)
