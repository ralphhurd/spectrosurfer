"""Sub-voxel quality gating.

All gates follow the workbook conventions: a sub-voxel passes when its metabolite
CRLB and the denominator CRLB are strictly below their limits, and (optionally)
the gray-matter fraction exceeds ``gm_min``. The ``999`` ``%SD`` sentinel fails
the CRLB gate automatically.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..io.config import QUALITY_GATE_MODES, QUALITY_PRESETS, Gates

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


# --- spectral-quality gate on fitted spectra --------------------------------
#
# Unlike the gates above (per SUB-VOXEL, before combining), this judges a
# FITTED spectrum -- a regional MRSI sum or a single voxel -- by LCModel's own
# FWHM and S/N, which are concentration-independent (§3.2, Kreis). A failing
# spectrum is FLAGGED on every row (quality_pass / quality_note), never blanked:
# the linewidth and S/N describe the whole fit, not one metabolite, and the
# values stay for the reader to judge (collaborator feedback, 2026-09-29; until
# then a failing fit's values were blanked).

_SUBCORTICAL_WORDS = {"subcort", "bg", "put", "pal", "ins", "thal", "caud", "hc", "hippo",
                      "amyg", "striatum"}
_SUBCORTICAL_STEMS = ("subcort", "thalam", "caudat", "putam", "pallid", "insul",
                      "hippo", "amygd", "basal", "striat")
_CORTICAL_WORDS = {"acc", "racc", "dacc", "pgacc", "sgacc", "pcc", "dlpfc", "mpfc", "pfc", "occ"}
_CORTICAL_STEMS = ("cortic", "frontal", "cingul", "occipit", "pariet", "precun")


def acquisition_class(series_desc: str) -> str | None:
    """``"cortical"`` / ``"subcortical"`` from a series description, else None.

    MRSI protocols say so outright ("MRSI Cortical ...", "L_Subcort_..."); single
    voxels name their target ("SV ACC", "SV L Thalamus", "SV R BG CHESS").
    "Subcort" is tested first because it contains "cort". Words split on
    anything but letters, so a size run into a name ("BG18cubed") still reads.
    Test/phantom acquisitions ("slaser_null_csf", "13x13_in...") stay None.
    """
    d = (series_desc or "").lower()
    words = set(re.split(r"[^a-z]+", d))
    if "subcort" in d or words & _SUBCORTICAL_WORDS or any(s in d for s in _SUBCORTICAL_STEMS):
        return "subcortical"
    if words & _CORTICAL_WORDS or any(s in d for s in _CORTICAL_STEMS):
        return "cortical"
    return None


def freq_dir_warning(freq_dir: int | None, series_desc: str) -> str | None:
    """A warning for a SUBCORTICAL MRSI acquired with the phase/frequency swap.

    GE ``rhi_freq_dir`` 1 changes which physical axis each refocusing pulse and
    its crushers act on, and so how well the unwanted echo from the intersection
    of two transition bands is spoiled. Subcortically, the high-order shim pushes
    water out of the suppression stop band into 3-4 ppm, and the swapped scans
    carry a long-lived, noise-like 3-4 ppm artifact (RH, 2026-11-29; Hurd,
    "Artifacts and pitfalls in MR spectroscopy", Fig. 3.3). Measured on the final
    sub-voxels -- late (200-700 ms) high-passed 3-4 ppm power over noise, worst
    quarter: testcsi46_4/5/6 9-11 against 2 for the same session's unswapped
    46_12-14; 48_4 6.6 against 2.0 for 48_6; unswapped subcortical median 2.0.
    ACDC-shimmed scans push less water out of band and can score low anyway.

    The recon itself is orientation-correct either way
    (:func:`mrsi_pipeline.recon.spatial.reorient_freq_dir`); this is about the
    acquisition. The subcortical protocol should use freq_dir 2.
    """
    if freq_dir != 1 or acquisition_class(series_desc) != "subcortical":
        return None
    return ("freq_dir 1 (phase/frequency swap) on a subcortical acquisition: expect a "
            "long-lived, noise-like 3-4 ppm artifact from poorly spoiled out-of-band "
            "water; the subcortical protocol should use freq_dir 2")


def quality_thresholds(gates: Gates, acq_class: str | None
                       ) -> tuple[float | None, float | None, str] | None:
    """``(max_fwhm_ppm, min_snr, label)`` for one fit, or None when the gate is off.

    Order: ``off`` -> None; a forced class; else the acquisition's own class; an
    UNCLASSIFIED acquisition gets the looser subcortical thresholds (and says
    so in its label). Explicit ``max_fwhm_ppm`` / ``min_snr`` override the preset.
    """
    mode = gates.quality_gate
    if mode not in QUALITY_GATE_MODES:
        raise ValueError(f"quality_gate must be one of {QUALITY_GATE_MODES}, not {mode!r}")
    if mode == "off":
        return None
    if mode in QUALITY_PRESETS:
        cls, label = mode, f"{mode} (forced)"
    else:
        cls = acq_class or "subcortical"
        label = acq_class or "unclassified->subcortical"
    max_fwhm, min_snr = QUALITY_PRESETS[cls]
    if gates.max_fwhm_ppm is not None:
        max_fwhm = gates.max_fwhm_ppm
    if gates.min_snr is not None:
        min_snr = gates.min_snr
    return max_fwhm, min_snr, label


def spectrum_failures(fwhm: float, snr: float, max_fwhm: float | None,
                      min_snr: float | None) -> list[str]:
    """Why a fitted spectrum fails, or ``[]``. A missing FWHM/S/N fails."""
    why = []
    if max_fwhm is not None:
        if not np.isfinite(fwhm):
            why.append("no FWHM reported")
        elif fwhm >= max_fwhm:
            why.append(f"FWHM {fwhm:.3f} >= {max_fwhm:g}")
    if min_snr is not None:
        if not np.isfinite(snr):
            why.append("no S/N reported")
        elif snr < min_snr:
            why.append(f"S/N {snr:g} < {min_snr:g}")
    return why


def apply_spectrum_gate(frame: pd.DataFrame, gates: Gates, classes
                        ) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Flag the fits whose spectrum fails; return ``(frame, [(structure, why)])``.

    ``frame`` is a results table with ``structure``, ``fwhm_af`` and ``snr_af``
    (``lcmodel.regional.summary_frame``). ``classes`` is the acquisition class
    (one for an MRSI scan) or a ``{structure: class}`` mapping (SVS voxels, each
    its own acquisition). Adds ``quality_class``, ``quality_pass`` and
    ``quality_note``; values are never changed. With the gate off, returns
    ``frame`` untouched and adds nothing, so outputs are byte-identical to an
    ungated run.
    """
    if gates.quality_gate == "off" or frame.empty:
        return frame, []
    out = frame.copy()
    labels, passes, notes, flagged = [], [], [], {}
    for row in out.itertuples(index=False):
        cls = classes.get(row.structure) if isinstance(classes, dict) else classes
        max_fwhm, min_snr, label = quality_thresholds(gates, cls)
        why = spectrum_failures(float(row.fwhm_af), float(row.snr_af), max_fwhm, min_snr)
        labels.append(label)
        passes.append(not why)
        notes.append("; ".join(why))
        if why:
            flagged[row.structure] = f"{label}: " + "; ".join(why)
    out["quality_class"] = labels
    out["quality_pass"] = passes
    out["quality_note"] = notes
    return out, list(flagged.items())


#: The spectrum gate's verdict, kept as the LAST columns of a regional table.
QUALITY_COLUMNS = ("quality_class", "quality_pass", "quality_note")


def quality_last(frame):
    """``frame`` with the quality columns moved to the end.

    Later steps (the tCr anchor, the multi-echo GRE measures) append columns
    after the gate's, which left the verdict stranded mid-table. Every writer of
    a regional table calls this, so the verdict always closes the row.
    """
    q = [c for c in QUALITY_COLUMNS if c in frame]
    return frame[[c for c in frame.columns if c not in q] + q]
