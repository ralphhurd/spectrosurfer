"""Estimated MRSI concentrations from a water-scaled SVS tCr anchor.

MRSI has no water reference of its own, so its regional results are ratios to
tCr (``Cre+PCr``). When the same session has single-voxel spectra (water-scaled,
TE-matched), a voxel's apparent tCr turns those ratios into estimated mM:

    conc_af_est(M) = ratio_af(M) x tCr_af(anchor)        # apparent, same TE
    conc_mM_est(M) = conc_af_est(M) / exp(-TE / T2_M)     # as the SVS table

with the same T2 rules as ``conc_mM_af`` in the SVS table (literature T2, else the
assumed T2; sums are the sum of their parts; MM/lipids blank).

**Which anchor** (RH, 2026-09-29, after ``GUI_output/tcr_anchor_check``):

* the MRSI ``acc`` region uses the session's ACC voxel -- the matched voxel, found
  by composition (>= 25 % ``acc``, :data:`MATCH_MIN_FRACTION`);
* every other region, and ``acc`` when there is no usable ACC voxel, uses the
  **session mean** of the quality-passing cortical SVS voxels.

Cortical MRSI only for now: the subcortical single voxels are the problem the
focal subcortical MRSI was acquired to get around. A GM/WM tissue model was tried
and did not beat the plain mean (voxel-to-voxel scatter in water-scaled tCr, ~18 %,
swamps any GM/WM difference). Against held-out SVS voxels (13 sessions,
``GUI_output/tcr_anchor_check/validate_built.py``): robust SD 3-9 % with the matched
ACC voxel (tNAA and tCho read ~8 % low), 8-21 % with the session mean.

Columns added to ``<scan>_regional_results.csv`` and ``_all.csv``:
``conc_mM_est``, ``conc_mM_source`` (T2 source), ``anchor`` (which voxel or mean)
and ``anchor_tCr_mM`` (that anchor's SVS ``Cre+PCr`` ``conc_mM_af``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .relaxation import is_macromolecule_or_lipid, metabolite_factor_or_assumed

TCR = "Cre+PCr"
#: MRSI regions that can have a matched single voxel. A voxel is the region's
#: match when its composition CSV puts at least MATCH_MIN_FRACTION of it in that
#: region (RH, 2026-09-29) -- by what the box contains, not by what the series was
#: called. Across the 17 local studies the ACC voxels are 27-39 % ``acc`` and every
#: other voxel is under 3 %.
MATCHED_REGIONS = ("acc",)
MATCH_MIN_FRACTION = 0.25
ANCHOR_COLUMNS = ("conc_mM_est", "conc_mM_source", "anchor", "anchor_tCr_mM")
#: TE (ms) within which an SVS voxel counts as matching the MRSI acquisition.
TE_TOLERANCE_MS = 1.0


@dataclass(frozen=True)
class Anchor:
    label: str          # e.g. "svs15 SV ACC sLASER 30 (matched)"
    tcr_af: float       # apparent (water-scaled, T2-uncorrected) tCr
    tcr_mM: float       # the same voxel(s)' Cre+PCr conc_mM_af


def study_of(scan_id: str, out_root: Path | None = None) -> str:
    """The SVS table's scan id for an MRSI scan: ``testcsi25`` from ``testcsi25_14``.

    MRSI scans are ``<study>_<series>``, ``<study>_<series>_<pass>`` for a repeat,
    or plain ``<study>`` for a study with one MRSI. Given ``out_root``, the first of
    those prefixes with a ``<prefix>_svs_results.csv`` wins; without it (or with no
    match), one trailing ``_<number>`` is dropped.
    """
    candidates = [scan_id]
    head = scan_id
    while True:
        head, _, tail = head.rpartition("_")
        if not (head and tail.isdigit()):
            break
        candidates.append(head)
    if out_root is not None:
        for c in candidates:
            if (Path(out_root) / f"{c}_svs_results.csv").is_file():
                return c
    return candidates[1] if len(candidates) > 1 else scan_id


def svs_voxels_path(out_root: Path, study: str) -> Path:
    return Path(out_root) / f"{study}_svs_voxels.csv"


def write_svs_voxels(out_root: Path, study: str, geometries: dict, classes: dict) -> Path:
    """``<study>_svs_voxels.csv``: each voxel's series description and TE."""
    rows = [{"structure": f"svs{series}", "series_desc": g.series_desc,
             "te_ms": g.te_ms, "acquisition_class": classes.get(f"svs{series}") or ""}
            for series, g in geometries.items()]
    path = svs_voxels_path(out_root, study)
    pd.DataFrame(rows, columns=["structure", "series_desc", "te_ms",
                                "acquisition_class"]).to_csv(path, index=False)
    return path


def session_anchors(out_root: Path, study: str, te_ms: float
                    ) -> tuple[dict[str, Anchor], Anchor | None]:
    """``({region: matched anchor}, session-mean anchor)`` for one study.

    Only quality-passing, water-scaled cortical voxels at the MRSI's TE count.
    """
    results = Path(out_root) / f"{study}_svs_results.csv"
    voxels = svs_voxels_path(out_root, study)
    if not (results.is_file() and voxels.is_file() and math.isfinite(te_ms)):
        return {}, None
    svs = pd.read_csv(results)
    tcr = svs[(svs["metabolite"] == TCR) & svs["structure"].astype(str).str.startswith("svs")]
    info = pd.read_csv(voxels).set_index("structure")
    usable = []
    for _, row in tcr.iterrows():
        s = row["structure"]
        if s not in info.index or not _passes(row.get("quality_pass", True)):
            continue
        v = info.loc[s]
        if v["acquisition_class"] != "cortical" or abs(float(v["te_ms"]) - te_ms) > TE_TOLERANCE_MS:
            continue
        if not (math.isfinite(row.get("conc_af", math.nan))
                and math.isfinite(row.get("conc_mM_af", math.nan))):
            continue
        usable.append((s, str(v["series_desc"]), float(row["conc_af"]), float(row["conc_mM_af"])))
    if not usable:
        return {}, None
    matched = {}
    for region in MATCHED_REGIONS:
        fracs = [(region_fraction(out_root, study, u[0], region), u) for u in usable]
        fracs = [(f, u) for f, u in fracs if f >= MATCH_MIN_FRACTION]
        if fracs:
            f, hit = max(fracs, key=lambda fu: fu[0])
            matched[region] = Anchor(f"{hit[0]} {hit[1]} ({f:.0%} {region}, matched)",
                                     hit[2], hit[3])
    n = len(usable)
    mean = Anchor(f"session mean of {n} cortical SVS",
                  sum(u[2] for u in usable) / n, sum(u[3] for u in usable) / n)
    return matched, mean


def region_fraction(out_root: Path, study: str, structure: str, region: str) -> float:
    """``region``'s fraction of an SVS voxel, from ``<study>_<svsN>_composition.csv``."""
    path = Path(out_root) / f"{study}_{structure}_composition.csv"
    try:
        comp = pd.read_csv(path)
    except (OSError, ValueError):
        return 0.0
    hit = comp.loc[comp["region"] == region, "fraction"]
    try:
        return float(hit.iloc[0]) if len(hit) else 0.0
    except ValueError:
        return 0.0


def _passes(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "1.0")


def estimate(frame_all: pd.DataFrame, te_ms: float, matched: dict[str, Anchor],
             mean: Anchor | None) -> pd.DataFrame:
    """The anchor columns for every (structure, metabolite) row of ``frame_all``."""
    out = []
    ratio = {(r.structure, r.metabolite): r.ratio_af for r in frame_all.itertuples()}

    def single(region, metab, anchor):
        r = ratio.get((region, metab), math.nan)
        factor, source = metabolite_factor_or_assumed(metab, te_ms)
        if factor is None or not math.isfinite(r):
            return math.nan, ""
        return r * anchor.tcr_af / factor, source

    for region, metab in ratio:
        anchor = matched.get(region, mean)
        row = {"structure": region, "metabolite": metab, "conc_mM_est": math.nan,
               "conc_mM_source": "", "anchor": "", "anchor_tCr_mM": math.nan}
        if anchor is not None and not is_macromolecule_or_lipid(metab):
            parts = metab.split("+")
            if len(parts) > 1 and all((region, p) in ratio for p in parts):
                vals = [single(region, p, anchor) for p in parts]
                if all(math.isfinite(v) for v, _ in vals):
                    row["conc_mM_est"] = sum(v for v, _ in vals)
                    row["conc_mM_source"] = ("sum (assumed T2)" if any(
                        s == "assumed T2" for _, s in vals) else "sum")
            elif len(parts) == 1:
                row["conc_mM_est"], row["conc_mM_source"] = single(region, metab, anchor)
            if math.isfinite(row["conc_mM_est"]):
                row["anchor"], row["anchor_tCr_mM"] = anchor.label, round(anchor.tcr_mM, 2)
        out.append(row)
    est = pd.DataFrame(out, columns=["structure", "metabolite", *ANCHOR_COLUMNS])
    est["conc_mM_est"] = est["conc_mM_est"].astype(float).round(2)
    return est


def mrsi_te_ms(out_root: Path, scan_id: str) -> float:
    path = Path(out_root) / f"{scan_id}_recon_manifest.json"
    try:
        te = json.loads(path.read_text())["acquisition"].get("te_ms")
        return float(te) if te is not None else math.nan
    except (OSError, KeyError, ValueError, TypeError):
        return math.nan


def anchor_scan(out_root: Path, scan_id: str) -> str:
    """(Re)write the anchor columns of one MRSI scan's regional tables.

    Idempotent. Rows of a subcortical scan, or of a scan with no usable anchor,
    get the columns blank -- so a stale estimate never survives a change. Returns
    a one-line note for the log.
    """
    out_root = Path(out_root)
    core_path = out_root / f"{scan_id}_regional_results.csv"
    all_path = out_root / f"{scan_id}_regional_results_all.csv"
    if not core_path.is_file():
        return f"{scan_id}: no regional results"
    frames = {p: pd.read_csv(p) for p in (core_path, all_path) if p.is_file()}
    source = frames.get(all_path, frames[core_path])
    cls = str(source["quality_class"].iloc[0]) if "quality_class" in source and len(source) else ""
    te = mrsi_te_ms(out_root, scan_id)
    matched, mean = ({}, None)
    if cls.startswith("cortical"):
        matched, mean = session_anchors(out_root, study_of(scan_id, out_root), te)
    est = estimate(source.drop(columns=[c for c in ANCHOR_COLUMNS if c in source]),
                   te, matched, mean)
    for path, frame in frames.items():
        frame = frame.drop(columns=[c for c in ANCHOR_COLUMNS if c in frame])
        frame.merge(est, on=["structure", "metabolite"], how="left").to_csv(path, index=False)
    if not cls.startswith("cortical"):
        return f"{scan_id}: no SVS anchor ({cls or 'unclassified'} scan; cortical only)"
    if mean is None:
        study = study_of(scan_id, out_root)
        if not (out_root / f"{study}_svs_results.csv").is_file():
            why = f"no single-voxel results for {study}"
        elif not math.isfinite(te):
            why = "no TE in the recon manifest"
        else:
            why = "no quality-passing cortical SVS at this TE"
        return f"{scan_id}: no SVS anchor ({why})"
    used = ", ".join(f"{r} <- {a.label}" for r, a in matched.items())
    return f"{scan_id}: conc_mM_est from {used + '; ' if used else ''}others <- {mean.label}"


def anchor_study(out_root: Path, study: str) -> list[str]:
    """Anchor every MRSI scan of ``study`` in ``out_root`` (after an SVS run)."""
    notes = []
    paths = sorted(Path(out_root).glob(f"{study}_*regional_results.csv"))
    for path in paths:
        scan_id = path.name[: -len("_regional_results.csv")]
        if study_of(scan_id, out_root) == study:
            notes.append(anchor_scan(out_root, scan_id))
    return notes
