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

**Tissue correction** (RH, 2026-09-29): tCr is higher in GM than WM, so the anchor
tCr is carried from the SVS voxel's tissue mix to the region's with

    f(gm') = 1 + (GM_WM_TCR_RATIO - 1) * gm',   gm' = gm / (gm + wm)
    tCr(region) = tCr(voxel) * f(region gm') / f(voxel gm')

(the session mean averages each voxel's WM-equivalent ``tCr / f``). The ratio is
fixed at :data:`GM_WM_TCR_RATIO` = 1.3: the MRSI sub-voxels themselves give 1.29
(IQR 1.21-1.38 over 24 cortical scans) once the smooth receive profile is fitted
out, matching the literature 1.2-1.3; a per-scan estimate was judged too noisy.
Fitting it from the SVS voxels alone had failed (their water-scaling scatter, ~18 %,
hid it). On held-out SVS voxels the tissue-corrected session mean cut the tCr RMS
error from 12.5 % to 9.0 % (``GUI_output/tcr_anchor_check/tissue_anchor_test.md``).

Cortical MRSI only for now: the subcortical single voxels are the problem the
focal subcortical MRSI was acquired to get around. **Simulated subcortical
studies** (RH, 2026-10-23) are the exception: a subcortical scan whose series
description marks it simulated (the word ``sim``, which the synthetic builders
add and no scanner protocol here uses) is anchored from the session's simulated
subcortical voxels the same way (``put`` matched at >= 25 %, else their mean;
voxel tissue factor from its gm/wm, subcortical GM being part of gm). In vivo
subcortical scans stay unanchored. The raw MRSI tCr amplitude is
NOT usable as an anchor: coil receive sensitivity dominates it (lateral regions read
1.3-1.8x acc; ``amp_test.md``).

Columns added to ``<scan>_regional_results.csv`` and ``_all.csv``:
``conc_af_est`` (apparent, T2-uncorrected -- what the regional PDF shows),
``conc_mM_est`` (T2-corrected), ``conc_mM_source`` (T2 source), ``anchor`` (which
voxel or mean, and the GM/WM ratio) and ``anchor_tCr_mM`` (the anchor's tCr, in mM,
carried to this region's tissue mix -- the tCr the region's estimates use).

**The regional PDFs on the same scale** (RH, 2026-09-30): each anchored region is
refitted with LCModel's ``FCALIB`` = conc_af_est(tCr) / the raw tCr amplitude, so its
Conc. column reads the estimated apparent mM (one factor per fit, so apparent, like
the single-voxel PDFs; conc_mM_est = that / the metabolite's T2 factor). The title
says so. Unanchored regions stay at FCALIB 1, arbitrary units. FCALIB only scales the
output: core metabolites, FWHM and S/N are unchanged, while near-degenerate lipid/MM
terms can move in the third decimal.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..segmentation.manual_roi import is_roi_token
from .relaxation import is_macromolecule_or_lipid, metabolite_factor_or_assumed

TCR = "Cre+PCr"
#: MRSI regions that can have a matched single voxel. A voxel is the region's
#: match when its composition CSV puts at least MATCH_MIN_FRACTION of it in that
#: region (RH, 2026-09-29) -- by what the box contains, not by what the series was
#: called. Across the 17 local studies the ACC voxels are 27-39 % ``acc`` and every
#: other voxel is under 3 %.
MATCHED_REGIONS = ("acc",)
#: The same, for an anchored (simulated) subcortical scan.
SUBCORTICAL_MATCHED_REGIONS = ("put",)
MATCH_MIN_FRACTION = 0.25
ANCHOR_COLUMNS = ("conc_af_est", "conc_mM_est", "conc_mM_source", "anchor", "anchor_tCr_mM")
#: TE (ms) within which an SVS voxel counts as matching the MRSI acquisition.
TE_TOLERANCE_MS = 1.0
#: GM/WM tCr concentration ratio for the tissue correction (fixed; see above).
GM_WM_TCR_RATIO = 1.3


def tissue_factor(gm: float, wm: float, ratio: float = GM_WM_TCR_RATIO) -> float:
    """tCr relative to pure WM for a GM/WM mix (CSF is irrelevant: per tissue)."""
    tot = gm + wm
    if not (math.isfinite(gm) and math.isfinite(wm)) or tot <= 0:
        return math.nan
    return 1.0 + (ratio - 1.0) * gm / tot


@dataclass(frozen=True)
class Anchor:
    """An anchor's tCr as the WM-equivalent (``tCr / f(gm')``) of its voxel(s)."""

    label: str          # e.g. "svs15 SV ACC sLASER 30 (35% acc, matched)"
    tcr_af: float       # apparent (water-scaled, T2-uncorrected) tCr, WM-equivalent
    tcr_mM: float       # the same voxel(s)' Cre+PCr conc_mM_af, WM-equivalent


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


def simulated(series_desc) -> bool:
    """A synthetic acquisition: its description holds the word ``sim``."""
    return "sim" in re.split(r"[^a-z]+", str(series_desc or "").lower())


def mrsi_series_desc(out_root: Path, scan_id: str) -> str:
    path = Path(out_root) / f"{scan_id}_recon_manifest.json"
    try:
        return str(json.loads(path.read_text())["quality_gate"].get("series_desc") or "")
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return ""


def session_anchors(out_root: Path, study: str, te_ms: float, acq: str = "cortical"
                    ) -> tuple[dict[str, Anchor], Anchor | None]:
    """``({region: matched anchor}, session-mean anchor)`` for one study.

    Only quality-passing, water-scaled cortical voxels at the MRSI's TE count;
    with ``acq="subcortical"``, only simulated subcortical ones (see the module).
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
        if v["acquisition_class"] != acq or abs(float(v["te_ms"]) - te_ms) > TE_TOLERANCE_MS:
            continue
        if acq != "cortical" and not simulated(v["series_desc"]):
            continue
        if not (math.isfinite(row.get("conc_af", math.nan))
                and math.isfinite(row.get("conc_mM_af", math.nan))):
            continue
        wm = region_fraction(out_root, study, s, "wm")
        if acq == "cortical":           # as since 2026-09-29 (subcort ~0 in a cortical box)
            wm += region_fraction(out_root, study, s, "subcort")
        f = tissue_factor(region_fraction(out_root, study, s, "gm"), wm)
        if not math.isfinite(f):         # no composition: its tissue mix is unknown
            continue
        usable.append((s, str(v["series_desc"]), float(row["conc_af"]) / f,
                       float(row["conc_mM_af"]) / f))
    if not usable:
        return {}, None
    matched = {}
    for region in (MATCHED_REGIONS if acq == "cortical" else SUBCORTICAL_MATCHED_REGIONS):
        fracs = [(region_fraction(out_root, study, u[0], region), u) for u in usable]
        fracs = [(f, u) for f, u in fracs if f >= MATCH_MIN_FRACTION]
        if fracs:
            f, hit = max(fracs, key=lambda fu: fu[0])
            matched[region] = Anchor(f"{hit[0]} {hit[1]} ({f:.0%} {region}, matched; "
                                     f"GM/WM {GM_WM_TCR_RATIO:g})", hit[2], hit[3])
    n = len(usable)
    mean = Anchor(f"session mean of {n} {acq} SVS (GM/WM {GM_WM_TCR_RATIO:g})",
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


#: What the ``anchor`` column says for a hand-drawn ROI, which is never anchored.
ROI_NO_ANCHOR = "none: manual ROI (tCr not assumed normal)"


def estimate(frame_all: pd.DataFrame, te_ms: float, matched: dict[str, Anchor],
             mean: Anchor | None) -> pd.DataFrame:
    """The anchor columns for every (structure, metabolite) row of ``frame_all``.

    Each region's tCr is the anchor's WM-equivalent times ``f`` of the region's own
    ``gm_frac``/``wm_frac``; a region without them gets no estimate.
    """
    out = []
    ratio = {(r.structure, r.metabolite): r.ratio_af for r in frame_all.itertuples()}
    tissue = {}
    if {"gm_frac", "wm_frac"} <= set(frame_all.columns):
        first = frame_all.groupby("structure")[["gm_frac", "wm_frac"]].first()
        tissue = {reg: tissue_factor(float(g), float(w)) for reg, (g, w) in first.iterrows()}

    def single(region, metab, tcr_af):
        r = ratio.get((region, metab), math.nan)
        factor, source = metabolite_factor_or_assumed(metab, te_ms)
        if factor is None or not math.isfinite(r):
            return math.nan, ""
        return r * tcr_af / factor, source

    def apparent(region, metab, tcr_af):
        r = ratio.get((region, metab), math.nan)
        return r * tcr_af if math.isfinite(r) else math.nan

    for region, metab in ratio:
        anchor = matched.get(region, mean)
        f_region = tissue.get(region, math.nan)
        row = {"structure": region, "metabolite": metab, "conc_af_est": math.nan,
               "conc_mM_est": math.nan, "conc_mM_source": "", "anchor": "",
               "anchor_tCr_mM": math.nan}
        if is_roi_token(region):
            # ⚠️ The anchor carries a NORMAL tCr into the region. A hand-drawn ROI is
            # typically drawn because the tissue is abnormal (a lesion), where tCr
            # is not normal and the estimate would be wrong by exactly the change
            # under study. Ratios only (plus the SVS water-scaled mM, if any).
            row["anchor"] = ROI_NO_ANCHOR
            out.append(row)
            continue
        if anchor is not None and math.isfinite(f_region) \
                and not is_macromolecule_or_lipid(metab):
            tcr_af = anchor.tcr_af * f_region
            parts = metab.split("+")
            if len(parts) > 1 and all((region, p) in ratio for p in parts):
                vals = [single(region, p, tcr_af) for p in parts]
                if all(math.isfinite(v) for v, _ in vals):
                    row["conc_mM_est"] = sum(v for v, _ in vals)
                    row["conc_af_est"] = sum(apparent(region, p, tcr_af) for p in parts)
                    row["conc_mM_source"] = ("sum (assumed T2)" if any(
                        s == "assumed T2" for _, s in vals) else "sum")
            elif len(parts) == 1:
                row["conc_mM_est"], row["conc_mM_source"] = single(region, metab, tcr_af)
                row["conc_af_est"] = apparent(region, metab, tcr_af)
            if math.isfinite(row["conc_mM_est"]):
                row["anchor"] = anchor.label
                row["anchor_tCr_mM"] = round(anchor.tcr_mM * f_region, 2)
        out.append(row)
    est = pd.DataFrame(out, columns=["structure", "metabolite", *ANCHOR_COLUMNS])
    est["conc_mM_est"] = est["conc_mM_est"].astype(float).round(2)
    est["conc_af_est"] = est["conc_af_est"].astype(float).round(2)
    return est


def mrsi_te_ms(out_root: Path, scan_id: str) -> float:
    path = Path(out_root) / f"{scan_id}_recon_manifest.json"
    try:
        te = json.loads(path.read_text())["acquisition"].get("te_ms")
        return float(te) if te is not None else math.nan
    except (OSError, KeyError, ValueError, TypeError):
        return math.nan


def _reapply_reference(out_root: Path, scan_id: str) -> None:
    """Re-apply a stored reference comparison (quant/reference.py) so it follows
    ``conc_mM_est``. One that cannot be resolved here -- e.g. the ideal sim truth
    on a server without its truth files -- must not fail a fit that has finished:
    the comparison is an add-on to the results, so say why and keep them."""
    from .reference import apply_reference, current
    if current(out_root, scan_id) is None:
        return
    try:
        apply_reference(out_root, scan_id)
    except Exception as exc:          # noqa: BLE001 -- reported, never fatal
        print(f"# WARNING {scan_id}: stored reference not re-applied "
              f"({type(exc).__name__}: {exc}); its comparison columns are missing "
              f"or stale", file=sys.stderr)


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
    acq = ("cortical" if cls.startswith("cortical") else "subcortical"
           if cls.startswith("subcortical") and simulated(mrsi_series_desc(out_root, scan_id))
           else None)
    if acq:
        matched, mean = session_anchors(out_root, study_of(scan_id, out_root), te, acq)
    est = estimate(source.drop(columns=[c for c in ANCHOR_COLUMNS if c in source]),
                   te, matched, mean)
    from ..analysis.gates import quality_last
    from ..lcmodel.gaba_nomm import mm_estimate
    for path, frame in frames.items():
        frame = frame.drop(columns=[c for c in ANCHOR_COLUMNS if c in frame])
        # The no-MM GABA (``--gaba-fit nomm``) on the same anchored scale.
        frame = mm_estimate(frame.merge(est, on=["structure", "metabolite"], how="left"))
        quality_last(frame).to_csv(path, index=False)
    # The regional LCModel PDFs show the same scale: each anchored region is refitted
    # with FCALIB so its Conc. column reads conc_af_est; any other region is put back
    # to FCALIB 1 (arbitrary units). Refits only where the factor changes.
    targets = {}
    for region in dict.fromkeys(source["structure"]):
        rows = est[(est["structure"] == region) & (est["metabolite"] == TCR)]
        v = float(rows["conc_af_est"].iloc[0]) if len(rows) else math.nan
        targets[region] = v if math.isfinite(v) else None
    recalibrate_region_pdfs(out_root, scan_id, targets)
    # A stored reference comparison (quant/reference.py) follows conc_mM_est.
    _reapply_reference(out_root, scan_id)
    if acq is None:
        return f"{scan_id}: no SVS anchor ({cls or 'unclassified'} scan; cortical only)"
    if mean is None:
        study = study_of(scan_id, out_root)
        if not (out_root / f"{study}_svs_results.csv").is_file():
            why = f"no single-voxel results for {study}"
        elif not math.isfinite(te):
            why = "no TE in the recon manifest"
        else:
            why = f"no quality-passing {acq} SVS at this TE"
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


# --- regional PDFs on the estimated-mM scale (FCALIB) -----------------------------

#: What the refitted PDFs' title says, so a reader knows the Conc. column's scale.
FCALIB_TITLE_NOTE = " | Conc: est. mM (SVS tCr anchor, apparent)"
_REL_TOL = 1e-4


def _control_fcalib(text: str) -> float:
    m = re.search(r"^\s*FCALIB\s*=\s*([0-9.eE+-]+)", text, re.M)
    return float(m.group(1)) if m else 1.0


def edit_control(text: str, fcalib: float, regions_dir: Path, stem: str,
                 basis: Path | None = None, raw_stem: str | None = None) -> str:
    """The ``.CONTROL`` text with ``FCALIB`` set, the title noted, and file paths
    pointed at ``regions_dir`` (outputs synced between machines keep the other
    machine's absolute paths). ``fcalib == 1`` removes both FCALIB and the note.
    ``raw_stem`` names the ``.RAW`` when it differs from the outputs' stem (the
    no-MM GABA fit refits the region's own RAW)."""
    lines = [ln for ln in text.splitlines() if not re.match(r"^\s*FCALIB\s*=", ln)]
    out = []
    for ln in lines:
        m = re.match(r"^(\s*)(FILRAW|FILPS|FILTAB|FILCSV|FILCOO)\s*=", ln)
        if m:
            ext = {"FILRAW": ".RAW", "FILPS": ".PS", "FILTAB": ".tab", "FILCSV": ".csv",
                   "FILCOO": ".COORD"}[m.group(2)]
            base = (raw_stem or stem) if m.group(2) == "FILRAW" else stem
            ln = f"{m.group(1)}{m.group(2)}='{regions_dir / (base + ext)}'"
        elif re.match(r"^\s*FILBAS\s*=", ln) and basis is not None:
            ln = f" FILBAS='{basis}'"
        elif re.match(r"^\s*TITLE\s*=", ln):
            title = re.search(r"'(.*)'", ln).group(1).replace(FCALIB_TITLE_NOTE, "")
            if abs(fcalib - 1.0) > _REL_TOL:
                title += FCALIB_TITLE_NOTE
            ln = f" TITLE='{title}'"
        elif ln.strip() == "$END" and abs(fcalib - 1.0) > _REL_TOL:
            out.append(f" FCALIB= {fcalib:.8g}")
        out.append(ln)
    return "\n".join(out) + "\n"


def _run_lcmodel(control_text: str, binary: Path) -> None:
    scratch = Path(tempfile.mkdtemp(prefix="lcmodel-fcalib-"))
    try:
        (scratch / "CONTROL").write_text(control_text)
        with open(scratch / "CONTROL") as stdin:
            proc = subprocess.run([str(binary)], stdin=stdin, capture_output=True,
                                  text=True, cwd=scratch, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"LCModel exited {proc.returncode}: {proc.stdout[-500:]}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def recalibrate_region_pdfs(out_root: Path, scan_id: str, targets: dict[str, float | None],
                            *, binary: Path | None = None) -> list[str]:
    """Refit each region so LCModel's Conc. column reads the estimated apparent mM.

    ``targets``: region -> the apparent tCr it should show (``conc_af_est`` of
    Cre+PCr), or ``None`` to go back to arbitrary units. FCALIB = target / the raw
    tCr amplitude, where the raw amplitude is the ``.tab``'s Cre+PCr Conc. divided by
    the FCALIB already in the control. The fit itself does not change -- FCALIB only
    scales LCModel's concentration output -- so ratios and %SD are identical.
    Returns the regions refitted.
    """
    from ..lcmodel.basis_names import read_tab as parse_tab

    regions_dir = Path(out_root) / f"{scan_id}_regions"
    if not regions_dir.is_dir():
        return []
    try:
        from mrs_core.lcmodel.runner import default_binary
        binary = Path(binary) if binary else default_binary()
    except Exception:  # noqa: BLE001
        return []
    if not binary.exists():
        return []
    done = []
    for region, target in targets.items():
        stem = f"{scan_id}_{region}"
        if _recalibrate_one(regions_dir, stem, target, binary):
            done.append(region)
        # The no-MM GABA fit (``--gaba-fit nomm``) on the same scale, so its PDF's
        # Conc. column reads the same estimated mM as the default fit's.
        from ..lcmodel.gaba_nomm import SUFFIX
        _recalibrate_one(regions_dir, stem + SUFFIX, target, binary)
    return done


def _recalibrate_one(regions_dir: Path, stem: str, target: float | None, binary: Path) -> bool:
    """Refit one regional control with FCALIB for ``target``; True if refitted."""
    from ..lcmodel.basis_names import read_tab as parse_tab

    from ..lcmodel.gaba_nomm import SUFFIX

    raw_stem = stem[:-len(SUFFIX)] if stem.endswith(SUFFIX) else stem
    ctl, tab = regions_dir / f"{stem}.CONTROL", regions_dir / f"{stem}.tab"
    if not (ctl.is_file() and tab.is_file() and (regions_dir / f"{raw_stem}.RAW").is_file()):
        return False
    text = ctl.read_text()
    old = _control_fcalib(text)
    if target is None:
        new = 1.0
    else:
        entry = parse_tab(tab).by_metabolite().get(TCR)
        raw = entry.concentration / old if entry is not None and old > 0 else math.nan
        if not (math.isfinite(raw) and raw > 0):
            return False
        new = target / raw
    if abs(new / old - 1.0) <= _REL_TOL:
        return False
    m = re.search(r"FILBAS\s*=\s*'([^']+)'", text)
    basis = None
    if m and not Path(m.group(1)).exists():
        from ..recon.cli import _default_basis
        basis = _default_basis()
    new_text = edit_control(text, new, regions_dir, stem, basis, raw_stem=raw_stem)
    _run_lcmodel(new_text, binary)
    ctl.write_text(new_text)
    ps = regions_dir / f"{stem}.PS"
    if ps.is_file():
        try:
            from ..lcmodel.plots import ps_to_pdf, ps_to_png
            ps_to_png(ps, regions_dir / f"{stem}.png")
            ps_to_pdf(ps, regions_dir / f"{stem}.pdf")
        except Exception:  # noqa: BLE001 -- the fit is the deliverable
            pass
    return True

