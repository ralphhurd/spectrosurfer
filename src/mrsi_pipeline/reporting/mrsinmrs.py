"""A study's MRSinMRS checklist (RH, 2026-11-02).

MRSinMRS = Minimum Reporting Standards for in vivo MRS (Lin et al., NMR Biomed 2021;
34:e4484, Table 1). One checklist per study, one column per acquisition type (a
cortical MRSI, a subcortical MRSI, the single voxels); repeats of a protocol share a
column, their numbers as ranges. Every value carries its source:

* ``header``        -- read from the P-file / DICOM / NIfTI-MRS header;
* ``SpectroSurfer`` -- from this pipeline's manifests, fits, tables and code;
* ``site``          -- from the site profile (``mrsinmrs_site.yaml``), for what no
                      file records (coil model, shimming, motion correction, ...);
* ``not recorded``  -- nothing knows it; the author completes it.

Older fits (before the manifest gained ``acquisition.info`` / ``lcmodel_control``,
2026-11-02) are covered by reading the P-file headers and the fits' ``.CONTROL``
files directly, so a study does not need refitting. Exam date, institution and
scanner serial are never read (identifying, not required).

Written to Word by :mod:`mrsi_pipeline.reporting.mrsinmrs_docx`; CLI ``mrsi-mrsinmrs``.
"""
from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HEADER, SPECTROSURFER, SITE, NOT_RECORDED = "header", "SpectroSurfer", "site", "not recorded"

#: (section, item id, label) -- Lin et al. 2021, Table 1.
ROWS = [
    ("1. Hardware", "1a", "Field strength (T, MHz)"),
    ("1. Hardware", "1b", "Manufacturer"),
    ("1. Hardware", "1c", "Model (software version)"),
    ("1. Hardware", "1d", "RF coils (nuclei, channels, type, body part)"),
    ("1. Hardware", "1e", "Additional hardware"),
    ("2. Acquisition", "2a", "Pulse sequence"),
    ("2. Acquisition", "2b", "Volume of interest (VOI) locations"),
    ("2. Acquisition", "2c", "Nominal VOI size"),
    ("2. Acquisition", "2d", "Repetition time (TR), echo time (TE)"),
    ("2. Acquisition", "2e", "Total number of excitations or acquisitions per spectrum"),
    ("2. Acquisition", "2f", "Additional sequence parameters"),
    ("2. Acquisition", "2g", "Water suppression method"),
    ("2. Acquisition", "2h", "Shimming method, reference peak and thresholds"),
    ("2. Acquisition", "2i", "Triggering or motion correction method"),
    ("3. Data analysis methods and outputs", "3a", "Analysis software"),
    ("3. Data analysis methods and outputs", "3b", "Processing steps deviating from the product default"),
    ("3. Data analysis methods and outputs", "3c", "Output measure"),
    ("3. Data analysis methods and outputs", "3d", "Quantification references and assumptions, fitting model assumptions"),
    ("4. Data quality", "4a", "Reported variables (SNR, linewidth, with reference peaks)"),
    ("4. Data quality", "4b", "Data exclusion criteria"),
    ("4. Data quality", "4c", "Quality measures of postprocessing model fitting"),
    ("4. Data quality", "4d", "Sample spectrum"),
]
#: Metabolites whose %SD is summarised in 4c.
CRLB_METS = ("NAA+NAAG", "Cre+PCr", "GPC+Pch", "Glu", "Gly+MYO")
#: Quantification constants and their sources (quant/relaxation.py, quant/anchor.py).
QUANT_REFS = ("water: tissue water content GM 0.78 / WM 0.65 / CSF 0.97 (Gasparovic 2006; Ernst 1993), "
              "water T1/T2 at 3 T (Stanisz 2005; Wansapura 1999; CSF Piechnik 2009 / Lu 2005); "
              "metabolite T1/T2 at 3 T pooled from Mlynárik 2001, Träber 2004, Wyss 2018, creatine "
              "Deelchand 2018")
DEFAULT_CONTROL = {"PPMST": 4.3, "PPMEND": 0.1, "DKNTMN": 0.02}


# ---- small readers --------------------------------------------------------------

def read_control(path) -> dict:
    """The reportable settings of an LCModel ``.CONTROL`` file."""
    out: dict = {"CHCOMB": [], "CHSIMU": []}
    for line in Path(path).read_text(errors="ignore").splitlines():
        m = re.match(r"\s*([A-Za-z][A-Za-z0-9_]*)(\(\d+\))?\s*=\s*(.+?)\s*$", line)
        if not m:
            continue
        key, idx, val = m.group(1).upper(), m.group(2), m.group(3).strip().strip("'")
        if key in ("CHCOMB", "CHSIMU") and idx:
            out[key].append(val)
        elif key in ("PPMST", "PPMEND", "DKNTMN", "SDDEGZ", "SDDEGP", "NSIMUL", "DELTAT", "NUNFIL",
                     "HZPPPM", "WCONC", "ATTH2O", "ATTMET"):
            try:
                out[key] = float(val)
            except ValueError:
                out[key] = val
        elif key in ("ECCDON", "DOWS", "DOECC"):
            out[key] = val.upper().startswith(".T")
        elif key in ("FILBAS", "FILH2O"):
            out[key] = val
    return out


def fastsurfer_version() -> str | None:
    try:
        from ..segmentation.fastsurfer import default_home
        txt = (default_home() / "pyproject.toml").read_text()
        m = re.search(r"^version\s*=\s*['\"]([^'\"]+)", txt, re.M)
        return m.group(1) if m else None
    except Exception:
        return None


def _mrs_core_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("mrs-core")
    except Exception:
        return None


def _svs_fit_settings(out_root: Path, study: str, voxels) -> tuple[dict, str | None]:
    """The first voxel's ``.CONTROL`` settings and the LCModel version from its ``.tab``."""
    d = out_root / f"{study}_svs"
    ctl, ver = {}, None
    for v in voxels:
        c, t = d / f"{study}_{v}.CONTROL", d / f"{study}_{v}.tab"
        if not ctl and c.is_file():
            ctl = read_control(c)
        if ver is None and t.is_file():
            try:
                from ..lcmodel.tab import parse_tab
                ver = parse_tab(t).version
            except Exception:
                pass
    return ctl, ver


def _fit_model_text(ctl: dict, site: dict) -> str:
    """Item 3d's fitting-model part, from the LCModel control settings."""
    rng = (ctl.get("PPMEND", DEFAULT_CONTROL["PPMEND"]), ctl.get("PPMST", DEFAULT_CONTROL["PPMST"]))
    mm = ", ".join(ctl.get("CHSIMU") or []) or "LCModel's default simulated MM/lipid set"
    basis = Path(ctl.get("FILBAS") or "").name or "(basis file not recorded)"
    sums = ", ".join(ctl.get("CHCOMB") or [])
    return (f"LCModel linear combination; basis {basis} "
            f"({site.get('basis_set') or 'basis description not recorded'}); fit range {rng[0]:g}–{rng[1]:g} ppm; "
            f"spline baseline DKNTMN {ctl.get('DKNTMN', DEFAULT_CONTROL['DKNTMN']):g} ppm; MM/lipids: {mm}"
            + (f"; sums {sums}" if sums else ""))


# ---- site profile ---------------------------------------------------------------

SITE_TEMPLATE = """\
# SpectroSurfer MRSinMRS site profile (mrsi-mrsinmrs). Items no data file records.
# Edit once per site; per-study overrides: <out-root>/<study>_mrsinmrs_site.yaml.
# Values marked CHECK are CNI defaults to confirm. Remove a key to report "not recorded".
site: Stanford CNI                                   # CHECK
manufacturer_model: GE SIGNA (CHECK model name)      # CHECK: the header gives only the system ID
rf_coils: >-
  1H transmit: body coil; receive: Nova Medical 32-channel head array (CHECK)
additional_hardware: N/A                              # e.g. dielectric pads, shim insert
shimming: >-
  CHECK: vendor automatic shim (GE auto-prescan, 2nd order) / HOS; reference: water
motion_correction: none (no prospective motion or frequency correction)   # CHECK
mrsi_sampling: full Cartesian phase encoding, no acceleration             # CHECK
basis_set: >-
  measured 37 C sLASER TE 30 ms metabolite spectra (single-metabolite phantoms) except a
  few singlet-only spectra; macromolecules and lipids: LCModel's simulated defaults
# Sequence citation and water suppression per protocol, matched on the series
# description (shell-style patterns). Every matching entry contributes; for each key
# the first matching entry wins, so put specific patterns first.
protocols:
  - match: "*CHESS*"
    sequence: >-
      semi-LASER (sLASER), GE research sequence slaser_cni (Oz & Tkac, MRM 2011;65:901) (CHECK)
    water_suppression: >-
      CHESS (CHECK number of pulses, bandwidth); outer-volume suppression bands (CHECK)
  - match: "*VAPOR*"
    sequence: >-
      semi-LASER (sLASER), slaser_cni (Oz & Tkac, MRM 2011;65:901) (CHECK)
    water_suppression: >-
      VAPOR (CHECK CSF-nulled variant, parameters)
  - match: "*sLASER*"
    sequence: >-
      semi-LASER (sLASER) (CHECK psd and citation)
  - match: "*"
    sequence: CHECK
    water_suppression: CHECK
"""


def load_site(path) -> dict:
    import yaml
    if path is None or not Path(path).is_file():
        return {}
    return yaml.safe_load(Path(path).read_text()) or {}


def find_site(out_root: Path, study: str, explicit=None) -> Path | None:
    for p in ([Path(explicit)] if explicit else []) + [
            out_root / f"{study}_mrsinmrs_site.yaml",
            Path("~/.config/spectrosurfer/mrsinmrs_site.yaml").expanduser()]:
        if p.is_file():
            return p
    return None


def _protocol(site: dict, series_desc: str) -> dict:
    """The protocol entries matching the series description, merged per key (first match wins)."""
    out: dict = {}
    for p in site.get("protocols", []) or []:
        if fnmatch.fnmatch(series_desc or "", p.get("match", "*")):
            for k, v in p.items():
                out.setdefault(k, v)
    return out


# ---- model ----------------------------------------------------------------------

@dataclass
class Column:
    name: str
    kind: str                                   # "MRSI" | "SVS"
    scans: list = field(default_factory=list)   # scan ids / voxel ids
    values: dict = field(default_factory=dict)  # item id -> (text, source)

    def put(self, item, text, source):
        if text in (None, "", []):
            text, source = "not recorded", NOT_RECORDED
        self.values[item] = (str(text), source)


@dataclass
class Checklist:
    study: str
    columns: list
    notes: list
    rows: list = field(default_factory=lambda: list(ROWS))


def _rng(vals, fmt="{:.0f}") -> str:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return ""
    lo, hi = min(v), max(v)
    return fmt.format(lo) if np.isclose(lo, hi) else f"{fmt.format(lo)}–{fmt.format(hi)}"


def _find_data_dir(data_root: Path, study: str) -> Path | None:
    for depth in range(0, 4):
        for p in data_root.glob("/".join(["*"] * depth + [study])):
            if p.is_dir():
                return p
    return None


def _pfile_for(manifest: dict, data_dir: Path | None, scan: str):
    """The scan's P-file: the manifest's path if it still exists, else rediscovered."""
    p = Path(manifest.get("pfile", ""))
    if p.is_file():
        return p
    if data_dir is None:
        return None
    from ..io.config import discover_pfile
    from ..io.sources import resolve_data_dir
    m = re.search(r"_(\d+)$", scan)
    try:
        _s, d, _ = resolve_data_dir(data_dir)
        return discover_pfile(d, series=int(m.group(1)) if m else None)
    except Exception:
        return None


def _mrsi_scans(out_root: Path, study: str) -> list[str]:
    scans = []
    for f in sorted(out_root.glob(f"{study}*_recon_manifest.json")):
        scan = f.name[: -len("_recon_manifest.json")]
        if re.fullmatch(rf"{re.escape(study)}(_\d+(_\d+)?)?", scan):
            scans.append(scan)
    return scans


def _mrsi_column_facts(scan: str, out_root: Path, data_dir: Path | None) -> dict:
    from ..imaging.pfile import read_acquisition_info, read_mrsi_geometry
    man = json.loads((out_root / f"{scan}_recon_manifest.json").read_text())
    acq = man.get("acquisition", {})
    info, geom = acq.get("info"), None
    pfile = _pfile_for(man, data_dir, scan)
    if pfile is not None:
        try:
            geom = read_mrsi_geometry(pfile, acq.get("zerofill"))
            info = info or read_acquisition_info(pfile)
        except Exception:
            pass
    ctl = man.get("lcmodel_control")
    if not ctl:
        c = next(iter(sorted((out_root / f"{scan}_fits").glob("*.CONTROL"))), None)
        ctl = read_control(c) if c else {}
    reg_path = out_root / f"{scan}_regional_results_all.csv"
    reg = pd.read_csv(reg_path) if reg_path.is_file() else pd.DataFrame()
    return dict(scan=scan, man=man, acq=acq, info=info or {}, geom=geom, ctl=ctl, reg=reg)


def _n_independent_text(facts: list[dict], out_root: Path) -> str:
    """Regional N_independent (zero-fill correlation measured from the FIDs), median over regions."""
    vals = []
    for f in facts:
        p = out_root / f"{f['scan']}_recon_results.csv"
        if p.is_file():
            r = pd.read_csv(p)
            if "n_independent" in r:
                vals += list(r.groupby("structure").n_independent.first().dropna())
    nind = facts[0]["man"].get("n_independent") or {}
    if not vals:
        return ""
    return (f"; regional N_independent median {np.median(vals):.1f} (range {_rng(vals, '{:.1f}')}; "
            f"{nind.get('source', 'measured')} from the FIDs); regional SEs use N_independent, not √N")


def _mrsi_column(name: str, facts: list[dict], site: dict, out_root: Path) -> Column:
    col = Column(name, "MRSI", [f["scan"] for f in facts])
    f0 = facts[0]
    info, acq, geom, man, ctl = f0["info"], f0["acq"], f0["geom"], f0["man"], f0["ctl"]
    desc = acq.get("series_desc") or (geom.series_desc if geom else "") or info.get("series_desc") or ""
    prot = _protocol(site, desc)
    # 1. hardware
    fld = info.get("field_t")
    mhz = info.get("frequency_mhz") or acq.get("center_frequency_mhz")
    col.put("1a", f"{fld:g} T ({mhz:.3f} MHz)" if fld and mhz else (f"{mhz:.3f} MHz" if mhz else None), HEADER)
    col.put("1b", info.get("manufacturer"), HEADER)
    model = site.get("manufacturer_model")
    hdr_model = ", ".join(x for x in (f"system {info['system_id']}" if info.get("system_id") else "",
                                      f"software {info['software']}" if info.get("software") else "") if x)
    col.put("1c", f"{model} ({hdr_model})" if model else hdr_model, SITE if model else HEADER)
    nch = acq.get("coils_combined") or acq.get("coils")
    coil = site.get("rf_coils")
    col.put("1d", "; ".join(x for x in (coil, f"{nch} receive channels combined" if nch else "",
                                         f"header coil name {info['receive_coil']}" if info.get("receive_coil") else "")
                            if x), SITE if coil else HEADER)
    col.put("1e", site.get("additional_hardware"), SITE)
    # 2. acquisition
    seq = prot.get("sequence")
    col.put("2a", f"{seq} [psd {info.get('psd') or (geom.psd if geom else '')}; '{desc}']" if seq
            else (f"psd {info.get('psd')}; '{desc}'" if info.get("psd") else None), SITE if seq else HEADER)
    if geom is not None:
        c = geom.press_center
        col.put("2b", f"PRESS-localised slab, box centre R {c[0]:.0f} A {c[1]:.0f} S {c[2]:.0f} mm (scanner RAS); "
                      f"analysed regions: " + ", ".join(sorted({s for f in facts for s in f['reg'].get('structure', pd.Series(dtype=str)).unique()})),
                SPECTROSURFER)
        ps = geom.press_size
        vx, vy = geom.fov[0] / geom.matrix[0], geom.fov[1] / geom.matrix[1]
        col.put("2c", f"PRESS box {ps[0]:.0f} × {ps[1]:.0f} × {ps[2]:.0f} mm; nominal voxel {vx:.1f} × {vy:.1f} × "
                      f"{geom.slice_thickness:.0f} mm = {vx * vy * geom.slice_thickness / 1000:.2f} mL", HEADER)
    trs = [f["geom"].tr_ms for f in facts if f["geom"] is not None]
    tes = [f["acq"].get("te_ms") or (f["geom"].te_ms if f["geom"] else None) for f in facts]
    col.put("2d", f"TR {_rng(trs)} ms, TE {_rng(tes)} ms" if trs and tes else None, HEADER)
    nex = info.get("nex")
    mx = geom.matrix if geom else acq.get("matrix")
    col.put("2e", f"{mx[0] * mx[1]} phase-encodes × NEX {nex:g} (one acquisition per k-space point)"
            if mx and nex else None, HEADER)
    rec = man.get("recon", {})
    if geom is not None:
        sw, pts = acq.get("spectral_width_hz"), acq.get("points")
        fermi = (f"k-space Fermi filter {rec.get('fermi_diameter_pct'):g} % / transition "
                 f"{rec.get('fermi_transition_pct'):g} %" if rec.get("fermi") else "no k-space filter")
        col.put("2f", f"2D MRSI; FOV {geom.fov[0]:.0f} × {geom.fov[1]:.0f} mm, slab {geom.slice_thickness:.0f} mm; "
                      f"matrix {geom.matrix[0]} × {geom.matrix[1]}, zero-filled to {acq.get('zerofill')} × "
                      f"{acq.get('zerofill')}; {fermi}; SW {sw:g} Hz, {pts} points; "
                      f"{site.get('mrsi_sampling', 'sampling/acceleration not recorded')}",
                SPECTROSURFER)
    col.put("2g", prot.get("water_suppression"), SITE)
    col.put("2h", site.get("shimming"), SITE)
    col.put("2i", site.get("motion_correction"), SITE)
    # 3. analysis
    lc = man.get("lcmodel", {})
    fs = fastsurfer_version()
    col.put("3a", f"SpectroSurfer {man.get('pipeline_version')} (mrs-core {man.get('mrs_core_version')}): "
                  f"reconstruction from the raw P-file; {lc.get('version') or 'LCModel (version not recorded)'}; segmentation FastSurfer "
                  f"{fs or '(version not recorded)'} (DKT atlas + aseg)", SPECTROSURFER)
    ecc = rec.get("ecc_reference") or "off"
    steps = [f"Roemer coil combination ({acq.get('coils_combined') or acq.get('coils')} channels"
             + (", prewhitened" if rec.get("prewhiten") else "") + ")",
             f"eddy-current / phase correction after zero-fill from the residual water ({ecc} reference)"
             if rec.get("ecc_post_zerofill") else "no post-zero-fill ECC",
             "per-coil ECC" if rec.get("ecc_per_coil") else "",
             "HSVD water removal" if rec.get("remove_water") else "no water removal (residual water left to the fit)",
             f"channels excluded {rec.get('exclude_coils')}" if rec.get("exclude_coils") else "",
             "regional spectra: tissue-weighted sums of the zero-filled sub-voxels, fitted as one spectrum"]
    col.put("3b", "; ".join(s for s in steps if s), SPECTROSURFER)
    anchored = any("conc_mM_est" in f["reg"] and f["reg"]["conc_mM_est"].notna().any() for f in facts)
    col.put("3c", "ratio to tCr (Cr + PCr)" + ("; estimated mM by anchoring tCr to the session's water-scaled "
                                              "single-voxel tCr (GM/WM tCr ratio 1.3)" if anchored else ""),
            SPECTROSURFER)
    col.put("3d", _fit_model_text({"FILBAS": lc.get("basis"), **ctl}, site)
            + (f"; mM: {QUANT_REFS}" if anchored else ""), SPECTROSURFER)
    # 4. quality
    allreg = pd.concat([f["reg"].assign(scan=f["scan"]) for f in facts if not f["reg"].empty]) if any(
        not f["reg"].empty for f in facts) else pd.DataFrame()
    if not allreg.empty:
        first = allreg.groupby(["scan", "structure"]).first()
        col.put("4a", f"LCModel S/N {_rng(first.snr_af)} and FWHM {_rng(first.fwhm_af, '{:.3f}')} ppm per "
                      f"regional spectrum (LCModel's definitions: S/N = peak height / residual SD; FWHM of the "
                      f"fitted lineshape)", SPECTROSURFER)
        q = man.get("quality_gate") or {}
        nflag = int((~first.quality_pass.astype(bool)).sum()) if "quality_pass" in allreg else 0
        drop = sum(len(f["man"].get("dropped_subvoxels") or []) for f in facts)
        col.put("4b", f"spectral gate ({q.get('applied_as') or q.get('class') or 'auto'}): FWHM ≥ "
                      f"{q.get('max_fwhm_ppm')} ppm or S/N < {q.get('min_snr')} flagged (values kept); "
                      f"{nflag} of {first.shape[0]} region spectra flagged; sub-voxels not fitted: {drop}; "
                      f"sub-voxels enter a region only with denominator %SD ≤ 10", SPECTROSURFER)
        crlb = allreg[allreg.metabolite.isin(CRLB_METS)].groupby("metabolite").crlb_af.median()
        col.put("4c", "median %SD (CRLB): " + ", ".join(f"{m} {v:.0f}" for m, v in crlb.items())
                + _n_independent_text(facts, out_root), SPECTROSURFER)
    col.put("4d", f"regional LCModel fits: {facts[0]['scan']}_regions/*.pdf (raw, no apodization)", SPECTROSURFER)
    return col


def _svs_columns(study: str, out_root: Path, data_dir: Path | None, site: dict) -> list[Column]:
    res_p, vox_p = out_root / f"{study}_svs_results.csv", out_root / f"{study}_svs_voxels.csv"
    if not res_p.is_file():
        return []
    res = pd.read_csv(res_p)
    vox = pd.read_csv(vox_p) if vox_p.is_file() else pd.DataFrame()
    geoms, infos, layouts = {}, {}, {}
    if data_dir is not None:
        try:
            from ..imaging.pfile import read_acquisition_info, read_mrsi_geometry
            from ..io.sources import resolve_data_dir
            from ..svs.cli import discover_svs
            from ..svs.pfile import read_svs_layout
            _s, d, _ = resolve_data_dir(data_dir)
            for ident, pf in discover_svs(d):
                key = f"svs{ident}"
                geoms[key], infos[key] = read_mrsi_geometry(pf), read_acquisition_info(pf)
                try:
                    layouts[key] = read_svs_layout(pf)
                except Exception:
                    pass
        except Exception:
            pass
    groups: dict = {}
    for s in sorted(res.structure.unique()):
        g, info = geoms.get(s), infos.get(s, {})
        key = (info.get("psd") or "SVS", round(g.te_ms) if g else None, round(g.tr_ms) if g else None)
        groups.setdefault(key, []).append(s)
    cols = []
    for (psd, te, tr), voxels in groups.items():
        col = Column(f"SVS {psd} TE {te}", "SVS", voxels)
        info = next((infos[v] for v in voxels if v in infos), {})
        g0 = next((geoms[v] for v in voxels if v in geoms), None)
        desc = info.get("series_desc") or (g0.series_desc if g0 else "")
        prot = _protocol(site, desc)
        fld, mhz = info.get("field_t"), info.get("frequency_mhz")
        col.put("1a", f"{fld:g} T ({mhz:.3f} MHz)" if fld and mhz else None, HEADER)
        col.put("1b", info.get("manufacturer"), HEADER)
        model = site.get("manufacturer_model")
        col.put("1c", model or (f"system {info.get('system_id')}, software {info.get('software')}"
                                if info else None), SITE if model else HEADER)
        col.put("1d", site.get("rf_coils"), SITE)
        col.put("1e", site.get("additional_hardware"), SITE)
        col.put("2a", prot.get("sequence") and f"{prot['sequence']} [psd {psd}]", SITE)
        locs, sizes = [], []
        for v in voxels:
            g = geoms.get(v)
            d = vox[vox.structure == v].series_desc.iloc[0] if not vox.empty and (vox.structure == v).any() else v
            if g is not None:
                locs.append(f"{v} '{d}' (centre R {g.press_center[0]:.0f} A {g.press_center[1]:.0f} "
                            f"S {g.press_center[2]:.0f} mm)")
                ps = g.press_size
                sizes.append(f"{v} {ps[0]:.0f} × {ps[1]:.0f} × {ps[2]:.0f} mm = {np.prod(ps) / 1000:.1f} mL")
            else:
                locs.append(f"{v} '{d}'")
        col.put("2b", "; ".join(locs) + "; tissue composition per voxel in <study>_svs<N>_composition.csv",
                SPECTROSURFER)
        col.put("2c", "; ".join(sizes), HEADER)
        col.put("2d", f"TR {tr} ms, TE {te} ms" if te else None, HEADER)
        navg = [layouts[v].n_average for v in voxels if v in layouts]
        nw = [layouts[v].n_water for v in voxels if v in layouts]
        col.put("2e", f"{_rng(navg)} water-suppressed averages, {_rng(nw)} unsuppressed water references"
                if navg else None, HEADER)
        lay = next((layouts[v] for v in voxels if v in layouts), None)
        col.put("2f", f"SW {lay.spectral_width:g} Hz, {lay.points} points" if lay else None, HEADER)
        col.put("2g", prot.get("water_suppression"), SITE)
        col.put("2h", site.get("shimming"), SITE)
        col.put("2i", "retrospective: frame-by-frame phase correction from each frame's water before averaging",
                SPECTROSURFER)
        from .. import __version__
        ctl, lcver = _svs_fit_settings(out_root, study, voxels)
        col.put("3a", f"SpectroSurfer {__version__} (mrs-core {_mrs_core_version() or ''}); "
                      f"{lcver or 'LCModel (version not recorded)'}", SPECTROSURFER)
        col.put("3b", "coil combination weighted and phased by the unsuppressed water; eddy-current correction "
                      "coherent with the water reference; average; pure water subtraction (Hurd, ISMRM 2213) "
                      "to a set residual", SPECTROSURFER)
        sub = res[res.structure.isin(voxels)]
        mm = "conc_mM_af" in sub and sub["conc_mM_af"].notna().any()
        col.put("3c", "ratio to tCr" + ("; water-scaled mM, tissue- and relaxation-corrected" if mm else ""),
                SPECTROSURFER)
        col.put("3d", _fit_model_text(ctl, site) + (f"; mM: {QUANT_REFS}" if mm else ""), SPECTROSURFER)
        first = sub.groupby("structure").first()
        col.put("4a", f"LCModel S/N {_rng(first.snr_af)}, FWHM {_rng(first.fwhm_af, '{:.3f}')} ppm per voxel",
                SPECTROSURFER)
        if "quality_pass" in first:
            col.put("4b", f"spectral gate per voxel class (cortical FWHM ≥ 0.048 ppm or S/N < 25; subcortical "
                          f"FWHM ≥ 0.10 or S/N < 8) flagged, values kept: {int((~first.quality_pass.astype(bool)).sum())}"
                          f" of {first.shape[0]} voxels flagged", SPECTROSURFER)
        crlb = sub[sub.metabolite.isin(CRLB_METS)].groupby("metabolite").crlb_af.median()
        col.put("4c", "median %SD (CRLB): " + ", ".join(f"{m} {v:.0f}" for m, v in crlb.items()), SPECTROSURFER)
        col.put("4d", f"single-voxel LCModel fits: {study}_svs/*.pdf (no apodization)", SPECTROSURFER)
        cols.append(col)
    return cols


def build(study: str, out_root, data_root=None, site_path=None) -> Checklist:
    out_root = Path(out_root).expanduser()
    data_dir = _find_data_dir(Path(data_root).expanduser(), study) if data_root else None
    site_file = find_site(out_root, study, site_path)
    site = load_site(site_file)
    notes = [f"site profile: {site_file}" if site_file else
             "no site profile: hardware and acquisition items no file records are 'not recorded' "
             "(mrsi-mrsinmrs --write-site-template)"]
    if data_dir is None:
        notes.append("raw data not found: header items come from the manifests only")
    groups: dict = {}
    for scan in _mrsi_scans(out_root, study):
        f = _mrsi_column_facts(scan, out_root, data_dir)
        desc = f["acq"].get("series_desc") or (f["geom"].series_desc if f["geom"] else "") or scan
        groups.setdefault(desc, []).append(f)
    cols = [_mrsi_column(desc, facts, site, out_root) for desc, facts in groups.items()]
    cols += _svs_columns(study, out_root, data_dir, site)
    if not cols:
        raise ValueError(f"no SpectroSurfer outputs for {study} in {out_root}")
    for c in cols:                      # every item present, so unknowns are counted and shown
        for _sec, item, _label in ROWS:
            c.values.setdefault(item, ("not recorded", NOT_RECORDED))
    return Checklist(study=study, columns=cols, notes=notes)
