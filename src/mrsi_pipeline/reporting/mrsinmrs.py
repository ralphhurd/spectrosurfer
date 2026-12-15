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
import functools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HEADER, SPECTROSURFER, SITE, NOT_RECORDED = "header", "SpectroSurfer", "site", "not recorded"
EDITED = "edited"                       # changed by hand in the browser builder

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
        elif key in ("PPMST", "PPMEND", "DKNTMN", "SDDEGZ", "SDDEGP", "NSIMUL", "DELTAT", "NUNFIL", "NRATIO", "NNORAT",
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
            + (f"; sums {sums}" if sums else "")
            + ("; LCModel ratio priors off (NRATIO=0)" if ctl.get("NRATIO") == 0
               else "; LCModel metabolite ratio priors off (NORATO), Lip/MM and -CrCH2 priors kept"
               if ctl.get("NNORAT") else ""))


# ---- site profile ---------------------------------------------------------------

SITE_TEMPLATE = """\
# SpectroSurfer MRSinMRS site profile (mrsi-mrsinmrs). Items no data file records.
# Edit once per site; per-study overrides: <out-root>/<study>_mrsinmrs_site.yaml.
# Values marked CHECK are CNI defaults to confirm. Remove a key to report "not recorded".
site: Stanford CNI                                   # CHECK
manufacturer_model: GE SIGNA UHP                     # used only when the exam has no DICOM (the P-file has no model)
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
      semi-LASER (sLASER), GE research psd slaser_cni (Oz & Tkac, MRM 2011;65:901)
    water_suppression: >-
      CHESS (3 pulses, 75 Hz bandwidth)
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


GLOBAL_SITE = Path("~/.config/spectrosurfer/mrsinmrs_site.yaml")


def study_profile_path(out_root, study: str) -> Path:
    return Path(out_root).expanduser() / f"{study}_mrsinmrs_site.yaml"


def site_layers(out_root, study: str, explicit=None) -> tuple[dict, dict, list[Path]]:
    """``(site, overrides, files)``: the site profile (``explicit``, else the global one)
    with the study's own profile laid over it -- its keys win, its protocol entries come
    first -- and the study's browser edits (``overrides``), kept apart."""
    base_file = Path(explicit).expanduser() if explicit else GLOBAL_SITE.expanduser()
    study_file = study_profile_path(out_root, study)
    base = load_site(base_file) if base_file.is_file() else {}
    own = load_site(study_file) if study_file.is_file() else {}
    overrides = own.pop("overrides", None) or {}
    site = {**base, **{k: v for k, v in own.items() if k != "protocols"}}
    site["protocols"] = list(own.get("protocols") or []) + list(base.get("protocols") or [])
    files = [f for f in (base_file, study_file) if f.is_file()]
    return site, overrides, files


#: checklist item -> the site key a "use for the site" edit sets
SITE_KEYS = {"1c": "manufacturer_model", "1d": "rf_coils", "1e": "additional_hardware",
             "2h": "shimming", "2i": "motion_correction"}
#: checklist item -> the protocol key (an entry matching the column's series description)
PROTOCOL_KEYS = {"2a": "sequence", "2g": "water_suppression"}


def _site_part(item: str, text: str) -> str:
    """The site's share of an edited cell: the cell text without the parts the builder
    adds from the header for that item (1c "(header software …)"; 1d the channel count
    and the header's coil name), so a site value is not repeated in other columns."""
    t = text
    if item == "1c":
        t = re.sub(r"\s*\((?:header software|system|software)[^)]*\)\s*$", "", t)
    if item == "1d":
        t = re.sub(r";?\s*\d+ receive channels combined", "", t)
        t = re.sub(r";?\s*header coil name \S+", "", t)
    return t.strip(" ;")


def save_edits(out_root, study: str, edits: dict, *, site_items=None, methods: str | None = None,
               check: "Checklist | None" = None) -> Path:
    """Store browser edits in the study profile (``<out_root>/<study>_mrsinmrs_site.yaml``).

    ``edits``: ``{column key: {item: text}}`` (an empty text removes the edit).
    ``site_items``: ``[(column key, item)]`` whose text should also become the site value
    (``SITE_KEYS``) or the protocol value for that column's series description
    (``PROTOCOL_KEYS``), so other columns and later exports inherit it.
    """
    import yaml
    path = study_profile_path(out_root, study)
    own = load_site(path) if path.is_file() else {}
    ov = own.setdefault("overrides", {})
    for key, items in (edits or {}).items():
        for item, text in items.items():
            if text is None or not str(text).strip():
                ov.get(key, {}).pop(item, None)
            else:
                ov.setdefault(key, {})[item] = str(text).strip()
    for key in [k for k, v in ov.items() if not v]:
        ov.pop(key)
    if methods is not None:
        if methods.strip():
            ov["_methods"] = methods.strip()
        else:
            ov.pop("_methods", None)
    for key, item in site_items or []:
        text = (edits.get(key) or {}).get(item)
        if not text:
            continue
        if item in SITE_KEYS:
            own[SITE_KEYS[item]] = _site_part(item, text)
        elif item in PROTOCOL_KEYS and check is not None and check.column(key) is not None:
            desc = check.column(key).series_desc or "*"
            protos = own.setdefault("protocols", [])
            entry = next((p for p in protos if p.get("match") == desc), None)
            if entry is None:
                entry = {"match": desc}
                protos.insert(0, entry)
            entry[PROTOCOL_KEYS[item]] = text
    if not own.get("overrides"):
        own.pop("overrides", None)
    path.write_text("# SpectroSurfer MRSinMRS study profile: site values for this study and the\n"
                    "# browser builder's edits (overrides). Laid over the site profile.\n"
                    + yaml.safe_dump(own, sort_keys=False, allow_unicode=True, width=100))
    return path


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
    #: stable id for edits and selections (``mrsi:<first scan>``, ``svs:<psd>:<TE>:<TR>``)
    key: str = ""
    #: the series description the protocol entries match (for "use for the site")
    series_desc: str = ""
    #: every acquisition the column could hold (SVS: all voxels; ``scans`` = the chosen)
    all_scans: list = field(default_factory=list)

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
    #: the methods paragraph as edited in the browser (None: generated)
    methods_override: str | None = None

    def column(self, key: str):
        return next((c for c in self.columns if c.key == key), None)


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
    from ..io.config import all_pfiles, discover_pfile
    from ..io.sources import resolve_data_dir
    try:
        _s, d, _ = resolve_data_dir(data_dir)
    except Exception:
        return None
    # the manifest often names a staged copy (since removed): the same file name in the study
    same = [c for c in all_pfiles(d) if c.name == p.name] if p.name else []
    if same:
        return same[0]
    m = re.search(r"_(\d+)(?:_\d+)?$", scan)          # <study>_<series>[_<acquisition>]
    try:
        return discover_pfile(d, series=int(m.group(1)) if m else None)
    except Exception:
        return None


@functools.lru_cache(maxsize=32)
def exam_scanner(data_dir: Path | None) -> dict:
    """Scanner model and software release from the exam's DICOM series (loose files or
    GE's ``*.dicom.zip``): the P-file header has only the site's system ID and the major
    software number. ``{}`` when the exam has no readable DICOM."""
    if data_dir is None or not Path(data_dir).is_dir():
        return {}
    import io
    import zipfile
    try:
        import pydicom
    except ModuleNotFoundError:
        return {}

    def first(paths):
        for k, f in enumerate(paths):
            if k >= 20:
                return None
            yield f

    files = sorted(Path(data_dir).rglob("*.dcm")) or sorted(Path(data_dir).rglob("*.DCM"))
    zips = sorted(Path(data_dir).rglob("*.dicom.zip"))
    sources = [lambda f=f: pydicom.dcmread(f, stop_before_pixels=True) for f in first(files)]
    for z in first(zips):
        def from_zip(z=z):
            with zipfile.ZipFile(z) as zf:
                name = next(n for n in zf.namelist() if not n.endswith("/"))
                return pydicom.dcmread(io.BytesIO(zf.read(name)), stop_before_pixels=True)
        sources.append(from_zip)
    import warnings
    for read in sources:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")              # GE's VR quirks
                ds = read()
        except Exception:
            continue
        model = str(ds.get("ManufacturerModelName", "") or "").strip()
        if not model:
            continue
        versions = ds.get("SoftwareVersions", "")
        versions = [str(v) for v in versions] if isinstance(versions, (list, tuple)) or \
            type(versions).__name__ == "MultiValue" else [str(versions)]
        return {"manufacturer": str(ds.get("Manufacturer", "") or "").strip() or None,
                "model": model, "software": _software_release(versions)}
    return {}


def _svs_pipeline_version(out_root: Path, study: str, voxels: list[str]) -> str:
    """The SpectroSurfer version that fitted these single voxels, from the study's SVS
    manifest (per voxel since 0.12.1, else the manifest's last run) -- not the version
    writing the checklist, which may be newer than the fits."""
    from ..svs.cli import read_svs_manifest
    man = read_svs_manifest(out_root, study)
    per = man.get("voxels", {})
    found = sorted({str(per[v]["pipeline_version"]) for v in voxels
                    if isinstance(per.get(v), dict) and per[v].get("pipeline_version")})
    if not found and man.get("pipeline_version"):
        found = [str(man["pipeline_version"])]
    if not found:
        return "(version not recorded)"
    # mrs-core has no per-fit record for single voxels; the installed one is named only
    # when the fits were made by this very version.
    from .. import __version__
    core = f" (mrs-core {_mrs_core_version() or ''})" if found == [__version__] else ""
    return " / ".join(found) + core


def _software_release(versions: list[str]) -> str | None:
    """The full release from DICOM SoftwareVersions: GE writes e.g. ``['30', 'LX',
    'SIGNA_LX1.MR30.1_R01B_2430.c']`` or ``[..., 'MR Software release:RX28.0_R04_UHP3T_2111.a']``."""
    for v in reversed(versions):
        m = re.search(r"[A-Z]{2}\d+\.\d+[\w.]*", v)
        if m:
            return m.group(0)
    return " ".join(v for v in versions if v.strip()) or None


def _vendor(scanner: dict) -> str | None:
    m = scanner.get("manufacturer") or ""
    return "GE" if m.upper().startswith("GE ") else (m or None)


def _model_text(scanner: dict, info: dict, site: dict) -> tuple[str | None, str]:
    """1c: the DICOM model and release; else the site profile's model; else the header's
    major software number. The P-file's system ID is a site name, not a model, so it is not
    reported. NIfTI-MRS carries the model itself."""
    model = scanner.get("model") or info.get("model")
    soft = scanner.get("software") or info.get("software")
    if model:
        return (f"{model}, software {soft}" if soft else model), HEADER
    if site.get("manufacturer_model"):
        return site["manufacturer_model"] + (f" (header software {soft})" if soft else ""), SITE
    return (f"model not in the header; software {soft}" if soft else None), HEADER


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
    return dict(scan=scan, man=man, acq=acq, info=info or {}, geom=geom, ctl=ctl, reg=reg,
                scanner=exam_scanner(data_dir))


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
    col = Column(name, "MRSI", [f["scan"] for f in facts], key=f"mrsi:{facts[0]['scan']}")
    col.all_scans = list(col.scans)
    f0 = facts[0]
    info, acq, geom, man, ctl = f0["info"], f0["acq"], f0["geom"], f0["man"], f0["ctl"]
    desc = acq.get("series_desc") or (geom.series_desc if geom else "") or info.get("series_desc") or ""
    col.series_desc = desc
    prot = _protocol(site, desc)
    # 1. hardware
    fld = info.get("field_t")
    mhz = info.get("frequency_mhz") or acq.get("center_frequency_mhz")
    col.put("1a", f"{fld:g} T ({mhz:.3f} MHz)" if fld and mhz else (f"{mhz:.3f} MHz" if mhz else None), HEADER)
    col.put("1b", info.get("manufacturer") or _vendor(f0["scanner"]), HEADER)
    col.put("1c", *_model_text(f0["scanner"], info, site))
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
        col.put("2b", f"PRESS-localized slab, box center R {c[0]:.0f} A {c[1]:.0f} S {c[2]:.0f} mm (scanner RAS); "
                      f"analyzed regions: " + ", ".join(sorted({s for f in facts for s in f['reg'].get('structure', pd.Series(dtype=str)).unique()})),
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


def _voxel_key(v: str):
    """``svs9`` before ``svs10``; NIfTI ids (``svsnii_…``) after the numbered ones."""
    m = re.fullmatch(r"svs(\d+)(?:_(\d+))?", v)
    return (0, int(m.group(1)), int(m.group(2) or 0), "") if m else (1, 0, 0, v)


def _svs_columns(study: str, out_root: Path, data_dir: Path | None, site: dict,
                 voxels_by_column: dict | None = None) -> list[Column]:
    """One column per single-voxel sequence / TE / TR. ``voxels_by_column``:
    ``{column key: [voxel ids]}`` restricts a column to those voxels (every value in it is
    then computed from them alone); a column not named, or an empty list, keeps all."""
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
        key = f"svs:{psd}:{te}:{tr}"
        everything = sorted(voxels, key=_voxel_key)
        wanted = (voxels_by_column or {}).get(key) or []
        voxels = [v for v in everything if v in wanted] or everything
        col = Column(f"SVS {psd} TE {te}", "SVS", voxels, key=key)
        col.all_scans = everything
        info = next((infos[v] for v in voxels if v in infos), {})
        g0 = next((geoms[v] for v in voxels if v in geoms), None)
        desc = info.get("series_desc") or (g0.series_desc if g0 else "")
        col.series_desc = desc
        prot = _protocol(site, desc)
        fld, mhz = info.get("field_t"), info.get("frequency_mhz")
        col.put("1a", f"{fld:g} T ({mhz:.3f} MHz)" if fld and mhz else None, HEADER)
        scanner = exam_scanner(data_dir)
        col.put("1b", info.get("manufacturer") or _vendor(scanner), HEADER)
        col.put("1c", *_model_text(scanner, info, site))
        coil = site.get("rf_coils")
        hdr_coil = f"header coil name {info['receive_coil']}" if info.get("receive_coil") else ""
        col.put("1d", "; ".join(x for x in (coil, hdr_coil) if x), SITE if coil else HEADER)
        col.put("1e", site.get("additional_hardware"), SITE)
        seq = prot.get("sequence")
        # the voxels' series descriptions differ (2b lists them), so 2a names the psd only
        col.put("2a", f"{seq} [psd {psd}]" if seq else (f"psd {psd}" if info.get("psd") else None),
                SITE if seq else HEADER)
        locs, sizes = [], []
        for v in voxels:
            g = geoms.get(v)
            d = vox[vox.structure == v].series_desc.iloc[0] if not vox.empty and (vox.structure == v).any() else v
            if g is not None:
                locs.append(f"{v} '{d}' (center R {g.press_center[0]:.0f} A {g.press_center[1]:.0f} "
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
        per_frame = ("" if any(layouts[v].pre_averaged for v in voxels if v in layouts)
                     else ", 1 average per frame")
        col.put("2e", f"{_rng(navg)} water-suppressed averages, {_rng(nw)} unsuppressed water references"
                      f"{per_frame}" if navg else None, HEADER)
        lay = next((layouts[v] for v in voxels if v in layouts), None)
        col.put("2f", f"SW {lay.spectral_width:g} Hz, {lay.points} points" if lay else None, HEADER)
        col.put("2g", prot.get("water_suppression"), SITE)
        col.put("2h", site.get("shimming"), SITE)
        col.put("2i", "retrospective: frame-by-frame phase correction from each frame's water before averaging",
                SPECTROSURFER)
        ctl, lcver = _svs_fit_settings(out_root, study, voxels)
        col.put("3a", f"SpectroSurfer {_svs_pipeline_version(out_root, study, voxels)}; "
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


def build(study: str, out_root, data_root=None, site_path=None, voxels: dict | None = None) -> Checklist:
    """``voxels``: ``{SVS column key: [voxel ids]}``, the single voxels each SVS column
    reports (default: all)."""
    out_root = Path(out_root).expanduser()
    data_dir = _find_data_dir(Path(data_root).expanduser(), study) if data_root else None
    if data_dir is None:
        # run from outside the data root: the single-voxel manifest records the folder
        from ..svs.cli import read_svs_manifest
        src = read_svs_manifest(out_root, study).get("data_dir")
        data_dir = Path(src) if src and Path(src).is_dir() else None
    site, overrides, files = site_layers(out_root, study, site_path)
    notes = [f"site profile: {', '.join(map(str, files))}" if files else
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
    cols += _svs_columns(study, out_root, data_dir, site, voxels)
    if not cols:
        raise ValueError(f"no SpectroSurfer outputs for {study} in {out_root}")
    for c in cols:                      # every item present, so unknowns are counted and shown
        for _sec, item, _label in ROWS:
            c.values.setdefault(item, ("not recorded", NOT_RECORDED))
        for item, text in (overrides.get(c.key) or {}).items():     # browser edits, last
            if item in c.values:
                c.values[item] = (str(text), EDITED)
    check = Checklist(study=study, columns=cols, notes=notes)
    check.methods_override = (overrides.get("_methods") or None)
    return check


# ---- browser builder: figures, composition, methods, selection (2026-11-03) ------

#: items that take figures, in document order
FIGURE_ITEMS = ("2b", "4a", "4d")
#: single-voxel items computed from the chosen voxels (edits of them go when the set changes)
VOXEL_ITEMS = ("2b", "2c", "2d", "2e", "2f", "4a", "4b", "4c", "4d")


def figure_candidates(check: Checklist, out_root) -> dict:
    """``{column key: {item: [{id, label, path}]}}``: the PNGs each checklist item can show.

    MRSI: 2b Rx (A), grid (D), grid seg (E); 4a spectral grid (C); 4d each regional fit,
    spectra on seg (CE). SVS: 2b box and seg views; 4a MEGRE view; 4d each voxel's fit.
    """
    from ..web.discovery import MRSI_PANELS, _figures_dir_for, regional_pdfs, region_label
    out_root = Path(out_root).expanduser()
    fdir = _figures_dir_for(out_root, check.study, None)
    label = dict(MRSI_PANELS)
    where = {"2b": ("panelA", "panelD", "panelE"), "4a": ("panelC",), "4d": ("panelCE",)}
    out: dict = {}
    for c in check.columns:
        items: dict = {i: [] for i in FIGURE_ITEMS}
        if c.kind == "MRSI":
            for scan in c.scans:
                for item, panels in where.items():
                    for pn in panels:
                        p = fdir / f"{scan}_{pn}.png" if fdir else None
                        if p is not None and p.is_file():
                            items[item].append({"id": f"{scan}:{pn}", "label": f"{scan} {label[pn]}", "path": str(p)})
                for pdf in regional_pdfs(out_root, scan):
                    png = pdf.with_suffix(".png")
                    if png.is_file():
                        items["4d"].append({"id": f"{scan}:fit:{region_label(pdf, scan)}",
                                            "label": f"{scan} {region_label(pdf, scan)} fit", "path": str(png)})
        else:
            for v in c.scans:
                for item, suffix in (("2b", "box"), ("2b", "seg"), ("4a", "megre")):
                    for prefix in dict.fromkeys(x for x in (fdir.name[: -len("_figures")] if fdir else "",
                                                            check.study) if x):
                        p = fdir / f"{prefix}_{v}_{suffix}.png" if fdir else None
                        if p is not None and p.is_file():
                            items[item].append({"id": f"{v}:{suffix}", "label": f"{v} {suffix}", "path": str(p)})
                            break
                png = out_root / f"{check.study}_svs" / f"{check.study}_{v}.png"
                if png.is_file():
                    items["4d"].append({"id": f"{v}:fit", "label": f"{v} fit", "path": str(png)})
        out[c.key] = items
    return out


def svs_composition_table(out_root, study: str, voxels) -> tuple[list[str], list[list[str]]]:
    """``(header, rows)``: tissue and structure fractions of the chosen single voxels
    (``<study>_<voxel>_composition.csv``); a structure all voxels miss is left out."""
    out_root = Path(out_root).expanduser()
    comp, box = {}, {}
    for v in voxels:
        p = out_root / f"{study}_{v}_composition.csv"
        if not p.is_file():
            continue
        raw = pd.read_csv(p).dropna(subset=["region"]).set_index("region")["fraction"]
        box[v] = f"{raw.get('box_mm', '')} mm, {raw.get('volume_ml', '')} mL".strip(", ")
        num = pd.to_numeric(raw, errors="coerce")
        comp[v] = num[~num.index.isin(["named_total", "volume_ml", "sample_mm"])].dropna()
    if not comp:
        return [], []
    regions = list(dict.fromkeys(r for s in comp.values() for r in s.index))
    head = [r for r in ("gm", "wm", "csf") if r in regions]
    rest = [r for r in regions if r not in head and any(comp[v].get(r, 0) > 0.005 for v in comp)]
    header = ["Region"] + list(comp)
    rows = [["box"] + [box[v] for v in comp]]
    rows += [[r.upper() if r in ("gm", "wm", "csf") else r] + [f"{100 * float(comp[v].get(r, 0.0)):.0f} %" for v in comp]
             for r in head + rest]
    return header, rows


def methods_text(check: Checklist, keys=None) -> str:
    """One methods paragraph from the same facts as the checklist (the chosen columns).
    Facts nothing records are left out rather than written as gaps."""
    if check.methods_override:
        return check.methods_override
    cols = [c for c in check.columns if keys is None or c.key in keys]
    if not cols:
        return ""

    def v(c, item):
        t, src = c.values.get(item, ("", NOT_RECORDED))
        return "" if src == NOT_RECORDED else t

    def clause(label, *texts):
        body = "; ".join(t for t in texts if t)
        return f"{label}{body}." if body else ""

    first = cols[0]
    parts = [clause("Data were acquired at ", " ".join(x for x in (v(first, "1a"), v(first, "1b") and
                                                                    f"on a {v(first, '1b')} scanner",
                                                                    v(first, "1c") and f"({v(first, '1c')})") if x)),
             clause("RF coils: ", v(first, "1d"))]
    for c in cols:
        what = "MRSI" if c.kind == "MRSI" else "Single-voxel MRS"
        parts.append(clause(f"{what} ({c.name}): ", v(c, "2a"), v(c, "2d"), v(c, "2c"), v(c, "2e"), v(c, "2f")))
    parts += [clause("Water suppression: ", v(first, "2g")), clause("Shimming: ", v(first, "2h")),
              clause("Motion correction: ", v(first, "2i"))]
    for c in [c for c in cols if c.kind == "MRSI"][:1] + [c for c in cols if c.kind == "SVS"][:1]:
        kind = "MRSI" if c.kind == "MRSI" else "single voxel"
        parts += [clause(f"Analysis ({kind}): ", v(c, "3a")), clause("Processing: ", v(c, "3b")),
                  clause("Quantification: ", v(c, "3d")), clause("Output: ", v(c, "3c"))]
    for c in cols:
        parts.append(clause(f"Data quality ({c.name}): ", v(c, "4a"), v(c, "4b")))
    return " ".join(p for p in parts if p)


def selection_path(out_root, study: str) -> Path:
    return Path(out_root).expanduser() / f"{study}_mrsinmrs_selection.json"


def load_selection(out_root, study: str) -> dict:
    p = selection_path(out_root, study)
    return json.loads(p.read_text()) if p.is_file() else {}


def save_selection(out_root, study: str, selection: dict) -> Path:
    """``{columns: [keys], figures: {key: {item: [ids]}}, composition: [voxels], methods: bool}``."""
    p = selection_path(out_root, study)
    p.write_text(json.dumps(selection, indent=1))
    return p


def next_docx_path(out_root, study: str, today=None) -> Path:
    """``<study>_MRSinMRS_<YYYYMMDD>[_n].docx``: never overwrites an earlier export."""
    from datetime import date
    out_root = Path(out_root).expanduser()
    stem = f"{study}_MRSinMRS_{(today or date.today()):%Y%m%d}"
    p, n = out_root / f"{stem}.docx", 2
    while p.exists():
        p, n = out_root / f"{stem}_{n}.docx", n + 1
    return p
