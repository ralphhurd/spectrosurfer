"""Map the shared output tree to a per-study set of viewable/downloadable artifacts.

Everything here reads what the CLIs already wrote; it reuses the same discovery
the desktop GUI uses (:mod:`mrsi_pipeline.io.sources`,
:mod:`mrsi_pipeline.io.config`) so the two never disagree about what a study is.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..io.config import completed_fits
from ..io.sources import detect_study, enumerate_studies


@dataclass
class StudyView:
    """One study and the outputs found for it under the output root."""
    base: str                       # base scan id (== study dir name for these sources)
    label: str
    exam: str | None
    layout: str
    n_sources: int
    mrsi_fits: list[str] = field(default_factory=list)  # scan ids with a *_r_subcort.csv
    has_svs: bool = False
    figures_dir: str | None = None   # name of the <exam>_figures dir, if found
    #: Where the raw study was found under the data root -- a top-level study dir,
    #: or a Flywheel ``<subject>/<exam>`` dir nested deeper (``cni/spectrowips/
    #: testcsi35/25838``). What segment/fit jobs are pointed at.
    source: Path | None = None
    #: Other raw folders under the data root with the same study name. Only the
    #: first (``source``) is used, and they would share its outputs, so the study
    #: list warns (CNI admin review, 2026-12-03).
    duplicates: list[Path] = field(default_factory=list)

    @property
    def n_mrsi(self) -> int:
        return len(self.mrsi_fits)


def _bases_in_output(output_root: Path) -> set[str]:
    """Study bases discoverable from the output tree alone (fitted, raw not here).

    Uses the two file/dir names that strip cleanly to a base: ``<base>_seg`` and
    ``<base>_svs_results.csv``. Deliberately not the MRSI ``*_r_subcort.csv``,
    whose ``<base>_<series>`` split is ambiguous when the base itself ends in a
    number (a date, like ``..._9_18_26``); the per-base ``completed_fits`` finds
    those once the base is known.
    """
    bases: set[str] = set()
    for d in output_root.glob("*_seg"):
        if d.is_dir():
            bases.add(d.name[: -len("_seg")])
    for f in output_root.glob("*_svs_results.csv"):
        bases.add(f.name[: -len("_svs_results.csv")])
    return bases


def _figures_dir_for(output_root: Path, base: str, exam: str | None) -> Path | None:
    """The ``<exam>_figures`` directory for a study.

    Prefers the exam-named directory; falls back to whichever ``*_figures`` dir
    holds a file named for this base (panel C is written ``<base>_<ident>...``),
    so a study whose exam we could not read is still linked to its figures.
    """
    if exam:
        d = output_root / f"{exam}_figures"
        if d.is_dir():
            return d
    for d in sorted(output_root.glob("*_figures")):
        if d.is_dir() and next(d.glob(f"{base}_*"), None) is not None:
            return d
    return None


def find_siemens_sessions(folder: Path) -> list[Path]:
    from ..svs.siemens import find_siemens_sessions as _find
    return _find(folder)


def _related(a: Path | None, b: Path | None) -> bool:
    """The same raw folder, or one inside the other (a subject and its exam dir)."""
    if a is None or b is None:
        return True
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def _put(views: dict, v: StudyView) -> None:
    """Add ``v`` unless its name is taken; a different folder of that name is noted."""
    have = views.get(v.base)
    if have is None:
        views[v.base] = v
    else:
        _note_duplicate(have, v.source)


def _note_duplicate(have: StudyView, source: Path | None) -> None:
    if not _related(have.source, source) and all(not _related(d, source) for d in have.duplicates):
        have.duplicates.append(Path(source))


def list_studies(data_root: str | Path | None, output_root: str | Path) -> list[StudyView]:
    """Every study that has something to show, newest label last (sorted).

    The study list is the raw studies on the server (``data_root``); any base that
    was fitted but whose raw data is not on this box is added as ``output-only``,
    so nothing already computed is hidden.
    """
    output_root = Path(output_root).expanduser()
    views: dict[str, StudyView] = {}

    data_root_p = Path(data_root).expanduser() if data_root else None
    if data_root_p is not None and data_root_p.is_dir():
        for s in enumerate_studies(data_root_p):
            base = s.label  # scanner-export/standard: the dir name is the scan id
            # First found wins: the same subject can sit in two trees (e.g. a
            # compacted copy beside the original); either holds the same data.
            _put(views, StudyView(base=base, label=s.label, exam=s.exam,
                                  layout=s.layout, n_sources=s.n_pfiles, source=s.path))
        # enumerate_studies is Flywheel-first and skips a top-level scanner-export
        # or standard study dir (like troy) when a Flywheel tree sits beside it.
        # Scan the immediate subdirectories to pick those up too, so an unfitted
        # study is still reachable to segment/fit from the browser.
        for sub in sorted(data_root_p.iterdir()):
            if not sub.is_dir():
                continue
            if sub.name in views:
                _note_duplicate(views[sub.name], sub)
                continue
            s = detect_study(sub)
            if s.layout in ("scanner_export", "standard", "nifti_mrs"):
                _put(views, StudyView(
                    base=s.label, label=s.label, exam=s.exam, layout=s.layout,
                    n_sources=s.n_pfiles, source=sub))
            elif s.layout in ("siemens", "unknown"):
                # A container of studies one level down (``mrsi_sims/sim_cortical``,
                # the simulated studies): each standard / scanner-export child is
                # its own study, reachable to compute like a top-level one.
                if s.layout == "unknown":
                    for child in sorted(sub.iterdir()):
                        if not child.is_dir():
                            continue
                        if child.name in views:
                            _note_duplicate(views[child.name], child)
                            continue
                        cs = detect_study(child)
                        if cs.layout in ("scanner_export", "standard", "nifti_mrs"):
                            _put(views, StudyView(
                                base=cs.label, label=cs.label, exam=cs.exam,
                                layout=cs.layout, n_sources=cs.n_pfiles, source=child))
                # Siemens sessions: the folder itself, or sessions a few levels
                # down (``Siemens piglet PRESS/No-Surgery``), one entry each.
                for child in find_siemens_sessions(sub):
                    cs = detect_study(child)
                    _put(views, StudyView(
                        base=cs.label, label=cs.label, exam=None, layout="siemens",
                        n_sources=cs.n_pfiles, source=child))

    if output_root.is_dir():
        for base in _bases_in_output(output_root):
            if base in views:
                continue
            # enumerate_studies is Flywheel-oriented and skips a top-level
            # scanner-export dir when a Flywheel tree sits beside it, so enrich a
            # base that has its own directory on the server rather than calling
            # it "output-only".
            sub = data_root_p / base if data_root_p else None
            if sub is not None and sub.is_dir():
                s = detect_study(sub)
                views[base] = StudyView(base=base, label=base, exam=s.exam,
                                        layout=s.layout, n_sources=s.n_pfiles,
                                        source=sub)
            else:
                # A study run from outside the data root (a downloaded folder on
                # the desktop): the single-voxel manifest says where it was and
                # which exam its figures are filed under.
                from ..svs.cli import read_svs_manifest
                man = read_svs_manifest(output_root, base)
                src = Path(man["data_dir"]) if man.get("data_dir") else None
                if src is not None and src.is_dir():
                    s = detect_study(src)
                    views[base] = StudyView(base=base, label=base, exam=man.get("exam") or s.exam,
                                            layout=s.layout, n_sources=s.n_pfiles, source=src)
                else:
                    views[base] = StudyView(base=base, label=base, exam=man.get("exam"),
                                            layout="output-only", n_sources=0)
        for v in views.values():
            v.mrsi_fits = completed_fits(output_root, v.base)
            v.has_svs = (output_root / f"{v.base}_svs_results.csv").is_file()
            fd = _figures_dir_for(output_root, v.base, v.exam)
            v.figures_dir = fd.name if fd else None

    # Keep a study if it has been fitted OR its raw data is on the server (so an
    # unfitted study is still reachable to segment/fit from the browser).
    return sorted((v for v in views.values()
                   if v.mrsi_fits or v.has_svs or v.n_sources > 0),
                  key=lambda v: v.label)


def find_study(data_root: str | Path | None, output_root: str | Path,
               base: str) -> StudyView | None:
    for v in list_studies(data_root, output_root):
        if v.base == base:
            return v
    return None


def read_table(path: Path, max_rows: int = 2000) -> tuple[list[str], list[list[str]]]:
    """A CSV as ``(header, rows)`` for HTML rendering; truncated defensively."""
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        rows = list(reader)
    if not rows:
        return [], []
    return rows[0], rows[1 : 1 + max_rows]


def svs_pdfs(output_root: Path, base: str) -> list[Path]:
    """Per-voxel LCModel fit PDFs for a study's single-voxel acquisitions."""
    d = output_root / f"{base}_svs"
    return sorted(d.glob("*.pdf")) if d.is_dir() else []


def svs_composition_csvs(output_root: Path, base: str) -> list[Path]:
    """Per-voxel tissue-composition CSVs for the single-voxel acquisitions."""
    return sorted(list(output_root.glob(f"{base}_svs*_composition.csv"))
                  + list(output_root.glob(f"{base}_spf*_composition.csv")))


def scan_warnings(output_root: Path, scan_id: str) -> list[str]:
    """Acquisition warnings for one MRSI scan, from its recon manifest.

    Manifests written since 2026-11-29 carry ``acquisition_warnings``. Older
    ones don't, so the check is redone from the manifest's series description
    and the P-file header when that file is still reachable; if it isn't,
    nothing is claimed.
    """
    import json

    path = Path(output_root) / f"{scan_id}_recon_manifest.json"
    try:
        man = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    if "acquisition_warnings" in man:
        return list(man["acquisition_warnings"] or [])
    from ..analysis.gates import freq_dir_warning
    fd = (man.get("acquisition") or {}).get("freq_dir")
    if fd is None:
        try:
            from ..recon.pfile_data import read_layout
            fd = read_layout(man.get("pfile", "")).freq_dir
        except Exception:  # noqa: BLE001 - the P-file may be gone; say nothing
            return []
    desc = (man.get("quality_gate") or {}).get("series_desc") or \
        (man.get("acquisition") or {}).get("series_desc") or ""
    w = freq_dir_warning(fd, desc)
    return [w] if w else []


def regional_spectra(output_root: Path, scan_id: str) -> list[Path]:
    """An MRSI fit's per-anatomical-region spectra: the fit plot + numbers per
    region (acc, caud, …), from ``<scan>_regions/``. The bulky recon intermediates
    (.RAW/.PS/.CONTROL/.tab) are left out -- the .pdf is the regional spectrum, the
    .csv its metabolite table."""
    d = output_root / f"{scan_id}_regions"
    if not d.is_dir():
        return []
    return sorted(list(d.glob("*.pdf")) + list(d.glob("*.csv")))


def regional_pdfs(output_root: Path, scan_id: str) -> list[Path]:
    """An MRSI fit's regional LCModel fit PDFs (``<scan>_regions/<scan>_<region>.pdf``)."""
    d = output_root / f"{scan_id}_regions"
    return sorted(d.glob("*.pdf")) if d.is_dir() else []


def region_label(path: Path, scan_id: str) -> str:
    """``troy_..._8_2_caud.pdf`` -> ``caud``: the region token, for a link label."""
    stem = Path(path).stem
    return stem[len(scan_id) + 1:] if stem.startswith(scan_id + "_") else stem


#: An MRSI series' figures, in the order the study page lists them:
#: (file suffix, link label). Files are ``<scan>_<suffix>.png``.
MRSI_PANELS = (
    ("panelA", "Rx (A)"),
    ("panelB", "phase (B)"),
    ("panelC", "spectral grid (C)"),
    ("panelD", "grid (D)"),
    ("panelE", "grid seg (E)"),
    ("panelCE", "spectra on seg (CE)"),
    ("megre", "megre"),
)

#: The panels shown as thumbnails in an MRSI series' gallery row (the rest are links).
MRSI_THUMBS = ("panelA", "panelCE", "megre")

#: A single voxel's figures: (file suffix, link label). ``<prefix>_svs<N>_<suffix>.png``.
SVS_PANELS = (("box", "box"), ("seg", "seg."), ("megre", "megre"))


def _exam_of(figures_dir: str | None) -> str:
    return figures_dir[: -len("_figures")] if figures_dir and figures_dir.endswith("_figures") else ""


def scan_figures(output_root: Path, figures_dir: str | None, scan_id: str,
                 only_scan: bool = False) -> dict[str, Path]:
    """One MRSI series' figure PNGs, keyed by :data:`MRSI_PANELS` suffix.

    Scan-named files (``testcsi30_8_panelA.png``) are this series' own. An
    exam-named one (``25741_panelA.png``, an imaging-tab export or mrsi-segment's
    panel E) is drawn from whichever series was exported last, so it is credited
    to a series only when the study has just the one (``only_scan``).
    """
    if not figures_dir:
        return {}
    d = output_root / figures_dir
    exam = _exam_of(figures_dir)
    out: dict[str, Path] = {}
    for suffix, _ in MRSI_PANELS:
        p = d / f"{scan_id}_{suffix}.png"
        if not p.is_file() and only_scan and exam:
            p = d / f"{exam}_{suffix}.png"
        if p.is_file():
            out[suffix] = p
    return out


def _svs_ident(name: str, prefix: str) -> str | None:
    """``<prefix>_svs3_1_box.png`` -> ``3_1``; ``<prefix>_svs10.pdf`` -> ``10``.

    A series acquired twice is ``<series>_<n>`` (troy's svs3_1 / svs3_2), so the
    id is digits with an optional ``_<digits>`` -- not "up to the first _", which
    read 3_1's figures as voxel 3's and left 3_1 without any.
    """
    m = _SVS_NAME.match(name[len(prefix):]) if name.startswith(prefix) else None
    return (m.group(2) or m.group(4)) if m else None


#: ``_svs<id>`` or ``_spf<id>``: the SVS path writes an SPF series' fit as
#: ``<base>_spf14.pdf`` (its box view is still ``<exam>_svs14_box.png``).
_SVS_NAME = re.compile(r"^_(svs|spf)(\d+(?:_\d+)?)(?=[_.])"
                       # a NIfTI-MRS voxel, ``nii_<stem>`` (svs/nifti.py series_id): its stem
                       # may hold "_", so it ends only where a known file ending begins
                       r"|^_(svs)(nii_\w+?)(?=\.pdf$|_composition\.csv$|_(?:box|seg|megre)\.png$)")


def _ident_key(ident: str):
    if ident.startswith("nii_"):             # NIfTI voxels after the numbered series, by name
        return (float("inf"), ident)
    return tuple(int(x) for x in ident.split("_"))


def svs_voxels(output_root: Path, figures_dir: str | None, base: str) -> list[dict]:
    """Every single voxel of a study with what exists for it: the LCModel fit PDF,
    the tissue-composition CSV and the box / seg. / megre figures. In series order.
    """
    rows: dict[str, dict] = {}

    def row(ident):
        return rows.setdefault(ident, {"ident": ident, "label": f"{base}_SVS{ident}"})

    for p in svs_pdfs(output_root, base):
        if (i := _svs_ident(p.name, base)) is not None:
            row(i)["fit"] = p
            if (_SVS_NAME.match(p.name[len(base):]).group(1) or "svs") == "spf":
                row(i)["label"] = f"{base}_SPF{i}"
    for p in svs_composition_csvs(output_root, base):
        if (i := _svs_ident(p.name, base)) is not None:
            row(i)["composition"] = p
    if figures_dir and (output_root / figures_dir).is_dir():
        d = output_root / figures_dir
        for prefix in dict.fromkeys(x for x in (_exam_of(figures_dir), base) if x):
            for suffix, _ in SVS_PANELS:
                for p in d.glob(f"{prefix}_svs*_{suffix}.png"):
                    i = _svs_ident(p.name, prefix)
                    if i is not None and p.name == f"{prefix}_svs{i}_{suffix}.png":
                        row(i).setdefault(suffix, p)
    # Repeats of one series share a prescription: a repeat without its own box /
    # seg. view borrows its sibling's rather than showing none.
    for ident, r in rows.items():
        if ident.startswith("nii_"):         # a NIfTI voxel is its own acquisition
            continue
        base = ident.split("_")[0]
        for sib in sorted((k for k in rows if k.split("_")[0] == base and k != ident
                           and not k.startswith("nii_")),
                          key=_ident_key):
            for suffix, _ in SVS_PANELS:
                if suffix not in r and suffix in rows[sib]:
                    r[suffix] = rows[sib][suffix]
    return [rows[k] for k in sorted(rows, key=_ident_key)]


def figure_pngs(output_root: Path, figures_dir: str | None, base: str) -> list[Path]:
    """Every figure PNG of a study: each MRSI series' panels, then each single
    voxel's. What the bundle zip carries."""
    scans = completed_fits(output_root, base)
    out: list[Path] = []
    for scan in scans:
        out += scan_figures(output_root, figures_dir, scan, len(scans) == 1).values()
    for v in svs_voxels(output_root, figures_dir, base):
        out += [v[k] for k, _ in SVS_PANELS if k in v]
    return list(dict.fromkeys(out))


# --- regional results: Core / Alternate / All -----------------------------------

def select_metabolites(available: list[str], mset: str, alt: str = ""
                       ) -> tuple[list[str], str | None]:
    """The metabolites to show, by the desktop Results tab's rules, and an error.

    ``core``: :data:`~mrsi_pipeline.io.config.CORE_METABOLITES` that are present.
    ``alt``: a comma-separated list, matched case-insensitively and returned in
    the table's own spelling; an unknown name is an error (nothing is guessed).
    ``all``: every metabolite except the denominator.
    """
    from ..io.config import CORE_METABOLITES, DENOMINATOR

    if mset == "all":
        return [m for m in available if m != DENOMINATOR], None
    if mset == "alt":
        wanted = [w.strip() for w in alt.split(",") if w.strip()]
        if not wanted:
            return [], "type one or more metabolites, e.g. Lac, NAA+NAAG, GSH"
        lookup = {m.lower(): m for m in available}
        unknown = [w for w in wanted if w.lower() not in lookup]
        if unknown:
            return [], (f"not in this table: {', '.join(unknown)}. "
                        f"Available: {', '.join(available)}")
        return list(dict.fromkeys(lookup[w.lower()] for w in wanted)), None
    return [m for m in CORE_METABOLITES if m in available], None


def regional_table(output_root: Path, scan_id: str, mset: str = "core", alt: str = ""):
    """``(header, rows, source, error, note)`` for a scan's regional results.

    Reads ``<scan>_regional_results_all.csv`` (every metabolite) when present,
    else the Core-only ``<scan>_regional_results.csv`` with a note saying so.
    """
    output_root = Path(output_root)
    full = output_root / f"{scan_id}_regional_results_all.csv"
    core = output_root / f"{scan_id}_regional_results.csv"
    source = full if full.is_file() else core
    if not source.is_file():
        return None
    note = None if source == full else (
        "This study has only the Core table on disk; run mrsi-refresh to add "
        "every metabolite.")
    with source.open(newline="") as fh:
        data = list(csv.reader(fh))
    header, body = data[0], data[1:]
    if "metabolite" not in header:       # an old wide table: show it as it is
        return header, body, source, None, "Metabolite selection needs the long table format."
    i = header.index("metabolite")
    available = list(dict.fromkeys(r[i] for r in body))
    names, error = select_metabolites(available, mset, alt)
    order = {m: k for k, m in enumerate(names)}
    rows = [r for r in body if r[i] in order]
    return header, rows, source, error, note


#: Image files a user drops into a study folder: scanner prescription screenshots
#: (``<study>_Bilat_ACC.jpg``, troy's ``csi_prescription.jpg``) and the like.
SOURCE_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def source_images(source: Path | None) -> list[Path]:
    """The images directly inside a study's source folder (not its series folders),
    in name order. A TIFF with a JPEG/PNG of the same name beside it is the same
    screenshot twice, so only the browser-friendly copy is listed."""
    if source is None or not Path(source).is_dir():
        return []
    files = [f for f in Path(source).iterdir()
             if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in SOURCE_IMAGE_SUFFIXES]
    web = {f.stem for f in files if f.suffix.lower() in (".jpg", ".jpeg", ".png")}
    return sorted((f for f in files if not (f.suffix.lower() in (".tif", ".tiff") and f.stem in web)),
                  key=lambda f: f.name.lower())
