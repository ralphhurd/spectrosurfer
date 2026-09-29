"""Map the shared output tree to a per-study set of viewable/downloadable artifacts.

Everything here reads what the CLIs already wrote; it reuses the same discovery
the desktop GUI uses (:mod:`mrsi_pipeline.io.sources`,
:mod:`mrsi_pipeline.io.config`) so the two never disagree about what a study is.
"""
from __future__ import annotations

import csv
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
            views.setdefault(base, StudyView(base=base, label=s.label, exam=s.exam,
                                             layout=s.layout, n_sources=s.n_pfiles,
                                             source=s.path))
        # enumerate_studies is Flywheel-first and skips a top-level scanner-export
        # or standard study dir (like troy) when a Flywheel tree sits beside it.
        # Scan the immediate subdirectories to pick those up too, so an unfitted
        # study is still reachable to segment/fit from the browser.
        for sub in sorted(data_root_p.iterdir()):
            if not sub.is_dir() or sub.name in views:
                continue
            s = detect_study(sub)
            if s.layout in ("scanner_export", "standard"):
                views.setdefault(s.label, StudyView(
                    base=s.label, label=s.label, exam=s.exam, layout=s.layout,
                    n_sources=s.n_pfiles, source=sub))
            elif s.layout in ("siemens", "unknown"):
                # Siemens sessions: the folder itself, or sessions a few levels
                # down (``Siemens piglet PRESS/No-Surgery``), one entry each.
                for child in find_siemens_sessions(sub):
                    cs = detect_study(child)
                    views.setdefault(cs.label, StudyView(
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
                views[base] = StudyView(base=base, label=base, exam=None,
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
    return sorted(output_root.glob(f"{base}_svs*_composition.csv"))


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


def figure_pngs(output_root: Path, figures_dir: str | None, base: str) -> list[Path]:
    """Figure-2 panels and locator images relevant to a study, in panel order."""
    if not figures_dir:
        return []
    d = output_root / figures_dir
    if not d.is_dir():
        return []
    exam = figures_dir[: -len("_figures")] if figures_dir.endswith("_figures") else ""
    out: list[Path] = []
    for name in ("panelA", "panelB", "panelD", "panelE"):
        p = d / f"{exam}_{name}.png"
        if p.is_file():
            out.append(p)
    # Spectra over segmentation (recon/mrsi-figures name it by scan id; a GUI
    # export names it by exam), then panel C the same way.
    ce = sorted(d.glob(f"{base}_*panelCE.png"))
    out += ce or [p for p in [d / f"{exam}_panelCE.png"] if p.is_file()]
    c = sorted(d.glob(f"{base}_*panelC.png"))
    out += c or [p for p in [d / f"{exam}_panelC.png"] if p.is_file()]
    out += sorted(d.glob(f"{exam}_svs*_box.png")) + sorted(d.glob(f"{exam}_svs*_seg.png"))
    return out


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
