"""Resolve a study from any supported on-disk source into the canonical layout.

The rest of the pipeline expects a study directory holding
``<exam>_<series>_<n>_pfile.7/`` (with a ``P*.7`` inside) and
``<exam>_<series>_<n>.dicom/`` DICOM series, discovered by name. Real downloads
rarely arrive that way. This module detects the layout and *stages* a normalized
view into a cache directory -- extracting what is zipped, symlinking what is raw
-- so ``mrsi-recon``/``mrsi-svs``/``mrsi-segment`` and the GUI can read anything
through one door.

Three layouts are handled:

* **standard** -- already ``<exam>_<series>_<n>_pfile.7/`` and ``*.dicom/`` at the
  top. Returned as-is; nothing is staged.
* **flywheel** -- a CNI ``spectrowips/<subject>/<exam>/<acq-label>/`` download,
  where each acquisition holds ``<exam>_<series>_<n>_pfile.7.zip`` (a zip of
  ``<exam>_<series>_<n>_pfile.7/P*.7.gz``) and ``<exam>_<series>_<n>.dicom.zip``
  (a zip of ``<exam>_<series>_<n>.dicom/*``). The zips already carry the
  canonical names inside, so staging is extract + gunzip the inner ``.7.gz``.
* **scanner_export** -- raw ``P#####.7`` at the top and DICOM series in bare
  numbered sub-directories (``002``), the exam in a ``<exam>_<date>`` folder name
  but not in the P-file or series-directory names. The exam and series come from
  the file *headers* (P-file ``rhe_ex_no``/``rhs_se_no``; DICOM ``StudyID``/
  ``SeriesNumber``), and each is symlinked into a canonical name.

The **exam** is read header-first (authoritative), the directory name only a
fallback. The **label** -- the parent/subject directory name (``testcsi53``,
``troy_3t2_csf_null_9_14_26``) -- is preserved as the study's scan id, so outputs
stay recognisable rather than being keyed by a bare exam number.
"""

from __future__ import annotations

import gzip
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

#: Where staged studies are materialised. Keyed by label so repeated resolves of
#: one study reuse the extraction rather than repeating a 200 MB gunzip.
DEFAULT_CACHE = Path(tempfile.gettempdir()) / "mrsi_staged"

_PFILE_ZIP = re.compile(r"^(\d+)_(\d+)_(\d+)_pfile\.7\.zip$")
_DICOM_ZIP = re.compile(r"^(\d+)_(\d+)_(\d+)\.dicom\.zip$")
_CANON_PFILE_DIR = re.compile(r"^(\d+)_(\d+)_\d+_pfile\.7$")
_CANON_DICOM_DIR = re.compile(r"^(\d+)_(\d+)_\d+\.dicom$")


@dataclass
class StagedStudy:
    """A study resolved to the canonical layout, ready for the pipeline."""

    source: Path            # the root the user pointed at
    data_dir: Path          # canonical study dir to pass as --data-dir
    exam: str               # 5-digit exam number (header-first)
    label: str              # parent/subject dir name -> scan id
    layout: str             # "standard" | "flywheel" | "scanner_export"
    staged: bool            # whether anything was extracted/symlinked
    notes: list[str] = field(default_factory=list)


# --- decompression helpers -------------------------------------------------
def _gunzip_to(src: Path, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo)


def _extract_zip(zip_path: Path, dest: Path) -> None:
    """Extract every member of ``zip_path`` under ``dest`` (skip Flywheel's JSON
    comment; the zip's own member paths are the canonical names)."""
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            if member.endswith("/"):
                continue
            target = dest / member
            if target.exists() and target.stat().st_size > 0:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as fi, open(target, "wb") as fo:
                shutil.copyfileobj(fi, fo)


def _symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        return
    dst.symlink_to(src.resolve())


# --- header readers --------------------------------------------------------
def _pfile_exam_series(path: Path) -> tuple[int, int]:
    """``(exam, series)`` from a raw P-file header."""
    from ..svs.pfile import _read_header

    h = _read_header(path)
    return int(h.rhe_ex_no), int(h.rhs_se_no)


def _dicom_series(dicom_dir: Path) -> tuple[int, str, str] | None:
    """``(series_number, study_id, description)`` from the first readable DICOM."""
    import pydicom

    for f in sorted(dicom_dir.iterdir()):
        if f.is_dir():
            continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
            sn = getattr(ds, "SeriesNumber", None)
            if sn is None:
                continue
            return (int(sn), str(getattr(ds, "StudyID", "") or ""),
                    str(getattr(ds, "SeriesDescription", "") or ""))
        except Exception:
            continue
    return None


# --- detection -------------------------------------------------------------
def _is_standard(root: Path) -> bool:
    return any(_CANON_PFILE_DIR.match(d.name) or _CANON_DICOM_DIR.match(d.name)
               for d in root.iterdir() if d.is_dir())


def _flywheel_exam_dir(root: Path) -> Path | None:
    """The ``<exam>`` directory of a Flywheel download at/under ``root``.

    Accepts pointing at the exam dir, the subject dir, or a ``spectrowips`` tree
    that resolves to a single exam. Returns None if it is not a Flywheel dump or
    is ambiguous (several exams -- caller should pick a subject/exam).
    """
    zips = list(root.rglob("*_pfile.7.zip")) + list(root.rglob("*.dicom.zip"))
    if not zips:
        return None
    exam_dirs = set()
    for z in zips:
        for anc in z.parents:                    # nearest all-digit ancestor
            if anc.name.isdigit():
                exam_dirs.add(anc)
                break
    return exam_dirs.pop() if len(exam_dirs) == 1 else None


def _raw_pfiles(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("P*.7") if p.is_file())


# --- staging ---------------------------------------------------------------
def _stage_flywheel(exam_dir: Path, out: Path, notes: list[str]) -> str:
    """Extract the acquisition zips into ``out`` as the canonical layout."""
    exam = None
    for z in sorted(list(exam_dir.rglob("*_pfile.7.zip"))
                    + list(exam_dir.rglob("*.dicom.zip"))):
        m = _PFILE_ZIP.match(z.name) or _DICOM_ZIP.match(z.name)
        if not m:
            continue
        exam = exam or m.group(1)
        _extract_zip(z, out)
    # gunzip any P*.7.gz the pfile zips carried inside their canonical dirs
    for gz in out.rglob("P*.7.gz"):
        _gunzip_to(gz, gz.with_suffix(""))       # -> P*.7
    return exam or exam_dir.name


def _stage_scanner_export(root: Path, out: Path, notes: list[str]) -> str:
    """Symlink raw P-files and numbered DICOM series into canonical names."""
    exam = None
    seen: dict[int, int] = {}                    # series -> count (disambiguate)
    for p in _raw_pfiles(root):
        try:
            ex, se = _pfile_exam_series(p)
        except Exception as exc:
            notes.append(f"skipped {p.name}: unreadable header ({exc})")
            continue
        exam = exam or str(ex)
        seen[se] = seen.get(se, 0) + 1
        n = seen[se]                             # 1,2,... for repeated series
        _symlink(p, out / f"{ex}_{se}_{n}_pfile.7" / p.name)
        if n > 1:
            notes.append(f"series {se} has >1 P-file; staged as _{n} "
                         f"(pass --series to choose)")
    # DICOM series: bare numbered dirs (or any dir) holding .dcm/.MR files
    for d in sorted(root.rglob("*")):
        if not d.is_dir():
            continue
        if not any(f.is_file() for f in d.iterdir()):
            continue
        info = _dicom_series(d)
        if info is None:
            continue
        se, study_id, _desc = info
        ex = str(study_id) if study_id.isdigit() else (exam or "00000")
        exam = exam or (ex if ex.isdigit() else None)
        dest = out / f"{ex}_{se}_1.dicom"
        for f in d.iterdir():
            if f.is_file():
                _symlink(f, dest / f.name)
    return exam or "00000"


def resolve_study(root: str | Path, *, cache: Path = DEFAULT_CACHE,
                  force: bool = False) -> StagedStudy:
    """Resolve ``root`` (any supported layout) to a canonical study directory.

    ``force`` re-stages even if the cache already holds it.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")
    notes: list[str] = []

    # 1) already canonical -> no staging.
    if _is_standard(root):
        from .config import detect_scan_id
        from ..imaging.discover import detect_exam
        exam = detect_exam(root) or ""
        return StagedStudy(source=root, data_dir=root, exam=exam,
                           label=root.name, layout="standard", staged=False)

    # 2) Flywheel download.
    exam_dir = _flywheel_exam_dir(root)
    if exam_dir is not None:
        label = exam_dir.parent.name          # the subject (e.g. testcsi53)
        out = cache / label
        if force and out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        exam = _stage_flywheel(exam_dir, out, notes)
        return StagedStudy(source=root, data_dir=out, exam=exam, label=label,
                           layout="flywheel", staged=True, notes=notes)

    # 3) scanner export: raw P*.7 at the top.
    if _raw_pfiles(root):
        label = root.name
        out = cache / label
        if force and out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        exam = _stage_scanner_export(root, out, notes)
        return StagedStudy(source=root, data_dir=out, exam=exam, label=label,
                           layout="scanner_export", staged=True, notes=notes)

    raise ValueError(
        f"{root}: no P-files found in any recognised layout (standard "
        f"<exam>_<series>_*pfile.7/, Flywheel *_pfile.7.zip, or raw P*.7)")


@dataclass
class StudyInfo:
    """A cheap description of a source, without extracting anything."""

    layout: str            # "standard" | "flywheel" | "scanner_export" | "unknown"
    exam: str | None
    label: str
    n_pfiles: int
    #: The directory to hand :func:`resolve_study` for THIS study -- the study
    #: root, or, for one exam picked out of a multi-subject dump, its exam dir.
    path: Path | None = None

    def choice_label(self) -> str:
        """One line for a picker: ``testcsi53 · exam 32599 · 7 P-files``."""
        exam = f" · exam {self.exam}" if self.exam else ""
        return f"{self.label}{exam} · {self.n_pfiles} P-file{'s' if self.n_pfiles != 1 else ''}"

    def summary(self) -> str:
        if self.layout == "unknown":
            return ""
        stage = " (staged on run)" if self.layout != "standard" else ""
        exam = f" · exam {self.exam}" if self.exam else ""
        return (f"{self.layout} · {self.label}{exam} · "
                f"{self.n_pfiles} P-file{'s' if self.n_pfiles != 1 else ''}{stage}")


def detect_study(root: str | Path) -> StudyInfo:
    """Identify a source's layout/exam/label WITHOUT extracting (for the GUI).

    Reads at most one P-file header (for scanner exports) and zip *names* (for
    Flywheel) -- never a 200 MB gunzip. ``layout='unknown'`` for a directory that
    is none of the three.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        return StudyInfo("unknown", None, root.name if root.name else "", 0)

    if _is_standard(root):
        from ..imaging.discover import detect_exam
        n = sum(1 for d in root.iterdir()
                if d.is_dir() and _CANON_PFILE_DIR.match(d.name))
        return StudyInfo("standard", detect_exam(root), root.name, n)

    exam_dir = _flywheel_exam_dir(root)
    if exam_dir is not None:
        zips = list(exam_dir.rglob("*_pfile.7.zip"))
        exam = next((m.group(1) for z in zips
                     if (m := _PFILE_ZIP.match(z.name))), exam_dir.name)
        return StudyInfo("flywheel", exam, exam_dir.parent.name, len(zips))

    raw = _raw_pfiles(root)
    if raw:
        try:
            exam = str(_pfile_exam_series(raw[0])[0])
        except Exception:
            exam = None
        return StudyInfo("scanner_export", exam, root.name, len(raw))

    return StudyInfo("unknown", None, root.name, 0)


def enumerate_studies(root: str | Path) -> list[StudyInfo]:
    """Every study under ``root`` (for a multi-subject Flywheel dump), no extract.

    Pointed at a ``spectrowips`` tree with many subjects, returns one
    :class:`StudyInfo` per ``<subject>/<exam>`` (``.path`` is that exam dir, ready
    for :func:`resolve_study`). Pointed at a single study (one exam, a scanner
    export, or a standard dir) returns a one-element list. Empty if unrecognised.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        return []

    exam_dirs: set[Path] = set()
    for z in list(root.rglob("*_pfile.7.zip")) + list(root.rglob("*.dicom.zip")):
        for anc in z.parents:                    # nearest all-digit ancestor
            if anc.name.isdigit():
                exam_dirs.add(anc)
                break
    if len(exam_dirs) > 1:
        out = []
        for ed in sorted(exam_dirs, key=lambda p: (p.parent.name, p.name)):
            zips = list(ed.rglob("*_pfile.7.zip"))
            exam = next((m.group(1) for z in zips
                         if (m := _PFILE_ZIP.match(z.name))), ed.name)
            out.append(StudyInfo("flywheel", exam, ed.parent.name, len(zips), path=ed))
        return out

    info = detect_study(root)
    if info.layout == "unknown":
        return []
    info.path = root
    return [info]


def resolve_data_dir(data_dir: str | Path, scan_id: str | None = None, *,
                     cache: Path = DEFAULT_CACHE) -> tuple[StagedStudy, Path, str | None]:
    """CLI/GUI entry point: stage ``data_dir`` if needed.

    Returns ``(study, data_dir_to_use, scan_id_to_use)``. For a **staged** source
    (Flywheel or scanner export) the study *label* becomes the scan id unless the
    caller gave one, so outputs stay keyed by ``testcsi53`` rather than a bare
    exam number. A **standard** study is passed through untouched, and its scan id
    is left to the caller's usual ``detect_scan_id`` (behaviour unchanged).
    """
    study = resolve_study(data_dir, cache=cache)
    sid = scan_id
    if study.staged and scan_id is None:
        sid = study.label
    return study, study.data_dir, sid
