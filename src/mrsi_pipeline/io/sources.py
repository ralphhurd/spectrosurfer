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
    layout: str             # "standard" | "flywheel" | "scanner_export" | "siemens" | "nifti_mrs"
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
    # GE's exam number is an unsigned short; the header struct reads it signed, so
    # exam 34502 came back as -31034 and never matched its DICOM StudyID.
    return int(h.rhe_ex_no) & 0xFFFF, int(h.rhs_se_no)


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
def slug(name: str) -> str:
    """A folder name made safe as a scan id (``No Surgery`` -> ``No_Surgery``)."""
    return re.sub(r"[^\w.-]+", "_", name).strip("_")


def _siemens_acquisitions(root: Path) -> int:
    """How many immediate subfolders hold a Siemens MR Spectroscopy DICOM."""
    from ..svs.siemens import siemens_acquisitions
    return siemens_acquisitions(root)


def nifti_mrs_files(root: Path, recursive: bool = True) -> list[Path]:
    """NIfTI-MRS files under ``root`` (header intent ``mrs_v*``); header-only reads.
    ``recursive=False``: only files directly in ``root`` (study detection, so a folder
    of studies is not itself taken for one)."""
    try:
        import nibabel as nib
    except ImportError:
        return []
    out = []
    for p in sorted(Path(root).rglob("*.nii*") if recursive else Path(root).glob("*.nii*")):
        if not p.name.endswith((".nii", ".nii.gz")):
            continue
        try:
            intent = bytes(nib.load(str(p)).header["intent_name"]).split(b"\0")[0]
        except Exception:
            continue
        if intent.startswith(b"mrs_v"):
            out.append(p)
    return out


def nifti_mrsi_grids(root: Path) -> list[tuple[str, Path]]:
    """``(ident, path)`` per NIfTI-MRS MRSI grid under ``root`` (more than one voxel in
    space; single voxels go to mrsi-svs). ``ident`` is the file stem as a scan-id-safe
    name; header-only reads."""
    import nibabel as nib
    out = []
    for p in nifti_mrs_files(root):
        try:
            shape = nib.load(str(p)).shape[:3]
        except Exception:
            continue
        if shape[0] * shape[1] * shape[2] > 1:
            stem = p.name[: -len(".nii.gz")] if p.name.endswith(".nii.gz") else p.stem
            ident, k = slug(stem), 2
            while any(ident == i for i, _ in out):     # the same stem in two subfolders
                ident, k = f"{slug(stem)}_{k}", k + 1
            out.append((ident, p))
    return out


def nifti_t1(root: Path) -> Path | None:
    """A NIfTI-MRS study's T1: a non-MRS ``.nii``/``.nii.gz`` under ``root`` whose name
    contains "t1" (case-insensitive), e.g. ``T1w_anat.nii.gz``; None if there is none."""
    mrs = set(nifti_mrs_files(root))
    for p in sorted(Path(root).rglob("*.nii*")):
        if p.name.endswith((".nii", ".nii.gz")) and p not in mrs and "t1" in p.name.lower():
            return p
    return None


def _siemens_sessions_below(root: Path) -> list[Path]:
    """Siemens sessions under ``root`` (a study folder holding sessions)."""
    from ..svs.siemens import find_siemens_sessions
    return [p for p in find_siemens_sessions(root) if p != root]


def _is_standard(root: Path) -> bool:
    """Already a study the readers take as is: a canonical P-file/DICOM directory,
    or any ``*pfile.7/`` directory holding a ``P*.7``.

    The second form is what ``mrsi-sim-pfile`` writes (``sim_pfile.7/P00000.7``),
    and ``io.config.mrsi_pfiles`` has always read it. Requiring the canonical
    ``<exam>_<series>_<n>`` name here, ahead of that reader, made every simulated
    study fail to resolve.
    """
    dirs = [d for d in root.iterdir() if d.is_dir()]
    return any(_CANON_PFILE_DIR.match(d.name) or _CANON_DICOM_DIR.match(d.name)
               for d in dirs) or any(d.name.endswith("pfile.7") and any(d.glob("P*.7"))
                                     for d in dirs)


def _session_dir(z: Path, root: Path) -> Path | None:
    """The Flywheel session (exam) directory holding acquisition zip ``z``.

    Flywheel downloads are ``<subject>/<session>/<acquisition>/<zip>``. The session
    is normally the exam number (``32599``): the nearest all-digit ancestor. A
    session with no exam label is exported as ``unknown`` (testcsi57, 2026-12-03);
    that directory is the session too, when the zip is exam-named and it lies at or
    under ``root``. The exam itself is read from the zip names either way.
    """
    for anc in z.parents:                        # nearest all-digit ancestor
        if anc.name.isdigit():
            return anc
    if not (_PFILE_ZIP.match(z.name) or _DICOM_ZIP.match(z.name)):
        return None
    sess = z.parent.parent
    if sess.name.lower() == "unknown" and (sess == root or root in sess.parents):
        return sess
    return None


def _flywheel_exam_dir(root: Path) -> Path | None:
    """The ``<exam>`` directory of a Flywheel download at/under ``root``.

    Accepts pointing at the exam dir, the subject dir, or a ``spectrowips`` tree
    that resolves to a single exam. Returns None if it is not a Flywheel dump or
    is ambiguous (several exams -- caller should pick a subject/exam).
    """
    zips = list(root.rglob("*_pfile.7.zip")) + list(root.rglob("*.dicom.zip"))
    if not zips:
        return None
    exam_dirs = {d for z in zips if (d := _session_dir(z, root)) is not None}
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

    # 1) already canonical -> no staging. A canonical-looking folder with no P-file
    # (only an <exam>_*.dicom T1 beside NIfTI-MRS files) is a NIfTI-MRS study whose
    # T1 carries the exam.
    if _is_standard(root):
        from .config import detect_scan_id  # noqa: F401
        from ..imaging.discover import detect_exam
        exam = detect_exam(root) or ""
        if not _n_canon_pfiles(root) and nifti_mrs_files(root):
            return StagedStudy(source=root, data_dir=root, exam=exam, label=slug(root.name),
                               layout="nifti_mrs", staged=False)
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
        # Always restaged: it is only symlinks, so cheap, and a stale entry from an
        # earlier run (e.g. one named from a misread header) would otherwise be
        # discovered beside the fresh one as a second voxel.
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        exam = _stage_scanner_export(root, out, notes)
        return StagedStudy(source=root, data_dir=out, exam=exam, label=label,
                           layout="scanner_export", staged=True, notes=notes)

    # 4) a Siemens session: one folder per acquisition, single-voxel MRS as DICOM
    # (svs_se_30/svs_se_30.dcm ...). Read in place -- nothing to stage.
    if _siemens_acquisitions(root):
        return StagedStudy(source=root, data_dir=root, exam="", label=slug(root.name),
                           layout="siemens", staged=False)

    # 5) a folder that holds Siemens sessions further down (the study folder, not
    # the session): one session is used as if it had been chosen; several must be
    # picked (the GUI offers them; the CLI says which).
    below = _siemens_sessions_below(root)
    if len(below) == 1:
        return StagedStudy(source=root, data_dir=below[0], exam="",
                           label=slug(below[0].name), layout="siemens", staged=False,
                           notes=[f"Siemens session found below: {below[0]}"])
    if below:
        listing = "\n  ".join(str(b) for b in below)
        raise ValueError(f"{root} holds {len(below)} Siemens sessions; point "
                         f"--data-dir at one of:\n  {listing}")

    # 6) NIfTI-MRS (spec2nii conversions, other tools' exports): read in place.
    if nifti_mrs_files(root):
        return StagedStudy(source=root, data_dir=root, exam="", label=slug(root.name),
                           layout="nifti_mrs", staged=False)

    raise ValueError(
        f"{root}: no P-files found in any recognised layout (standard "
        f"<exam>_<series>_*pfile.7/, Flywheel *_pfile.7.zip, or raw P*.7), and no "
        f"Siemens MR Spectroscopy DICOM or NIfTI-MRS in its subfolders")


@dataclass
class StudyInfo:
    """A cheap description of a source, without extracting anything."""

    layout: str            # "standard" | "flywheel" | "scanner_export" | "siemens" | "nifti_mrs" | "unknown"
    exam: str | None
    label: str
    n_pfiles: int
    #: The directory to hand :func:`resolve_study` for THIS study -- the study
    #: root, or, for one exam picked out of a multi-subject dump, its exam dir.
    path: Path | None = None

    def _count(self) -> str:
        what = {"siemens": "Siemens SVS DICOM", "nifti_mrs": "NIfTI-MRS file"}.get(self.layout, "P-file")
        return f"{self.n_pfiles} {what}{'s' if self.n_pfiles != 1 else ''}"

    def choice_label(self) -> str:
        """One line for a picker: ``testcsi53 · exam 32599 · 7 P-files``."""
        exam = f" · exam {self.exam}" if self.exam else ""
        return f"{self.label}{exam} · {self._count()}"

    def summary(self) -> str:
        if self.layout == "unknown":
            return ""
        stage = " (staged on run)" if self.layout not in ("standard", "siemens", "nifti_mrs") else ""
        exam = f" · exam {self.exam}" if self.exam else ""
        return f"{self.layout} · {self.label}{exam} · {self._count()}{stage}"


def _n_canon_pfiles(root: Path) -> int:
    return sum(1 for d in root.iterdir() if d.is_dir() and _CANON_PFILE_DIR.match(d.name))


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
        n = _n_canon_pfiles(root)
        if not n:
            nii = nifti_mrs_files(root, recursive=False)
            if nii:
                return StudyInfo("nifti_mrs", detect_exam(root), slug(root.name), len(nii), path=root)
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

    n_siemens = _siemens_acquisitions(root)
    if n_siemens:
        return StudyInfo("siemens", None, slug(root.name), n_siemens, path=root)
    below = _siemens_sessions_below(root)
    if len(below) == 1:          # a study folder with one session: that session
        return StudyInfo("siemens", None, slug(below[0].name),
                         _siemens_acquisitions(below[0]), path=below[0])

    nii = nifti_mrs_files(root, recursive=False)
    if nii:                      # NIfTI-MRS files (spec2nii conversions, other tools' exports)
        return StudyInfo("nifti_mrs", None, slug(root.name), len(nii), path=root)

    return StudyInfo("unknown", None, root.name, 0)


#: Bytes of a P-file read for its header: GE headers are well under this.
_PFILE_HEADER_BYTES = 1 << 20


def _zip_pfile_matrix(zip_path: Path) -> tuple[int, int] | None:
    """The acquisition matrix ``(xcsi, ycsi)`` of a Flywheel ``*_pfile.7.zip``.

    Streams only the first megabyte of the (usually gzipped) P-file inside the
    zip into a temporary file and reads the header from that, so a ~200 MB MRSI
    costs a fraction of a second and nothing is extracted. ``None`` when the
    header cannot be read (no ``imaging`` extra, unexpected layout).
    """
    import gzip
    import os
    import tempfile
    import zipfile

    try:
        from ..imaging.pfile import _read_header

        with zipfile.ZipFile(zip_path) as zf:
            members = [n for n in zf.namelist() if n.endswith((".7", ".7.gz"))]
            if not members:
                return None
            with zf.open(members[0]) as fh:
                src = gzip.GzipFile(fileobj=fh) if members[0].endswith(".gz") else fh
                head = src.read(_PFILE_HEADER_BYTES)
        fd, tmp = tempfile.mkstemp(suffix=".7")
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(head)
            h = _read_header(tmp)
            return int(h.rhr_xcsi), int(h.rhr_ycsi)
        finally:
            os.unlink(tmp)
    except Exception:
        return None


def _flywheel_is_single_voxel(zip_path: Path) -> bool:
    """MRSI/SVS split for a Flywheel P-file: the header's matrix, else the label.

    ⚠️ The label alone is not enough. CNI's cortical studies label acquisitions
    ``MRSI …`` / ``SV …``, but the subcortical ones are named by protocol and
    voxel (``R_Subcort_sLASER_30`` is the grid, ``R_Subcort_sLASER_30_C13`` a
    voxel), so testcsi53 listed five single voxels under "Series to fit".
    """
    matrix = _zip_pfile_matrix(zip_path)
    if matrix is not None:
        return matrix == (1, 1)
    return _looks_single_voxel(zip_path.parent.name)


def _looks_single_voxel(acq_label: str) -> bool:
    """Best-effort MRSI/SVS split from a Flywheel acquisition folder name.

    The fallback when the P-file header cannot be read
    (:func:`_flywheel_is_single_voxel` reads it first). CNI's cortical studies
    label acquisitions ``MRSI Cortical sLASER 30`` vs ``SV PCC sLASER 30``, so
    classify by name. Excludes clear single-voxel labels UNLESS the label also
    says MRSI/CSI; an uninformative label is kept (better to show a real MRSI
    than hide it). The run stages and re-checks with the header.
    """
    up = acq_label.upper()
    if "MRSI" in up or "CSI" in up:
        return False
    tokens = up.replace("_", " ").split()
    return "SV" in tokens or "SVS" in up or "SINGLE" in up


def _idents(pairs: list[tuple[int, int]]) -> list[str]:
    """Per-acquisition ids from ``(series, pass_n)`` pairs, in the given order.

    ``"{series}"`` when that series appears once, ``"{series}_{n}"`` when it does
    not — the same scheme the stager (:func:`_stage_scanner_export`) and the SVS
    discovery use, so two passes of one series (troy's default+modified, both
    series 4) stay distinct as ``4_1``/``4_2`` and never collide on one scan id.
    """
    from collections import Counter

    counts = Counter(s for s, _ in pairs)
    return [f"{s}_{n}" if counts[s] > 1 else str(s) for s, n in pairs]


def base_scan_id(root: str | Path) -> str | None:
    """The SERIES-LESS scan id for a study, from any source, without staging.

    The one segmentation and every per-acquisition id (``{base}_{ident}``) hang
    off this, so it must never carry a series suffix. A Flywheel/scanner-export
    source uses its study label (the canonical layout does not exist until the run
    stages); a standard directory uses :func:`detect_scan_id`.
    """
    info = detect_study(root)
    if info.layout in ("flywheel", "scanner_export", "siemens", "nifti_mrs") and info.label:
        return info.label
    from .config import detect_scan_id
    return detect_scan_id(root)


def mrsi_acquisitions(root: str | Path) -> list[tuple[str, int]]:
    """``(ident, series)`` per MRSI acquisition in a study, from ANY source, no stage.

    The GUI enumerates before a run stages the source, so it cannot rely on the
    canonical ``*pfile.7/`` layout (which only exists post-stage) — that is why an
    unstaged scanner export or Flywheel download showed no MRSI. Reads headers/zip
    names in place, and crucially lists each ACQUISITION separately: a study may
    hold two MRSI of the SAME series number (different flips/ROIs), which a bare
    series list would collapse into one. ``ident`` matches the staged layout's
    ``_{n}`` disambiguation and the scan-id suffix.

    * **standard/staged** → the canonical ``*pfile.7/`` dirs (:func:`mrsi_pfiles`).
    * **scanner_export** → each raw ``P*.7`` header, MRSI only, ``_{n}`` by order.
    * **flywheel** → the ``<exam>_<series>_<n>_pfile.7.zip`` names, single voxels
      dropped by the header streamed from each zip (label fallback).
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        return []

    if detect_study(root).layout == "nifti_mrs":
        # one per grid file; a NIfTI-MRS file has no series number (0)
        return [(ident, 0) for ident, _p in nifti_mrsi_grids(root)]

    if _is_standard(root):
        from .config import mrsi_pfiles
        pairs = []
        for p in mrsi_pfiles(root):
            m = _CANON_PFILE_DIR.match(p.parent.name)
            if m:
                # the third field (pass) is not captured by the regex; read it here
                n = int(p.parent.name.split("_")[2])
                pairs.append((int(m.group(2)), n))
        return list(zip(_idents(pairs), (s for s, _ in pairs)))

    exam_dir = _flywheel_exam_dir(root)
    if exam_dir is not None:
        seen = []
        for z in sorted(exam_dir.rglob("*_pfile.7.zip"), key=lambda p: p.name):
            m = _PFILE_ZIP.match(z.name)
            if m and not _flywheel_is_single_voxel(z):
                seen.append((int(m.group(2)), int(m.group(3))))
        return list(zip(_idents(seen), (s for s, _ in seen)))

    raw = _raw_pfiles(root)
    if raw:
        from ..svs.pfile import is_single_voxel
        seen_counts: dict[int, int] = {}
        pairs = []
        for p in raw:
            try:
                if is_single_voxel(p) is True:
                    continue                       # SVS: handled by its own path
                se = _pfile_exam_series(p)[1]
            except Exception:
                continue                           # unreadable header: skip, don't crash
            seen_counts[se] = seen_counts.get(se, 0) + 1
            pairs.append((se, seen_counts[se]))
        return list(zip(_idents(pairs), (s for s, _ in pairs)))

    return []


def staged_mrsi_pfiles(staged_dir: str | Path) -> list[tuple[str, Path]]:
    """``(ident, pfile)`` per MRSI acquisition in a STAGED/standard study.

    The run-time counterpart of :func:`mrsi_acquisitions`: after the source is
    staged to the canonical layout, this maps each acquisition's ident to the P-file
    the pipeline should run with (``--pfile``). Idents match ``mrsi_acquisitions``,
    so a checklist built pre-stage lines up with the files run post-stage.
    """
    from .config import mrsi_pfiles

    staged_dir = Path(staged_dir).expanduser()
    pfiles = mrsi_pfiles(staged_dir)
    if not pfiles and nifti_mrs_files(staged_dir):       # a NIfTI-MRS study, read in place
        return nifti_mrsi_grids(staged_dir)
    pairs: list[tuple[int, int]] = []
    for p in pfiles:
        m = _CANON_PFILE_DIR.match(p.parent.name)
        if not m:
            continue
        pairs.append((int(m.group(2)), int(p.parent.name.split("_")[2])))
    return list(zip(_idents(pairs), pfiles))


def _manifest_acquisition(out_root: Path, scan_id: str) -> tuple[str, str] | None:
    """``(pfile dir, pfile name)`` a fit's recon manifest records, or ``None``.

    The dir is the canonical ``<exam>_<series>_<n>_pfile.7``, so the pair names
    one acquisition within a study wherever the source was staged.
    """
    import json

    path = Path(out_root) / f"{scan_id}_recon_manifest.json"
    try:
        pfile = Path(json.loads(path.read_text()).get("pfile") or "")
    except (OSError, ValueError):
        return None
    return (pfile.parent.name, pfile.name) if pfile.name else None


def manifest_zerofill(out_root: str | Path | None, scan_id: str | None) -> int | None:
    """The recon grid size a fit was made on (its manifest's
    ``acquisition.zerofill``), or ``None`` when there is no such fit.

    🔑 Steps that work on an EXISTING fit -- Results, figures, megre -- must place
    sub-voxels on the grid the spectra were fitted on, not on today's default:
    a testcsi23 fit made at 64 before the default became 32 is still a 64 grid
    until it is refitted.
    """
    import json

    if not out_root or not scan_id:
        return None
    path = Path(out_root) / f"{scan_id}_recon_manifest.json"
    try:
        value = (json.loads(path.read_text()).get("acquisition") or {}).get("zerofill")
    except (OSError, ValueError, AttributeError):
        return None
    return int(value) if value else None


def acquisition_scan_id(base: str, ident: str, pfile: str | Path, *,
                        single: bool, out_root: str | Path | None) -> str:
    """The scan id to fit one MRSI acquisition under, stable across runs.

    By default a single-acquisition study keeps the series-less ``base`` and a
    multi-acquisition one uses ``{base}_{ident}``. ⚠️ But "single" depends on
    what was listed when the run started, and that has changed under us: while
    Series to fit wrongly listed testcsi53's single voxels its one MRSI was
    fitted as ``testcsi53_5``, and after the fix as ``testcsi53`` -- the same
    acquisition twice. So if the output root already holds a fit of THIS
    acquisition (its recon manifest names the same P-file) under either name,
    keep that name; only a study never fitted gets the default.
    """
    default = base if single else f"{base}_{ident}"
    if out_root:
        here = (Path(pfile).parent.name, Path(pfile).name)
        on_disk = [sid for sid in dict.fromkeys((default, base, f"{base}_{ident}"))
                   if _manifest_acquisition(Path(out_root), sid) == here]
        if on_disk:
            return on_disk[0]          # the default first when both exist
    return default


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

    exam_dirs = {d for z in list(root.rglob("*_pfile.7.zip")) + list(root.rglob("*.dicom.zip"))
                 if (d := _session_dir(z, root)) is not None}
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
        # A folder of several Siemens sessions: one entry each, for the picker.
        return [StudyInfo("siemens", None, slug(p.name), _siemens_acquisitions(p), path=p)
                for p in _siemens_sessions_below(root)]
    info.path = info.path or root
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
    if (study.staged or study.layout in ("siemens", "nifti_mrs")) and scan_id is None:
        sid = study.label
    return study, study.data_dir, sid
