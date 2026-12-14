"""Locate the T1, phase-map, and P-file inputs for an exam from a directory.

Exams are laid out as sibling subdirectories named ``<exam>_<series>_<n>...``:
``<exam>_2_1.dicom`` (T1w), ``<exam>_3_1.dicom`` / ``<exam>_4_2.dicom``
(GE HOSpatch B0 maps), ``<exam>_5_1_pfile.7/`` (containing ``P*.7``). Series are
classified by their DICOM ``SeriesDescription``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from ..io.config import series_number
from pathlib import Path


def detect_exam(data_dir: str | Path) -> str | None:
    """Infer the exam number from ``<exam>_*.dicom`` / ``<exam>_*pfile.7`` subdirs."""
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        return None
    counts: Counter = Counter()
    for d in list(data_dir.glob("*.dicom")) + list(data_dir.glob("*pfile.7")):
        m = re.match(r"(\d+)_", d.name)
        if m:
            counts[m.group(1)] += 1
    return counts.most_common(1)[0][0] if counts else None


@dataclass
class SeriesDir:
    path: Path
    description: str
    #: In-plane matrix and slice thickness, when the DICOM carried them. Used to
    #: choose between several phase maps — see :func:`discover_exam_inputs`.
    rows: int = 0
    slice_mm: float = 0.0
    #: When the series was acquired (DICOM AcquisitionDate/Time, else
    #: SeriesDate/Time), or None. Chooses the map that goes with each MRSI --
    #: see :func:`phase_before`.
    acquired: "datetime | None" = None

    @property
    def label(self) -> str:
        detail = f"  {self.rows}x{self.rows}, {self.slice_mm:g} mm" if self.rows else ""
        return f"{self.path.name}  ({self.description}){detail}"

    @property
    def resolution_key(self) -> tuple:
        """Sort key: finer in-plane first, then thinner slices, then later series.

        ⚠️ Now only the FALLBACK, and the order maps are listed in. The default is
        the last map acquired before the MRSI (:func:`phase_before`): on
        testcsi39 the finest map (HOSpatch 11_1) came 18 minutes after the
        cortical MRSI and did not describe its field.

        🔑 **Resolution, not series number.** A study can carry more than one B0
        map and they are not equivalent: a *shim-optimisation input* is acquired
        coarse and fast, while the map worth rendering and measuring from is the
        fine one. testcsi53 has both — `GE HOSpatch FOV28` at 128x128 / 3.29 mm
        (series 4) and `GE HOS FOV28` at 64x64 / 6.59 mm (series 10) — and the
        coarse one is the *later* series, so "latest wins" picks the wrong map.
        """
        return (self.rows, -self.slice_mm if self.slice_mm else 0,
                series_number(self.path)[0])


@dataclass
class ExamInputs:
    exam: str
    t1: Path | None = None
    phase: Path | None = None
    pfile: Path | None = None
    t1_candidates: list[SeriesDir] = field(default_factory=list)
    phase_candidates: list[SeriesDir] = field(default_factory=list)
    #: Every image series that can be a display / drawing reference (T1s
    #: included, field maps and localizers not), in series-number order. The user
    #: picks one by its real SeriesDescription -- see :mod:`.reference`.
    series: list[SeriesDir] = field(default_factory=list)

    def missing(self) -> list[str]:
        return [k for k in ("t1", "phase", "pfile") if getattr(self, k) is None]


def _dicom_time(ds) -> "datetime | None":
    """Acquisition (else series) date and time of a DICOM dataset."""
    from datetime import datetime

    for d_key, t_key in (("AcquisitionDate", "AcquisitionTime"), ("SeriesDate", "SeriesTime"),
                         ("StudyDate", "SeriesTime")):
        d, t = str(getattr(ds, d_key, "") or ""), str(getattr(ds, t_key, "") or "")
        if len(d) == 8 and len(t) >= 6:
            try:
                return datetime.strptime(d + t[:6], "%Y%m%d%H%M%S")
            except ValueError:
                continue
    return None


def _series_acquired(dicom_dir: Path) -> "datetime | None":
    import pydicom

    for f in sorted(dicom_dir.glob("*")):
        if f.name.endswith("DS_Store"):
            continue
        try:
            return _dicom_time(pydicom.dcmread(str(f), stop_before_pixels=True, force=True))
        except Exception:
            continue
    return None


def pfile_acquired(pfile: str | Path) -> "datetime | None":
    """When a GE P-file was acquired, from its header, to the minute, or None.

    ``rhr_rh_scan_date`` is ``mm/dd/yyy`` with the year counted from 1900
    (``09/23/122`` = 2022-09-23); ``rhr_rh_scan_time`` is ``HH:MM``.
    """
    from datetime import datetime

    try:
        from .pfile import _read_header
        h = _read_header(pfile)
        date = bytes(h.rhr_rh_scan_date).split(b"\0")[0].decode().strip()
        time_ = bytes(h.rhr_rh_scan_time).split(b"\0")[0].decode().strip()
        mm, dd, yyy = (int(x) for x in date.split("/"))
        hh, mi = (int(x) for x in time_.split(":")[:2])
        return datetime(1900 + yyy if yyy < 1900 else yyy, mm, dd, hh, mi)
    except Exception:
        return None


def phase_before(candidates: list[SeriesDir], pfile: str | Path | None) -> SeriesDir | None:
    """The field map that goes with ``pfile``: the LAST one acquired before it.

    🔑 A session's B0 maps are shim iterations, run before each MRSI (testcsi39:
    HOS 3_1-3_3 then MRSI 4, 5_1-5_3 then MRSI 6, 7_1-7_6 then MRSI 8, and a
    HOSpatch 11_1 eighteen minutes after MRSI 8). Each map records the field at
    its own shim state, and the spread falls iteration by iteration as the shim
    converges. Against each MRSI's own residual-water frequency only the last
    map before it correlates with a consistent sign (r +0.38 to +0.47), while
    the "finest" choice (11_1, after the MRSI) gives -0.27. Even that last map is
    most likely the input to a final shim correction rather than the field
    during the MRSI, so it is the closest record available, not an exact one.

    The P-file time is to the minute, so a map in the same minute counts as
    before. Falls back to the finest map (``resolution_key``) when times are
    missing or no map precedes the MRSI.
    """
    from datetime import timedelta

    if not candidates:
        return None
    finest = max(candidates, key=lambda s: s.resolution_key)
    when = pfile_acquired(pfile) if pfile else None
    if when is None:
        return finest
    before = [c for c in candidates if c.acquired is not None
              and c.acquired <= when + timedelta(seconds=59)]
    if not before:
        return finest
    return max(before, key=lambda c: (c.acquired, series_number(c.path)))


def _series_geometry(dicom_dir: Path) -> tuple[int, float]:
    """``(rows, slice_mm)`` from the first readable DICOM, or ``(0, 0.0)``."""
    import pydicom

    for f in sorted(dicom_dir.glob("*")):
        if f.name.endswith("DS_Store"):
            continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
            return int(getattr(ds, "Rows", 0) or 0), float(getattr(ds, "SliceThickness", 0) or 0)
        except Exception:
            continue
    return 0, 0.0


def _first_dicom_description(dicom_dir: Path) -> str:
    import pydicom

    for f in sorted(dicom_dir.glob("*")):
        if f.name.endswith("DS_Store"):
            continue
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
        except Exception:
            continue
        return str(getattr(ds, "SeriesDescription", "") or "")
    return ""


#: 3D T1 sequence names that do not say "T1": GE BRAVO / (F)SPGR, Siemens MPRAGE,
#: MP2RAGE (RH 2026-11-11: an outside study's T1 is "COR FSPGR 3D BRAVO").
_T1_NAMES = ("t1", "bravo", "spgr", "mprage", "mp-rage", "mp2rage")


#: Gradient-echo series that are NOT anatomical T1s although "FSPGR" matches:
#: the multi-echo QSM/SWI scans of testcsi25-40 ("FSPGR ME QSM 1x1x1.6"). Taking
#: one as the T1 broke Figure 2 for every session that has one (12-04).
_NOT_T1 = ("qsm", "swi", "swan", " me ", "multi-echo", "multiecho", "megre", "r2*")


def _is_t1(desc: str) -> bool:
    d = f" {desc.lower()} "
    if any(k in d for k in _NOT_T1):
        return False
    return any(k in d for k in _T1_NAMES)


def _t1_rank(sd) -> tuple:
    """Order T1 candidates: a description that says "T1" before BRAVO/SPGR names, then
    by folder name. ⚠️ The name order is lexical (``<exam>_12_1`` before ``<exam>_2_1``)
    and is kept on purpose: the cached segmentations of testcsi28/32/46 (2026-09) were
    made from the T1 it picks, so the figures must overlay that same series."""
    return ("t1" not in sd.description.lower(), sd.path.name)


#: Series that are never an anatomical reference: localizers, scanner screen
#: captures ("Processed Images - axial"), coil calibrations.
#: Matched as whole words, so "loc" does not catch "block".
_NOT_REFERENCE = re.compile(
    r"\b(loc|localizer|localiser|3 ?-?plane|scout|survey|processed images|screen ?save"
    r"|calibration|asset|pure)\b", re.I)


def _is_reference_candidate(desc: str) -> bool:
    return not _NOT_REFERENCE.search(desc)


def _is_phase(desc: str) -> bool:
    d = desc.lower()
    # ``shim`` catches GE builds that label the HOS B0 field map "Shim" rather
    # than "HOS"/"HOSpatch" (e.g. the slaser_csf_null protocol). Where several
    # phase series exist the finest is chosen, so a coarse shim map still yields
    # to a real field map when one is present.
    return any(k in d for k in ("hospatch", "b0map", "b0 map", "hos", "field", "shim"))


def discover_exam_inputs(data_dir: str | Path, exam: str) -> ExamInputs:
    """Find the T1, phase-map, and P-file for ``exam`` under ``data_dir``.

    When several phase series exist, the default is the **last map acquired
    before the MRSI** (:func:`phase_before`); the finest map is only the
    fallback when acquisition times are missing. All candidates are returned,
    sorted finest-first, so a caller can offer the choice — the GUI does, and
    ``mrsi-figures`` takes ``--phase``.

    ⚠️ This used to sort candidate *names* lexically and take the last, which
    put ``<exam>_4_2`` after ``<exam>_10_2`` and so contradicted its own
    docstring. Fixing that alone would have selected the coarse map.
    """
    data_dir = Path(data_dir).expanduser()
    result = ExamInputs(exam=str(exam))

    # P-file: <exam>_*_pfile.7 directory containing a P*.7 file.
    # Skip single-voxel series: one study directory may hold the MRSI and its
    # SVS acquisitions together, and Figure 2 is about the MRSI grid. See
    # io.config.discover_pfile for the ordering trap this shares.
    from ..svs.pfile import is_single_voxel

    for pdir in sorted(data_dir.glob(f"{exam}_*pfile.7"), key=series_number):
        if pdir.is_dir():
            p7 = sorted(pdir.glob("P*.7"))
            if p7 and is_single_voxel(p7[0]) is not True:
                result.pfile = p7[0]
                break

    # DICOM series: classify by SeriesDescription.
    for d in sorted(data_dir.glob(f"{exam}_*.dicom")):
        if not d.is_dir():
            continue
        desc = _first_dicom_description(d)
        sd = SeriesDir(path=d, description=desc)
        if _is_phase(desc):
            sd.rows, sd.slice_mm = _series_geometry(d)
            sd.acquired = _series_acquired(d)
        if _is_phase(desc):
            result.phase_candidates.append(sd)
            continue
        if _is_t1(desc):
            result.t1_candidates.append(sd)
        if _is_reference_candidate(desc):
            result.series.append(sd)
    result.series.sort(key=lambda s: series_number(s.path))

    if result.t1_candidates:
        result.t1_candidates.sort(key=_t1_rank)
        result.t1 = result.t1_candidates[0].path
    if result.phase_candidates:
        # Candidates stay listed finest-first for the GUI's choice; the DEFAULT
        # is the map that goes with this exam's (first) MRSI -- phase_before.
        # A caller fitting another MRSI of the session asks phase_before itself.
        result.phase_candidates.sort(key=lambda s: s.resolution_key, reverse=True)
        chosen = phase_before(result.phase_candidates, result.pfile)
        result.phase = chosen.path if chosen else None
    return result


def phase_for(ex: ExamInputs, pfile: str | Path | None) -> Path | None:
    """The field map for a specific MRSI P-file of this exam (see :func:`phase_before`)."""
    chosen = phase_before(ex.phase_candidates, pfile or ex.pfile)
    return chosen.path if chosen else ex.phase
