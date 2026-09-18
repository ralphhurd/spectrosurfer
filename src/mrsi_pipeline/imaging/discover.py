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

    @property
    def label(self) -> str:
        detail = f"  {self.rows}x{self.rows}, {self.slice_mm:g} mm" if self.rows else ""
        return f"{self.path.name}  ({self.description}){detail}"

    @property
    def resolution_key(self) -> tuple:
        """Sort key: finer in-plane first, then thinner slices, then later series.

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

    def missing(self) -> list[str]:
        return [k for k in ("t1", "phase", "pfile") if getattr(self, k) is None]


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


def _is_t1(desc: str) -> bool:
    return "t1" in desc.lower()


def _is_phase(desc: str) -> bool:
    d = desc.lower()
    # ``shim`` catches GE builds that label the HOS B0 field map "Shim" rather
    # than "HOS"/"HOSpatch" (e.g. the slaser_csf_null protocol). Where several
    # phase series exist the finest is chosen, so a coarse shim map still yields
    # to a real field map when one is present.
    return any(k in d for k in ("hospatch", "b0map", "b0 map", "hos", "field", "shim"))


def discover_exam_inputs(data_dir: str | Path, exam: str) -> ExamInputs:
    """Find the T1, phase-map, and P-file for ``exam`` under ``data_dir``.

    When several phase series exist the **finest** is the default, not the latest:
    a coarse map is usually a shim-optimisation input rather than the field one
    would render or measure from. All candidates are returned, sorted best-first,
    so a caller can offer the choice — the GUI does, and ``mrsi-figures`` takes
    ``--phase``.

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
        if _is_phase(desc):
            result.phase_candidates.append(sd)
        elif _is_t1(desc):
            result.t1_candidates.append(sd)

    if result.t1_candidates:
        result.t1 = result.t1_candidates[0].path
    if result.phase_candidates:
        # Finest map wins; see SeriesDir.resolution_key for why not "latest".
        result.phase_candidates.sort(key=lambda s: s.resolution_key, reverse=True)
        result.phase = result.phase_candidates[0].path
    return result
