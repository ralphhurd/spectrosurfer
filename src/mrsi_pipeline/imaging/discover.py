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

    @property
    def label(self) -> str:
        return f"{self.path.name}  ({self.description})"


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
    return any(k in d for k in ("hospatch", "b0map", "b0 map", "hos", "field"))


def discover_exam_inputs(data_dir: str | Path, exam: str) -> ExamInputs:
    """Find the T1, phase-map, and P-file for ``exam`` under ``data_dir``.

    When multiple phase series exist, the highest series number is taken as the
    default (the final focal shim); all candidates are returned for overriding.
    """
    data_dir = Path(data_dir).expanduser()
    result = ExamInputs(exam=str(exam))

    # P-file: <exam>_*_pfile.7 directory containing a P*.7 file.
    # Skip single-voxel series: one study directory may hold the MRSI and its
    # SVS acquisitions together, and Figure 2 is about the MRSI grid. See
    # io.config.discover_pfile for the ordering trap this shares.
    from ..io.config import series_number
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
            result.phase_candidates.append(sd)
        elif _is_t1(desc):
            result.t1_candidates.append(sd)

    if result.t1_candidates:
        result.t1 = result.t1_candidates[0].path
    if result.phase_candidates:
        # highest series number = final focal shim
        result.phase = sorted(result.phase_candidates, key=lambda s: s.path.name)[-1].path
    return result
