"""The display / drawing reference series (RH, 2026-12-14).

Figure 2's panels, and the manual-ROI drawing, are drawn on an image
series. The default is the T1, but a lesion is often best seen on a T2, a FLAIR or a
post-contrast T1, so the study can name another series of the same exam.

What the choice does and does not do:

* **Display and drawing only.** FastSurfer still segments the T1
  (:mod:`mrsi_pipeline.segmentation.fastsurfer`); the tissue fractions do not change.
* **No registration.** Series are put together by their scanner (world) coordinates:
  every :class:`~mrsi_pipeline.imaging.dicom.Volume` carries a RAS+ affine, and all
  sampling is plane-by-plane in world coordinates. That is exact for series of the
  same exam unless the subject moved between them -- there is no motion correction.
  A series whose FrameOfReferenceUID differs from the T1's (another exam or session)
  is refused rather than drawn in the wrong place.
* **Persistence.** ``<out>/<scan>_seg/reference.json`` (``scan`` = the base,
  series-less id: one per study, like the segmentation). No file = the T1, exactly as
  before this existed.

The file records the series folder name, its SeriesDescription, SeriesInstanceUID and
FrameOfReferenceUID, so it is found again after re-staging (matched by UID first).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

REFERENCE_FILE = "reference.json"
#: The percentile window used for a non-T1 reference. The T1 auto window
#: (``figures.auto_window``: 1.55 x the white-matter level) assumes white matter is
#: the brightest large tissue, which is false on a T2 or FLAIR.
NON_T1_CLIP = (1.0, 99.5)


class ReferenceMismatch(ValueError):
    """The chosen series is not in the T1's frame of reference."""


@dataclass(frozen=True)
class ReferenceChoice:
    folder: str
    description: str = ""
    series_uid: str = ""
    frame_uid: str = ""

    @property
    def label(self) -> str:
        return f"{self.description} ({self.folder})" if self.description else self.folder


def reference_file(out_root: str | Path, scan_id: str) -> Path:
    return Path(out_root) / f"{scan_id}_seg" / REFERENCE_FILE


def _candidates(scan_id: str) -> list[str]:
    """The id as given, then without a ``_<series>`` suffix (``testcsi35_8`` -> ``testcsi35``),
    then without a second one (two acquisitions of a series: ``<base>_8_1``)."""
    out = [scan_id]
    for _ in range(2):
        base = re.sub(r"_\d+$", "", out[-1])
        if base == out[-1]:
            break
        out.append(base)
    return out


def read_reference(out_root: str | Path | None, scan_id: str | None) -> ReferenceChoice | None:
    """The study's chosen reference, or None (= the T1)."""
    if not out_root or not scan_id:
        return None
    for sid in _candidates(scan_id):
        p = reference_file(out_root, sid)
        if p.is_file():
            try:
                d = json.loads(p.read_text())
                return ReferenceChoice(**{k: str(d.get(k, "")) for k in
                                          ("folder", "description", "series_uid", "frame_uid")})
            except (OSError, ValueError, TypeError):
                return None
    return None


def write_reference(out_root: str | Path, scan_id: str, choice: ReferenceChoice | None) -> Path:
    """Record ``choice``; None removes the file (back to the T1)."""
    p = reference_file(out_root, scan_id)
    if choice is None:
        if p.is_file():
            p.unlink()
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(choice), indent=1) + "\n")
    return p


def series_identity(dicom_dir: str | Path) -> tuple[str, str]:
    """``(SeriesInstanceUID, FrameOfReferenceUID)`` from the first readable DICOM."""
    import pydicom

    from .dicom import _iter_dicom_files

    for f in _iter_dicom_files(Path(dicom_dir)):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
        except Exception:
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", "") or "")
        frame = str(getattr(ds, "FrameOfReferenceUID", "") or "")
        if uid or frame:
            return uid, frame
    return "", ""


def choice_for(series) -> ReferenceChoice:
    """A :class:`ReferenceChoice` for a discovered :class:`~.discover.SeriesDir`."""
    uid, frame = series_identity(series.path)
    return ReferenceChoice(folder=series.path.name, description=series.description,
                           series_uid=uid, frame_uid=frame)


def resolve(exam_inputs, choice: ReferenceChoice | None) -> Path | None:
    """The chosen series' folder in this staging of the exam, or None.

    Matched by folder name, then confirmed (or, if the name moved, found) by
    SeriesInstanceUID. None when the choice is absent or not in this exam.
    """
    if choice is None:
        return None
    series = list(getattr(exam_inputs, "series", []) or [])
    by_name = next((s for s in series if s.path.name == choice.folder), None)
    if by_name is not None and (not choice.series_uid
                                or series_identity(by_name.path)[0] in ("", choice.series_uid)):
        return by_name.path
    if choice.series_uid:
        for s in series:
            if series_identity(s.path)[0] == choice.series_uid:
                return s.path
    return None


def check_frame(t1_dir: str | Path | None, ref_dir: str | Path) -> None:
    """Refuse a reference whose FrameOfReferenceUID differs from the T1's."""
    if t1_dir is None or Path(t1_dir) == Path(ref_dir):
        return
    t1_frame = series_identity(t1_dir)[1]
    ref_frame = series_identity(ref_dir)[1]
    if t1_frame and ref_frame and t1_frame != ref_frame:
        raise ReferenceMismatch(
            f"{Path(ref_dir).name} is in a different frame of reference from the T1 "
            f"({Path(t1_dir).name}): another exam or session, which cannot be overlaid "
            "without registration")


def is_t1(exam_inputs, path: str | Path | None) -> bool:
    """Is ``path`` one of the exam's T1 series (or None, which means the T1)?"""
    if path is None:
        return True
    path = Path(path)
    return path == getattr(exam_inputs, "t1", None) or any(
        c.path == path for c in getattr(exam_inputs, "t1_candidates", []))


def display_clip(exam_inputs, path) -> tuple[float, float] | None:
    """The grayscale clip for a reference: None (the T1 auto window) for a T1."""
    return None if is_t1(exam_inputs, path) else NON_T1_CLIP


def load_reference_volume(path: str | Path):
    """Load a reference series as a :class:`~.dicom.Volume`.

    Single-image-per-position series load as they are. A series with several
    images per slice position (multi-echo GRE, magnitude + phase) is reduced to one:
    the magnitude image of the FIRST echo, which is the anatomical one.
    """
    from .dicom import load_dicom_series

    try:
        return load_dicom_series(path)
    except ValueError as exc:
        if "multiple components" not in str(exc):
            raise

    def score(ds) -> tuple:
        itype = [str(x).upper() for x in (getattr(ds, "ImageType", None) or [])]
        magnitude = any(t in ("M", "MAGNITUDE", "M_FFE", "M_SE") for t in itype) or not any(
            t in ("P", "PHASE", "R", "REAL", "I", "IMAGINARY") for t in itype)
        echo = getattr(ds, "EchoNumbers", None)
        try:
            echo = int(echo)
        except (TypeError, ValueError):
            echo = 1
        return (magnitude, -echo, -int(getattr(ds, "InstanceNumber", 0) or 0))

    return load_dicom_series(path, dedup=score)
