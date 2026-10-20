"""Byte-scan generated files for any trace of the template subject.

The allowlist rebuild (:mod:`.header`) is the protection; this is the check.
:func:`template_identifiers` reads the identifying strings out of the template
header at build time (they are never written anywhere), and :func:`scan` fails
on any occurrence of one of them in any output file -- headers, DICOM, tables,
logs alike.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..imaging.pfile import _read_header

#: Header fields whose text identifies the subject, site or exam.
IDENTIFYING = ("rhe_patname", "rhe_patid", "rhe_dateofbirth", "rhe_hospname", "rhe_refphy",
               "rhe_reqnum", "rhe_study_uid", "rhs_series_uid", "rhs_landmark_uid",
               "rhi_image_uid", "rhe_ex_sysid", "rhe_uniq_sys_id")
#: Shorter strings than this are too common to scan for meaningfully.
MIN_LENGTH = 4


def template_identifiers(template: str | Path) -> list[bytes]:
    """The template's identifying strings, plus its exam number as text."""
    hdr = _read_header(template)
    out = set()
    for name in IDENTIFYING:
        try:
            raw = bytes(getattr(hdr, name)).split(b"\x00")[0].strip()
        except (AttributeError, TypeError):
            continue
        if len(raw) >= MIN_LENGTH and raw.strip(b"0 "):
            out.add(raw)
    ex = int(getattr(hdr, "rhe_ex_no", 0)) & 0xFFFF     # unsigned on the scanner
    if ex:
        out.add(str(ex).encode())
    return sorted(out)


def scan(paths, needles: list[bytes]) -> list[tuple[Path, bytes]]:
    """(file, needle) for every identifying string found in any file under ``paths``."""
    hits = []
    files = []
    for p in map(Path, paths):
        files += [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [p]
    # A number (the exam number) counts only as a whole number: its digits
    # inside a longer one (a coordinate's decimals) are not the exam.
    pats = [re.compile(rb"(?<![0-9])" + re.escape(n) + rb"(?![0-9])") if n.isdigit() else None
            for n in needles]
    for f in files:
        data = f.read_bytes()
        hits += [(f, n) for n, pat in zip(needles, pats)
                 if (pat.search(data) if pat else n in data)]
    return hits
