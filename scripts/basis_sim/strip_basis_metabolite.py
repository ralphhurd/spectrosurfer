"""Write a copy of an LCModel ``.basis`` with one metabolite removed.

    uv run python scripts/basis_sim/strip_basis_metabolite.py --drop GSSG in.basis out.basis

Why (RH, 2026-12-12): the fit should use what the basis contains. The standard basis
(``slaser_30ms_37c_no_mm_pol_Oct_22_std.basis``) is the stock set without GSSG; the
``_GSSG`` alternate keeps it, and a fit with it reports GSH, GSSG and GSH+GSSG. Before
0.12.0 the pipeline instead wrote ``CHOMIT='GSSG'`` for every basis holding both.

A metabolite's block is its ``$NMUSED`` namelist (when the basis has one), its ``$BASIS``
namelist and the data lines up to the next metabolite. Every other line is copied byte
for byte. The script refuses a name that is missing or appears more than once, and
re-reads the result with :func:`mrs_core.basis.read_basis` to check that the remaining
spectra are unchanged.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

_METABO = re.compile(r"^\s*METABO\s*=\s*'([^']*)'", re.M)


def _block_starts(lines: list[str]) -> list[tuple[int, str]]:
    """``(first line, METABO)`` of every metabolite block, in file order."""
    starts: list[tuple[int, str]] = []
    pending_nmused: int | None = None
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("$NMUSED"):
            pending_nmused = i
        elif s == "$BASIS" or (s.startswith("$BASIS") and not s.startswith("$BASIS1")):
            j, name = i + 1, None
            while j < len(lines) and not lines[j].strip().startswith("$END"):
                m = _METABO.match(lines[j])
                if m:
                    name = m.group(1).strip()
                j += 1
            if name is not None:
                starts.append((pending_nmused if pending_nmused is not None else i, name))
            pending_nmused = None
            i = j
        i += 1
    return starts


def strip(text: str, drop: str) -> str:
    """``text`` without the block of metabolite ``drop``."""
    lines = text.splitlines(keepends=True)
    starts = _block_starts(lines)
    hits = [k for k, (_, name) in enumerate(starts) if name == drop]
    if not hits:
        raise ValueError(f"no metabolite {drop!r} in the basis "
                         f"(has: {', '.join(n for _, n in starts)})")
    if len(hits) > 1:
        raise ValueError(f"metabolite {drop!r} appears {len(hits)} times")
    k = hits[0]
    first = starts[k][0]
    last = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
    return "".join(lines[:first] + lines[last:])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--drop", required=True, help="METABO name to remove, e.g. GSSG")
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--force", action="store_true", help="overwrite dst")
    a = ap.parse_args(argv)
    if a.dst.exists() and not a.force:
        sys.exit(f"{a.dst} exists (use --force)")
    if a.dst.resolve() == a.src.resolve():
        sys.exit("dst must differ from src")
    out = strip(a.src.read_text(errors="replace"), a.drop)
    a.dst.write_text(out)

    from mrs_core.basis import read_basis
    before, after = read_basis(a.src), read_basis(a.dst)
    assert a.drop not in after.metabolites
    assert set(after.names) == set(before.names) - {a.drop}, "unexpected metabolites lost"
    for name in after.names:
        if not np.array_equal(after.metabolites[name].spectrum, before.metabolites[name].spectrum):
            raise SystemExit(f"{name} changed while stripping {a.drop}")
    print(f"wrote {a.dst} ({len(after.names)} metabolites; dropped {a.drop})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
