"""Add the outside-reader layout fields to sim P-file headers built before 2026-12-06.

``synthetic/header.ALLOWLIST`` gained ``OUTSIDE_READER_FIELDS`` (csi_dims, nechoes, zcsi,
rh_user19, receiver ranges 1-3) so that other GE readers, spant first, can read the sims.
This copies exactly those fields' bytes from the matching testcsi35 template P-file into
each sim header; every other header byte and the whole data block are left as they are.

Template per sim: the testcsi35 P-file whose layout (frame size, frames, CSI matrix,
receiver range 0, spectral width) equals the sim's. Every matching template must agree on
the new fields, or the sim is skipped with an error.

The originals are copied to ``--backup`` first. Each file is rewritten through a temp file
and renamed into place, and the data block is checked to be byte-identical (sha256).

    uv run python scripts/synthetic/refresh_sim_headers.py            # dry run
    uv run python scripts/synthetic/refresh_sim_headers.py --apply
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import shutil
import sys
from pathlib import Path

from mrsi_pipeline.imaging.pfile import _read_header
from mrsi_pipeline.io.sources import resolve_data_dir
from mrsi_pipeline.synthetic.header import (OUTSIDE_READER_FIELDS, _fields, check_rebuilt,
                                            template_header)

SIMS = Path("~/Desktop/MRS_data/mrsi_sims").expanduser()
TEMPLATE_STUDY = Path("~/Desktop/MRS_data/cni/spectrowips/testcsi35").expanduser()
LAYOUT = ("rhr_rh_frame_size", "rhr_rh_nframes", "rhr_xcsi", "rhr_ycsi",
          "rhr_rh_dab[0]_start_rcv", "rhr_rh_dab[0]_stop_rcv", "rhr_spectral_width")
#: Set by the sim builders (synthetic/study.py overrides), outside the allowlist on purpose.
BUILD_OVERRIDES = ("rhe_ex_no", "rhs_se_no", "rhr_rh_scan_date", "rhr_rh_scan_time")


def _layout(hdr) -> tuple:
    return tuple(getattr(hdr, k) for k in LAYOUT)


def _sha_after(path: Path, offset: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        fh.seek(offset)
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def templates() -> list[tuple[Path, object, bytes]]:
    _, staged, _ = resolve_data_dir(TEMPLATE_STUDY)
    out = []
    for p in sorted(Path(staged).rglob("P*.7")):
        raw, hdr = template_header(p)
        out.append((p, hdr, raw))
    return out


def new_bytes(sim_hdr, tmpls) -> tuple[dict[str, bytes], list[str]]:
    """The OUTSIDE_READER_FIELDS bytes for this sim, and the template names used."""
    fields = _fields(sim_hdr)
    match = [(p, raw) for p, h, raw in tmpls if _layout(h) == _layout(sim_hdr)]
    if not match:
        raise LookupError(f"no testcsi35 template with layout {_layout(sim_hdr)}")
    vals = {}
    for name in OUTSIDE_READER_FIELDS:
        f = fields[name]
        got = {raw[f.offset:f.offset + f.size] for _, raw in match}
        if len(got) != 1:
            raise ValueError(f"templates disagree on {name}: {[p.name for p, _ in match]}")
        vals[name] = got.pop()
    return vals, [p.name for p, _ in match]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true", help="rewrite the files (default: dry run)")
    ap.add_argument("--backup", type=Path,
                    default=Path("~/Desktop/MRS_data/_backup_2026-12-06_sim_headers").expanduser())
    a = ap.parse_args()

    tmpls = templates()
    sims = sorted(p for p in SIMS.glob("sim_*/*_pfile.7/P*.7") if p.is_file())
    bad = 0
    for sim in sims:
        raw, hdr = template_header(sim)
        try:
            vals, used = new_bytes(hdr, tmpls)
        except (LookupError, ValueError) as e:
            print(f"ERROR {sim.relative_to(SIMS)}: {e}", file=sys.stderr)
            bad += 1
            continue
        fields = _fields(hdr)
        buf = bytearray(raw)
        for name, b in vals.items():
            f = fields[name]
            buf[f.offset:f.offset + f.size] = b
        # the builders' own overrides (synthetic exam/series numbers, date, time) are set
        # in every sim header; anything else outside the allowlist is an error
        check_rebuilt(bytes(buf), sim, extra=OUTSIDE_READER_FIELDS + BUILD_OVERRIDES)
        spans = [(fields[n].offset, fields[n].offset + fields[n].size) for n in OUTSIDE_READER_FIELDS]
        moved = [i for i, (x, y) in enumerate(zip(buf, raw)) if x != y]
        if any(not any(a <= i < b for a, b in spans) for i in moved):
            raise RuntimeError(f"{sim}: a byte outside the new fields would change")
        changed = bool(moved)
        new = type(hdr).from_buffer_copy(bytes(buf).ljust(ctypes.sizeof(type(hdr)), b"\0"))
        shown = {k: getattr(new, k) for k in ("rhr_csi_dims", "rhr_rh_nechoes", "rhr_rh_user19")}
        print(f"{sim.relative_to(SIMS)}: {'update' if changed else 'already current'} {shown} "
              f"(templates {', '.join(used)})")
        if not (a.apply and changed):
            continue
        before = _sha_after(sim, len(raw))
        dst = a.backup / sim.relative_to(SIMS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(sim, dst)
        tmp = sim.with_name(sim.name + ".tmp")
        with open(sim, "rb") as src, open(tmp, "wb") as out:
            out.write(bytes(buf))
            src.seek(len(raw))
            while chunk := src.read(1 << 22):
                out.write(chunk)
        shutil.copystat(sim, tmp)
        if _sha_after(tmp, len(raw)) != before:
            tmp.unlink()
            raise RuntimeError(f"{sim}: data block changed; left untouched")
        os.replace(tmp, sim)
        h2 = _read_header(sim)
        assert (h2.rhr_csi_dims, h2.rhr_rh_nechoes) == (shown["rhr_csi_dims"], shown["rhr_rh_nechoes"])
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
