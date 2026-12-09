"""Refit the SpectroSurfer (LCModel, our control) arms of the fitter benchmark at the 0.11.4 default.

0.11.4 omits GSSG from the LCModel basis by default (the built-in ratio priors stay on). The
six-ways benchmark fits were made with GSSG fitted, so every SpectroSurfer arm is refitted here
on the SAME simulated draws (``r###.RAW``) and the noiseless composite, with ``GSSG`` added to
the control's CHOMIT list and nothing else changed. The other fitters read the same RAW files, so
the comparison stays paired.

The previous outputs (``.tab .csv .COORD .PS .CONTROL``) move to ``<folder>/_ss_0.11.3/``; the
S/N and linewidth calibration fits (``cal*``, ``fwhm##``) are left alone, they only set the noise.
Idempotent: a folder whose backup already exists is skipped.

    uv run python scripts/benchmark/refit_omit_gssg.py [--workers 14] [--sets SET ...]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mrs_core.lcmodel.runner import default_binary

ROOT = Path.home() / "Desktop" / "ideal_ref"
SETS = ("background_six_ways", "background_six_ways_G3.85w25+G2.10w50",
        "background_six_ways_MMlit", "background_six_ways_LHbg")
OUTS = (".tab", ".csv", ".COORD", ".PS", ".CONTROL")
BACKUP = "_ss_0.11.3"


def omit_gssg(text: str) -> str:
    """Add GSSG to the control's CHOMIT list (creating NOMIT if absent)."""
    if re.search(r"CHOMIT\(\d+\)\s*=\s*'GSSG'", text):
        return text
    names = re.findall(r"CHOMIT\(\d+\)\s*=\s*'([^']+)'", text)
    lines = [ln for ln in text.splitlines()
             if not re.match(r"\s*(NOMIT|CHOMIT\(\d+\))\s*=", ln, re.I)]
    names.append("GSSG")
    block = [f" NOMIT = {len(names)}"] + [f" CHOMIT({i}) = '{n}'" for i, n in enumerate(names, 1)]
    end = next(i for i, ln in enumerate(lines) if ln.strip().upper() == "$END")
    return "\n".join(lines[:end] + block + lines[end:]) + "\n"


def folders(sets) -> list[Path]:
    out = []
    for s in sets:
        for ctl in sorted((ROOT / s).rglob("r000.CONTROL")):
            d = ctl.parent
            if "mrspeclab" in d.parts or BACKUP in d.parts:
                continue
            out.append(d)
    return out


def refit_one(stem: Path) -> None:
    text = omit_gssg(Path(f"{stem}.CONTROL").read_text())
    Path(f"{stem}.CONTROL").write_text(text)
    with open(f"{stem}.CONTROL") as fh:
        subprocess.run([str(default_binary())], stdin=fh, cwd=stem.parent,
                       capture_output=True, check=False)


def refit_folder(d: Path, pool: ThreadPoolExecutor) -> int:
    bak = d / BACKUP
    if bak.exists():
        return 0
    stems = sorted(p.with_suffix("") for p in d.glob("r[0-9][0-9][0-9].RAW"))
    if (d / "noiseless.RAW").exists() and (d / "noiseless.CONTROL").exists():
        stems.append(d / "noiseless")
    bak.mkdir()
    for st in stems:
        for ext in OUTS:
            src = Path(f"{st}{ext}")
            if src.exists():
                (shutil.copy2 if ext == ".CONTROL" else shutil.move)(src, bak / src.name)
    list(pool.map(refit_one, stems))
    missing = [s.name for s in stems if not Path(f"{s}.tab").exists()]
    if missing:
        raise RuntimeError(f"{d}: no .tab for {missing[:5]}")
    return len(stems)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as pool:
        for d in folders(a.sets):
            n = refit_folder(d, pool)
            print(f"{d.relative_to(ROOT)}: {n} refitted" if n else f"{d.relative_to(ROOT)}: skipped",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
