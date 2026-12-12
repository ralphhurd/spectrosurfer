"""Refit the SpectroSurfer (LCModel, our control) arms of the fitter benchmark at the 0.11.7 default.

0.11.7 turns LCModel's metabolite ratio priors off by default (NNORAT/NORATO =
``lcmodel.control.METABOLITE_PRIORS``; the Lip/MM and -CrCH2/totCr priors stay on). Every
SpectroSurfer arm refitted at 0.11.4 by ``refit_omit_gssg.py`` (GSSG omitted) is refitted again
on the SAME simulated draws (``r###.RAW``) and noiseless composite, with the NORATO block added
and nothing else changed, so the comparison with the other fitters stays paired.

Previous outputs (``.tab .csv .COORD .PS .CONTROL``) move to ``<folder>/_ss_0.11.6/``; the S/N and
linewidth calibration fits are left alone. Idempotent: a folder whose backup exists is skipped.

    uv run python scripts/benchmark/refit_metab_priors_off.py [--workers 14] [--sets SET ...]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mrs_core.lcmodel.runner import default_binary
from mrsi_pipeline.lcmodel.control import METABOLITE_PRIORS

ROOT = Path.home() / "Desktop" / "ideal_ref"
SETS = ("background_six_ways", "background_six_ways_G3.85w25+G2.10w50",
        "background_six_ways_MMlit", "background_six_ways_LHbg", "testretest_acc_testcsi*")
OUTS = (".tab", ".csv", ".COORD", ".PS", ".CONTROL")
BACKUP = "_ss_0.11.6"
OLD_BACKUPS = ("_ss_0.11.3", BACKUP)
BLOCK = [f" NNORAT={len(METABOLITE_PRIORS)}"] + [
    f" NORATO({i})='{n}'" for i, n in enumerate(METABOLITE_PRIORS, 1)]


def metab_priors_off(text: str) -> str:
    """Add the NORATO block before ``$END`` (refuses a control that already sets priors)."""
    if "NNORAT" in text:
        return text
    if "NRATIO" in text or "CHRATO" in text:
        raise RuntimeError("control already sets NRATIO/CHRATO")
    lines = text.splitlines()
    end = next(i for i, ln in enumerate(lines) if ln.strip().upper() == "$END")
    return "\n".join(lines[:end] + BLOCK + lines[end:]) + "\n"


def folders(sets) -> list[Path]:
    out = []
    for pattern in sets:
        for root in sorted(ROOT.glob(pattern)):
            for ctl in sorted(root.rglob("r000.CONTROL")):
                d = ctl.parent
                if "mrspeclab" in d.parts or any(b in d.parts for b in OLD_BACKUPS):
                    continue
                if "'GSSG'" not in ctl.read_text():
                    continue                      # not refitted at 0.11.4 (not in the paper)
                out.append(d)
    return out


def refit_one(stem: Path) -> None:
    text = metab_priors_off(Path(f"{stem}.CONTROL").read_text())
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
    ds = folders(a.sets)
    print(f"{len(ds)} folders", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        for d in ds:
            n = refit_folder(d, pool)
            print(f"{d.relative_to(ROOT)}: {n} refitted" if n else f"{d.relative_to(ROOT)}: skipped",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
