"""In vivo check of the proposed LCModel default (GSSG omitted, every ratio prior off) on the
V3-V8 test-retest pairs (RH, 2026-12-09).

Each session's kept regional controls (acc, wm75, rmidfront, supfront) and its ACC SVS voxel
are refitted twice from GUI_output's RAW files, outputs redirected to the work folder
(GUI_output is only read):

    current   the control as the pipeline wrote it (LCModel's built-in ratio priors, GSSG fitted)
    omitgssg  + NOMIT GSSG (built-in priors kept)
    nopriors  + NRATIO=0 (GSSG fitted)
    proposed  + NOMIT GSSG + NRATIO=0

Per region, metabolite / tCr: session mean, within-subject SD sw = sqrt(sum d^2 / 2n),
wCV = sw / mean, between-subject SD, ICC(1,1), and the mean LCModel SD (absolute, ratio units).

    uv run python scripts/benchmark/priors_invivo_testretest.py
    # -> ~/Desktop/ideal_ref/priors_invivo/{long,summary}.csv (not git)
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acc_mrsi_svs_repeatability import GUI, PAIRS  # noqa: E402

OUT = Path.home() / "Desktop/ideal_ref/priors_invivo"
LCM = Path.home() / "LCModel/LCModel"
REGIONS = ("acc", "wm75", "rmidfront", "supfront")
METS = ("NAA+NAAG", "GPC+Pch", "Gly+MYO", "Glu", "Gln", "Glu+Gln", "GABA", "GSH", "GSSG",
        "ASP", "Tau", "SCY", "Glc", "PE", "NAAG")
TCR = "Cre+PCr"
OMIT = " NOMIT = 1\n CHOMIT(1) = 'GSSG'\n"
VARIANTS = {"current": "", "omitgssg": OMIT, "nopriors": " NRATIO=0\n", "proposed": OMIT + " NRATIO=0\n"}


def variant(ctl: Path, name: str, dest: Path) -> str:
    txt = ctl.read_text()
    if "NRATIO" in txt or "NOMIT" in txt:
        raise RuntimeError(f"{ctl} already sets NRATIO/NOMIT; extend this script first")
    stem = dest / f"{ctl.stem}_{name}"
    for k in ("PS", "TAB", "CSV", "COO"):
        txt = re.sub(rf"^ FIL{k}=.*$", f" FIL{k}='{stem}.{k.lower()}'", txt, flags=re.M)
    txt = re.sub(r"^ FILCOO=.*\n", "", txt, flags=re.M)
    txt = txt.replace(" DKNTMN=", VARIANTS[name] + " DKNTMN=", 1)
    (dest / f"{ctl.stem}_{name}.CONTROL").write_text(txt)
    return str(stem)


def fit(job):
    vol, sess, scan, region, ctl = job
    dest = OUT / scan
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in VARIANTS:
        stem = variant(ctl, name, dest)
        with open(f"{stem}.CONTROL") as fh:
            subprocess.run([str(LCM)], stdin=fh, capture_output=True, check=True, cwd=dest)
        Path(f"{stem}.ps").unlink(missing_ok=True)
        r = list(csv.reader(open(f"{stem}.csv")))
        h = [x.strip() for x in r[0]]
        v = r[1]
        cr = float(v[h.index(TCR)])
        for m in METS:
            if m in h:
                ratio = float(v[h.index(m)]) / cr
                sd = ratio * float(v[h.index(m + " %SD")]) / 100
            else:
                ratio, sd = 0.0, np.nan
            rows.append(dict(volunteer=vol, session=sess, scan=scan, region=region, variant=name,
                             metabolite=m, ratio=ratio, lcm_sd=sd))
    return rows


def jobs():
    out = []
    for vol, pair in PAIRS.items():
        for k, (scan, svs) in enumerate(pair, 1):
            for region in REGIONS:
                out.append((vol, k, scan, region, GUI / f"{scan}_regions" / f"{scan}_{region}.CONTROL"))
            study = scan.rsplit("_", 1)[0]
            out.append((vol, k, f"{study}_{svs}", "acc_svs",
                        GUI / f"{study}_svs" / f"{study}_{svs}.CONTROL"))
    for j in out:
        if not j[-1].exists():
            raise FileNotFoundError(j[-1])
    return out


def summarise(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (region, var, met), g in d.groupby(["region", "variant", "metabolite"]):
        p = g.pivot_table(index="volunteer", columns="session", values="ratio")
        if p.shape[1] != 2 or p.isna().any().any():
            continue
        diff = p[1] - p[2]
        n = len(p)
        sw = np.sqrt((diff ** 2).sum() / (2 * n))
        means = p.mean(axis=1)
        msb = 2 * means.var(ddof=1)
        msw = sw ** 2
        icc = (msb - msw) / (msb + msw) if msb + msw > 0 else np.nan
        sb = np.sqrt(max(means.var(ddof=1) - msw / 2, 0.0))
        rows.append(dict(region=region, variant=var, metabolite=met, n=n, mean=p.values.mean(),
                         sw=sw, wcv_pct=100 * sw / p.values.mean() if p.values.mean() else np.nan,
                         sb=sb, icc=icc, lcm_sd=g.lcm_sd.mean()))
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        d = pd.DataFrame([r for rows in pool.map(fit, jobs()) for r in rows])
    d.to_csv(OUT / "long.csv", index=False)
    s = summarise(d)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
