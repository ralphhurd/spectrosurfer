"""Refit the kept regional spectra of priors_onoff_draws.py under further prior/basis variants.

LCModel's default GSH prior is GSH/Gln+GSH = .286 +- .126; the basis fits GSH and GSSG
separately and GSSG has no prior, so glutathione pushed out of GSH can land in GSSG
(RH, 2026-12-09). Variants, each applied to every kept <scan>_<region>.CONTROL:

    nogshprior     the 7 other built-in brain priors, GSH/Gln+GSH dropped
    omitgssg       built-in priors, GSSG omitted from the basis (CHOMIT)
    omitgssg_nogsh both
    omitgssg_off   GSSG omitted and every prior off (NRATIO=0)

Note: an explicit CHRATO list does NOT reproduce LCModel's built-in priors (checked
2026-12-09: writing all 8 out explicitly changes the fit as much as NRATIO=0 does), so
nogshprior is only an approximation of "defaults minus the GSH prior".

    uv run python scripts/benchmark/priors_variants_refit.py [--jobs 12]

Appends rows to <recon_benchmark>/priors_off/variants_long.csv (arm, draw, region, variant,
metabolite, ratio to tCr, LCModel %SD). The 'on' and 'off' variants are read from the fits
priors_onoff_draws.py already made. The 7 kept priors are the strings in the LCModel binary.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path.home() / "Desktop/ideal_ref/recon_benchmark/priors_off"
LCM = Path.home() / "LCModel/LCModel"
REGIONS = ("acc", "wm75", "rmidfront", "supfront")
METS = ("GSH", "GSSG", "GABA", "Gln", "Glu", "Glu+Gln", "NAA+NAAG", "Gly+MYO", "GPC+Pch")
OTHER_PRIORS = ("NAAG/NAA = .15 +- .15", "Asp/Big3 = .05 +- .05", "CrCH2/totCr = .1 +- .25",
                "GABA/Big3 = .03 +- .03", "Glc/Big3 = .03 +- .03", "Scyllo/Big3 = .01 +- .01",
                "Tau/Big3 = .05 +- .05")
NO_GSH = f" NRATIO={len(OTHER_PRIORS)}\n" + "".join(
    f" CHRATO({i})='{p}'\n" for i, p in enumerate(OTHER_PRIORS, 1))
OMIT = " NOMIT = 1\n CHOMIT(1) = 'GSSG'\n"
VARIANTS = {"nogshprior": NO_GSH, "omitgssg": OMIT, "omitgssg_nogsh": OMIT + NO_GSH,
            "omitgssg_off": OMIT + " NRATIO=0\n"}


def read(csvf: Path) -> dict:
    r = list(csv.reader(open(csvf)))
    h = [x.strip() for x in r[0]]
    v = r[1]
    cr = float(v[h.index("Cre+PCr")])
    out = {}
    for m in METS:
        if m in h:
            out[m] = (float(v[h.index(m)]) / cr, float(v[h.index(m + " %SD")]))
        else:                                   # omitted from the basis
            out[m] = (0.0, float("nan"))
    return out


def refit(ctl: Path, name: str) -> Path:
    stem = ctl.with_name(f"{ctl.stem}_{name}")
    txt = ctl.read_text()
    if "NOMIT" in txt or "NRATIO" in txt:
        raise RuntimeError(f"{ctl} already sets NOMIT/NRATIO")
    for k in ("PS", "TAB", "CSV"):
        txt = re.sub(rf"^ FIL{k}=.*$", f" FIL{k}='{stem}.{k.lower()}'", txt, flags=re.M)
    Path(f"{stem}.CONTROL").write_text(txt.replace(" DKNTMN=", VARIANTS[name] + " DKNTMN=", 1))
    with open(f"{stem}.CONTROL") as fh:
        subprocess.run([str(LCM)], stdin=fh, capture_output=True, check=True)
    ps = Path(f"{stem}.ps")
    if ps.exists():
        ps.unlink()
    return Path(f"{stem}.csv")


def one(job):
    arm, ctl = job
    region = ctl.stem.rsplit("_", 1)[1]
    draw = ctl.parent.name.removesuffix("_regions")
    rows = []
    fits = {"on": ctl.with_suffix(".csv"), "off": ctl.with_name(f"{ctl.stem}_off.csv")}
    for name in VARIANTS:
        fits[name] = refit(ctl, name)
    for name, f in fits.items():
        for m, (ratio, sd) in read(f).items():
            rows.append([arm, draw, region, name, m, ratio, sd])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    jobs = [(arm, ctl) for arm in ("ss_default", "ss_matched")
            for region in REGIONS
            for ctl in sorted((OUT / arm).glob(f"sim_cortical_9_d*_regions/sim_cortical_9_d*_{region}.CONTROL"))]
    res = OUT / "variants_long.csv"
    with open(res, "w", newline="") as fh, ThreadPoolExecutor(a.jobs) as pool:
        w = csv.writer(fh)
        w.writerow(["arm", "draw", "region", "variant", "metabolite", "ratio", "pct_sd"])
        for rows in pool.map(one, jobs):
            w.writerows(rows)
    print(f"{len(jobs)} regional spectra x {len(VARIANTS)} variants -> {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
