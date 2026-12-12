"""Re-run the priors-on/off evidence with only the metabolite priors off (RH, 2026-12-11).

The 0.11.4 decision (keep LCModel's built-in ratio priors) compared priors on against every
prior off (NRATIO=0). Since 0.11.6 the switch drops only the metabolite priors (NNORAT/NORATO
= ``lcmodel.control.METABOLITE_PRIORS``; the six Lip/MM priors and -CrCH2/totCr stay on).
This refits the kept controls of the three earlier tests with that variant, ``metaboff``:

    sims    priors_off/<arm>/sim_cortical_9_d*_regions (50 draws, ss_default + ss_matched);
            the kept controls predate 0.11.4, so GSSG is omitted here too and the result is
            compared with variants_long.csv's omitgssg (on) and omitgssg_off (all off)
    gln     gln_noisy_sweep/<arm>/*_regions (Gln x0.5 vs x1.5, 25 paired draws; 0.11.4
            controls), compared with its long.csv on/off
    invivo  V3-V8 test-retest, GUI_output's 0.11.4 controls refitted three ways into
            ~/Desktop/ideal_ref/priors_invivo_metab/: current, nopriors (NRATIO=0), metaboff

    uv run python scripts/benchmark/priors_metab_off.py [--sets sims gln invivo] [--jobs 12]

Each set writes <dir>/metaboff_long.csv; GUI_output is only read.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acc_mrsi_svs_repeatability import GUI, PAIRS  # noqa: E402
from mrsi_pipeline.lcmodel.control import METABOLITE_PRIORS  # noqa: E402

RB = Path.home() / "Desktop/ideal_ref/recon_benchmark"
INVIVO = Path.home() / "Desktop/ideal_ref/priors_invivo_metab"
LCM = Path.home() / "LCModel/LCModel"
REGIONS = ("acc", "wm75", "rmidfront", "supfront")
METS = ("NAA+NAAG", "GPC+Pch", "Gly+MYO", "Glu", "Gln", "Glu+Gln", "GABA", "GSH", "GSSG",
        "ASP", "Tau", "SCY", "Glc", "PE", "NAAG")
TCR = "Cre+PCr"
OMIT = " NOMIT = 1\n CHOMIT(1) = 'GSSG'\n"
METABOFF = f" NNORAT={len(METABOLITE_PRIORS)}\n" + "".join(
    f" NORATO({i})='{n}'\n" for i, n in enumerate(METABOLITE_PRIORS, 1))


def refit(ctl: Path, stem: Path, extra: str) -> dict:
    """Fit ``ctl`` with ``extra`` inserted before DKNTMN, outputs at ``stem``; ratios to tCr."""
    txt = ctl.read_text()
    for k in ("PS", "TAB", "CSV"):
        txt = re.sub(rf"^ FIL{k}=.*$", f" FIL{k}='{stem}.{k.lower()}'", txt, flags=re.M)
    txt = re.sub(r"^ FILCOO=.*\n", "", txt, flags=re.M)
    Path(f"{stem}.CONTROL").write_text(txt.replace(" DKNTMN=", extra + " DKNTMN=", 1))
    with open(f"{stem}.CONTROL") as fh:
        subprocess.run([str(LCM)], stdin=fh, capture_output=True, check=True, cwd=stem.parent)
    Path(f"{stem}.ps").unlink(missing_ok=True)
    r = list(csv.reader(open(f"{stem}.csv")))
    h, v = [x.strip() for x in r[0]], r[1]
    cr = float(v[h.index(TCR)])
    return {m: (float(v[h.index(m)]) / cr, float(v[h.index(m + " %SD")])) if m in h
            else (0.0, float("nan")) for m in METS}


def sims_job(job):
    arm, ctl = job
    if "NOMIT" in ctl.read_text():
        raise RuntimeError(f"{ctl}: expected a pre-0.11.4 control (GSSG fitted)")
    region = ctl.stem.rsplit("_", 1)[1]
    draw = ctl.parent.name.removesuffix("_regions")
    res = refit(ctl, ctl.with_name(f"{ctl.stem}_omitgssg_metaboff"), OMIT + METABOFF)
    return [[arm, draw, region, "omitgssg_metaboff", m, r, sd] for m, (r, sd) in res.items()]


def gln_job(job):
    arm, ctl = job
    if "CHOMIT(1) = 'GSSG'" not in ctl.read_text():
        raise RuntimeError(f"{ctl}: expected a 0.11.4 control (GSSG omitted)")
    scan = ctl.parent.name.removesuffix("_regions")
    factor = int(re.search(r"_gln(\d{3})_", scan).group(1)) / 100
    region = ctl.stem.rsplit("_", 1)[1]
    res = refit(ctl, ctl.with_name(f"{ctl.stem}_metaboff"), METABOFF)
    return [[factor, scan, arm, region, "metaboff", m, r, sd] for m, (r, sd) in res.items()]


INVIVO_VARIANTS = {"current": "", "nopriors": " NRATIO=0\n", "metaboff": METABOFF}


def invivo_job(job):
    vol, sess, scan, region, ctl = job
    if "CHOMIT(1) = 'GSSG'" not in ctl.read_text():
        raise RuntimeError(f"{ctl}: expected a 0.11.4 control (GSSG omitted)")
    dest = INVIVO / scan
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, extra in INVIVO_VARIANTS.items():
        for m, (r, sd) in refit(ctl, dest / f"{ctl.stem}_{name}", extra).items():
            rows.append([vol, sess, scan, region, name, m, r, r * sd / 100])
    return rows


def run(set_name: str, jobs: int) -> Path:
    if set_name == "sims":
        work = [(arm, c) for arm in ("ss_default", "ss_matched") for region in REGIONS
                for c in sorted((RB / "priors_off" / arm).glob(
                    f"sim_cortical_9_d*_regions/sim_cortical_9_d*_{region}.CONTROL"))]
        fn, out = sims_job, RB / "priors_off" / "metaboff_long.csv"
        head = ["arm", "draw", "region", "variant", "metabolite", "ratio", "pct_sd"]
    elif set_name == "gln":
        work = [(arm, c) for arm in ("ss_default", "ss_matched") for region in REGIONS
                for c in sorted((RB / "gln_noisy_sweep" / arm).glob(
                    f"sim_cortical_9_gln*_d*_regions/sim_cortical_9_gln*_d??_{region}.CONTROL"))]
        fn, out = gln_job, RB / "gln_noisy_sweep" / "metaboff_long.csv"
        head = ["factor", "draw", "arm", "region", "priors", "metabolite", "ratio", "pct_sd"]
    else:
        work = []
        for vol, pair in PAIRS.items():
            for k, (scan, svs) in enumerate(pair, 1):
                for region in REGIONS:
                    work.append((vol, k, scan, region, GUI / f"{scan}_regions" / f"{scan}_{region}.CONTROL"))
                study = scan.rsplit("_", 1)[0]
                work.append((vol, k, f"{study}_{svs}", "acc_svs", GUI / f"{study}_svs" / f"{study}_{svs}.CONTROL"))
        INVIVO.mkdir(parents=True, exist_ok=True)
        fn, out = invivo_job, INVIVO / "metaboff_long.csv"
        head = ["volunteer", "session", "scan", "region", "variant", "metabolite", "ratio", "lcm_sd"]
    with open(out, "w", newline="") as fh, ThreadPoolExecutor(jobs) as pool:
        w = csv.writer(fh)
        w.writerow(head)
        for rows in pool.map(fn, work):
            w.writerows(rows)
    print(f"{set_name}: {len(work)} spectra -> {out}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sets", nargs="+", default=["sims", "gln", "invivo"],
                    choices=["sims", "gln", "invivo"])
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    for s in a.sets:
        run(s, a.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
