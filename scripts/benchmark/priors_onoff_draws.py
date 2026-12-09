"""Same 50 noise draws of series 9 as recon_benchmark_draws.py, each regional spectrum fitted with
LCModel's built-in ratio priors on (as the pipeline does) and off (NRATIO=0).

Same seeds (SEED0 + d) as the draws, so the priors-on rows reproduce draws_long.csv. Each
regional RAW and CONTROL is kept, so other prior variants can be refitted without the recon.

    uv run --extra imaging python scripts/benchmark/priors_onoff_draws.py [--arms ss_default,ss_matched] [--draws 50]

Output: <recon_benchmark>/priors_off/long.csv (arm, draw, region, priors, metabolite, ratio to tCr,
LCModel %SD). Resumable: draws already in long.csv are skipped.
"""
import argparse, csv, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recon_benchmark as rb, recon_benchmark_draws as rd
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--arms", default="ss_default,ss_matched")
ap.add_argument("--draws", type=int, default=50)
a = ap.parse_args()
ARMS = a.arms.split(","); N = a.draws
OUT = rb.OUT / "priors_off"; LCM = Path.home() / "LCModel/LCModel"
REG = ("acc", "wm75", "rmidfront", "supfront")
METS = ("GSH", "GABA", "Gln", "Glu", "Glu+Gln", "NAA+NAAG", "Gly+MYO", "GPC+Pch")

def read(csvf):
    r = list(csv.reader(open(csvf))); h = [x.strip() for x in r[0]]; v = r[1]
    cr = float(v[h.index("Cre+PCr")])
    return {m: (float(v[h.index(m)]) / cr, float(v[h.index(m + " %SD")])) for m in METS}

k0, sigma, seed, chol, tpl, kw, desc = rd.noise_free(9)
scans = [f"sim_cortical_9_d{d:02d}" for d in range(1, N + 1)]
for arm in ARMS:
    (OUT / arm / "_spant").mkdir(parents=True, exist_ok=True)
    src = rb.OUT / arm
    for f in src.glob("sim_cortical_9_percentages_*.txt"):
        for s in scans:
            shutil.copy2(f, OUT / arm / f.name.replace("sim_cortical_9_", f"{s}_"))
    for f in src.glob("sim_cortical_svs*"):
        (shutil.copytree(f, OUT / arm / f.name, dirs_exist_ok=True) if f.is_dir() else shutil.copy2(f, OUT / arm / f.name))
res = OUT / "long.csv"; new = not res.exists()
fh = open(res, "a", newline=""); w = csv.writer(fh)
if new: w.writerow(["arm", "draw", "region", "priors", "metabolite", "ratio", "pct_sd"])
done = set()
if not new:
    done = {(r["arm"], r["draw"]) for r in csv.DictReader(open(res))}
for d, scan in enumerate(scans, 1):
    todo = [a for a in ARMS if (a, scan) not in done]
    if not todo: continue
    pf = rd.write_draw(k0, sigma, rd.SEED0 + d, chol, tpl, kw, desc, OUT / "_pfiles" / scan / "P00009.7")
    def one(arm):
        root = OUT / arm; rows = []
        rb.fit_pfile(arm, pf, scan, root, OUT / f"{arm}.log")
        reg = root / f"{scan}_regions"
        for region in REG:
            ctl = reg / f"{scan}_{region}.CONTROL"
            for m, (r, sd) in read(ctl.with_suffix(".csv")).items():
                rows.append([arm, scan, region, "on", m, r, sd])
            off = reg / f"{scan}_{region}_off"; txt = ctl.read_text()
            for k in ("PS", "TAB", "CSV"):
                txt = re.sub(rf"^ FIL{k}=.*$", f" FIL{k}='{off}.{k.lower()}'", txt, flags=re.M)
            Path(f"{off}.CONTROL").write_text(txt.replace(" DKNTMN=", " NRATIO=0\n DKNTMN=", 1))
            subprocess.run([str(LCM)], stdin=open(f"{off}.CONTROL"), capture_output=True)
            for m, (r, sd) in read(f"{off}.csv").items():
                rows.append([arm, scan, region, "off", m, r, sd])
        shutil.rmtree(root / f"{scan}_fits", ignore_errors=True)
        for f in reg.glob("*"):
            if f.suffix.lower() in (".ps", ".pdf", ".png"): f.unlink()
        return rows
    with ThreadPoolExecutor(len(todo)) as pool:
        for rows in pool.map(one, todo): w.writerows(rows)
    fh.flush(); shutil.rmtree(pf.parent); print(scan, "done", flush=True)
