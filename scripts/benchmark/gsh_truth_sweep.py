"""Noise-free truth sweep: does a recon arm follow a real change in one metabolite (GSH by default)?

The metabolite (``--metabolite``, default GSH) is scaled by each factor in both the GM and WM
tissue truths of sim_cortical series 9
(same geometry, coils and tissue fractions; zero noise), the P-file is rebuilt, fitted through
each recon arm, and every regional spectrum is fitted twice: with LCModel's built-in ratio
priors (as the pipeline does) and with them off (NRATIO=0). The default prior
GSH/Gln+GSH = .286 +- .126 is the one at issue (2026-12-08): sweeping Gln with GSH fixed
(``--metabolite Gln``) measures how far a Gln change leaks into GSH through it (2026-12-09).
The fits use the pipeline's current default control (GSSG omitted since 2026-12-09).

    uv run --extra imaging python scripts/benchmark/gsh_truth_sweep.py \
        [--metabolite GSH] [--out DIR] [--factors 1.0,0.5,0.75,1.25,1.5] [--arms ss_default,ss_matched]

Appends to <out>/results.csv (factor, arm, region, priors, metabolite, est = ratio to tCr);
truth = factor x the arm's series-9 truth_ratio in scores.csv. Re-running skips arms already fitted.
"""
import argparse, csv, json, re, shutil, subprocess, sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import recon_benchmark as rb, recon_benchmark_draws as rd
from mrsi_pipeline.synthetic import study as st
from mrsi_pipeline.synthetic.mrsi import SessionSpec, fine_points, session_kspace, to_ground_truth
from mrsi_pipeline.synthetic.labels import classify
from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
from mrsi_pipeline.sim.basis import read_basis
from mrsi_pipeline.recon.cli import _default_basis
from mrsi_pipeline.synthetic.header import template_header

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--metabolite", default="GSH")
ap.add_argument("--out", type=Path, default=None)
ap.add_argument("--factors", default="1.0,0.5,0.75,1.25,1.5")
ap.add_argument("--arms", default="ss_default,ss_matched")
a = ap.parse_args()
MET = a.metabolite
S = a.out or rb.OUT / f"{MET.lower()}_sweep"; S.mkdir(parents=True, exist_ok=True)
FACTORS = [float(x) for x in a.factors.split(",")]; ARMS = a.arms.split(",")
LCM = Path.home() / "LCModel/LCModel"
man = json.loads((rb.SIMS / "truth/sim_cortical/sim_cortical_9_session_manifest.json").read_text())
spec = SessionSpec(**man["spec"]); tpl = rd.template()
truths = st.load_truth_set(man.get("truth_set", "cortical"))
labels, lab_aff, mask = st._labels_and_mask()
move = np.load(st.PLACEMENT)
fr = rd.tissue_fractions(classify(labels, mask), move @ lab_aff, fine_points(read_mrsi_geometry(tpl), spec.oversample, spec))
basis = read_basis(Path(_default_basis()).expanduser())
_, hdr = template_header(rb.pfile(9)); desc = bytes(hdr.rhs_se_desc).split(b"\0")[0].decode()
kw = dict(exam=9901, series=9, date="20260101", time="180000", description=desc)

def scaled(t, f):
    return replace(t, mM={**t.mM, MET: t.mM[MET] * f})

def ratios(csvf):
    r = list(csv.reader(open(csvf))); h = [x.strip() for x in r[0]]; v = r[1]
    cr = float(v[h.index("Cre+PCr")])
    return {m: float(v[h.index(m)]) / cr for m in ("GSH", "GABA", "Gln", "Glu", "Glu+Gln", "NAA+NAAG", "Gly+MYO")}

out = S / "results.csv"; new = not out.exists()
with open(out, "a", newline="") as fh:
    w = csv.writer(fh)
    if new: w.writerow(["factor", "arm", "region", "priors", "metabolite", "est"])
    for f in FACTORS:
        scan = f"sim_cortical_9_{MET.lower()}{int(round(f*100)):03d}"
        pf = S / "pf" / scan / "P00009.7"
        if not pf.exists():
            k0, meta = session_kspace(tpl, to_ground_truth(scaled(truths["gm"], f), spec.background_scale),
                                      to_ground_truth(scaled(truths["wm"], f), spec.background_scale), fr,
                                      replace(spec, sigma_rel=0.0), basis=basis, coil_cache=rd.COILS)
            rd.write_session_pfile(tpl, pf, k0, **kw)
        for arm in ARMS:
            root = S / arm; (root / "_spant").mkdir(parents=True, exist_ok=True)
            for p in (rb.OUT / arm).glob("sim_cortical_9_percentages_*.txt"):
                shutil.copy2(p, root / p.name.replace("sim_cortical_9_", f"{scan}_"))
            for p in (rb.OUT / arm).glob("sim_cortical_svs*"):
                if p.is_dir(): shutil.copytree(p, root / p.name, dirs_exist_ok=True)
                else: shutil.copy2(p, root / p.name)
            reg = root / f"{scan}_regions"
            if not (root / f"{scan}_regional_results_all.csv").exists():
                rb.fit_pfile(arm, pf, scan, root, S / f"{arm}.log")
            for ctl in sorted(reg.glob(f"{scan}_*.CONTROL")):
                region = ctl.stem[len(scan) + 1:]
                if region.endswith("_off"): continue
                for m, v in ratios(ctl.with_suffix(".csv")).items():
                    w.writerow([f, arm, region, "on", m, v])
                off = reg / f"{ctl.stem}_off"
                txt = ctl.read_text()
                for k in ("PS", "TAB", "CSV"):
                    txt = re.sub(rf"^ FIL{k}=.*$", f" FIL{k}='{off}.{k.lower()}'", txt, flags=re.M)
                txt = txt.replace(" DKNTMN=", " NRATIO=0\n DKNTMN=", 1)
                Path(f"{off}.CONTROL").write_text(txt)
                subprocess.run([str(LCM)], stdin=open(f"{off}.CONTROL"), capture_output=True)
                for m, v in ratios(f"{off}.csv").items():
                    w.writerow([f, arm, region, "off", m, v])
            fh.flush(); print(f, arm, "done", flush=True)
