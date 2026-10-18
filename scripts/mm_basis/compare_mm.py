"""Three MM models: LCModel default, split MM20, measured MMexp (RH, 2026-10-17).

* ``default`` -- LCModel's simulated MM09/MM12/MM14/MM17/MM20 + lipids;
* ``split4``  -- MM20 split into 2.08 / 2.25 / 1.95 / 3.0 terms
  (``scripts/ideal_ref/mm20_split.py``);
* ``nomm``    -- every MM and lipid term omitted (``ideal_ref/background_nomm``);
* ``mmexp``   -- the simulated MMs omitted and the measured Landheer 2020
  prefrontal TE 32 spectrum (``build_mm_basis.py``) in their place; lipids kept.

Part A, regional Monte Carlo (``ideal_ref`` ACC/wm75 spectra + own / swapped
background, S/N 40 / 60, 16 draws). The truth background there is LCModel's own
MM, so MMexp is mismatched by construction -- this shows its cost under that
mismatch, not whether it is closer to real tissue.

Part B, in vivo: the V2-V8 test-retest regional spectra (ACC, wm75; recon
``fermi_pcon_nohsvd``, the current default) and each session's SVS ACC voxel,
refitted with each model. Within-subject SD (sqrt(mean d^2 / 2)), mean ratio,
mean reported SD, and MRSI ACC - SVS ACC agreement (same session), in ratio to
tCr. GABA and Glu first (RH: the target application).

    uv run --extra imaging python scripts/mm_basis/compare_mm.py [mc|invivo]
"""
from __future__ import annotations

import csv
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ideal_ref"))
sys.path.insert(0, str(HERE.parent / "test_retest"))
import background_split as split  # noqa: E402
import background_swap as bs  # noqa: E402
import ideal_reference as ir  # noqa: E402
import mm20_split  # noqa: E402

OUT = Path("~/Desktop/mm_compare").expanduser()
MMEXP_BASIS = Path("~/Desktop/synthetic_assets/mm_landheer2020/slaser_30ms_mmexp.basis").expanduser()
SIM_MM = ("MM09", "MM12", "MM14", "MM17", "MM20")
VARIANTS = ("default", "nomm", "split4", "mmexp")
METS = ("GABA", "Glu", "Gln", "Glu+Gln", "GSH", "NAA+NAAG", "MYO", "GPC+Pch")
GUI = Path("~/Desktop/GUI_output").expanduser()
TR_WORK = Path("~/Desktop/test_retest_work/fermi_pcon_nohsvd").expanduser()


def variant(text: str, v: str) -> str:
    if v == "default":
        return text
    if v == "nomm":
        import background_nomm
        return background_nomm.no_mm(text)
    if v == "split4":
        sims = mm20_split.VARIANTS["split4"]
        lines = [f" NSIMUL = {max(k for k, _ in sims)}"] + [f" CHSIMU({k}) = '{s}'" for k, s in sims]
        text = text.replace("'MM20+Lip20'", "'MM20a+Lip20'")
        return text.replace(" $END", "\n".join(lines) + "\n $END")
    # mmexp: measured MM in, simulated MMs out, their sums dropped.
    text = re.sub(r"FILBAS\s*=\s*'[^']*'", f"FILBAS='{MMEXP_BASIS}'", text)
    keep, combos = [], []
    for line in text.splitlines():
        k = line.strip().split("=")[0].strip().upper()
        if k.startswith("CHCOMB"):
            if not any(m in line for m in SIM_MM):
                combos.append(line.split("=", 1)[1].strip())
            continue
        if k == "NCOMBI":
            continue
        keep.append(line)
    extra = [f" NCOMBI = {len(combos)}"] + [f" CHCOMB({i + 1}) = {c}" for i, c in enumerate(combos)]
    extra += [f" NOMIT = {len(SIM_MM)}"] + [f" CHOMIT({i + 1}) = '{m}'" for i, m in enumerate(SIM_MM)]
    end = max(i for i, ln in enumerate(keep) if re.match(r"\s*\$END", ln))
    return "\n".join(keep[:end] + extra + keep[end:]) + "\n"


def refit(raw: Path, control: Path, work: Path, tag: str, v: str):
    work.mkdir(parents=True, exist_ok=True)
    stem = work / tag
    (Path(f"{stem}.RAW")).write_bytes(raw.read_bytes())
    tab = ir.run(ir.edit(variant(control.read_text(), v), stem, tag, truth=False), stem, pdf=False)
    return tab, {c.metabolite: c for c in tab.concentrations}


# ---- Part A: regional Monte Carlo -------------------------------------------------

def part_mc():
    bs.OUT = OUT / "mc"
    bs.OUT.mkdir(parents=True, exist_ok=True)
    metab = {r: np.load(bs.IDEAL / f"ideal_{r}_metabolites_only_avglw.npy") for r in bs.SNR}
    pp = {r: split.parts(r)[0] for r in bs.SNR}
    tcr = {r: bs.fit(metab[r], bs.OUT / f"{r}_metab_tcr", bs.control(r))[1]["Cre+PCr"].concentration
           for r in bs.SNR}
    other = {"acc": "wm75", "wm75": "acc"}
    cases = {}
    for r in bs.SNR:
        cases[(r, "own background")] = metab[r] + sum(pp[r].values())
        cases[(r, "other background")] = (metab[r] + tcr[r] / tcr[other[r]]
                                          * sum(pp[other[r]].values()))
        cases[(r, "no background")] = metab[r]
    rows = []
    for (r, label), fid in cases.items():
        tr = bs.truth(r)
        work0 = bs.OUT / f"{r}_{label.replace(' ', '_')}"
        work0.mkdir(exist_ok=True)
        sigma = 0.01 * np.abs(fid).max()
        for i in range(4):
            s = np.mean([bs.fit(fid + sigma * bs.noise(len(fid), 900 + j), work0 / f"cal{i}{j}",
                                bs.control(r))[0].snr for j in range(3)])
            sigma *= s / bs.SNR[r]
        for v in VARIANTS:
            tmpl = variant(bs.control(r), v)
            work = work0 / v
            work.mkdir(exist_ok=True)

            def one(k):
                return bs.fit(fid + sigma * bs.noise(len(fid), 100 + k), work / f"s{k:02d}", tmpl)

            with ThreadPoolExecutor(max_workers=16) as pool:
                res = list(pool.map(one, range(bs.DRAWS)))
            for m in METS:
                est = np.array([c[m].ratio if m in c else 0.0 for _, c in res])
                rows.append(dict(region=r, case=label, variant=v, metabolite=m, truth=tr[m],
                                 bias=float(est.mean() - tr[m]), sd=float(est.std(ddof=1)),
                                 snr=float(np.mean([t.snr for t, _ in res]))))
            sel = {x["metabolite"]: x for x in rows[-len(METS):]}
            print(f"MC {r:5s} {label:17s} {v:8s} S/N {sel['Glu']['snr']:3.0f}  " + "  ".join(
                f"{m} {sel[m]['bias']:+.3f}" for m in METS), flush=True)
    _write(OUT / "mc.csv", rows)


# ---- Part B: in vivo test-retest ----------------------------------------------------

def svs_acc(study: str):
    for r in csv.DictReader(open(GUI / f"{study}_svs_voxels.csv")):
        if "ACC" in r["series_desc"]:
            base = GUI / f"{study}_svs" / f"{study}_{r['structure']}"
            return Path(f"{base}.RAW"), Path(f"{base}.CONTROL")
    return None


def part_invivo():
    from test_retest import PAIRS
    jobs = []
    for v_name, pair in PAIRS.items():
        for visit, scan in enumerate(pair, 1):
            for roi in ("acc", "wm75"):
                base = TR_WORK / f"{scan}_regions" / f"{scan}_{roi}"
                jobs.append((v_name, visit, scan, f"mrsi_{roi}", Path(f"{base}.RAW"),
                             Path(f"{base}.CONTROL")))
            s = svs_acc(scan.split("_")[0])
            if s:
                jobs.append((v_name, visit, scan, "svs_acc", *s))

    def one(job_v):
        (v_name, visit, scan, roi, raw, ctl), var = job_v
        tab, c = refit(raw, ctl, OUT / "invivo" / var, f"{scan}_{roi}", var)
        return dict(volunteer=v_name, visit=visit, scan=scan, roi=roi, variant=var,
                    snr=tab.snr, fwhm=tab.fwhm_ppm,
                    **{f"{m}": (c[m].ratio if m in c else 0.0) for m in METS},
                    **{f"{m}_sd": (c[m].ratio * c[m].pct_sd / 100 if m in c and c[m].pct_sd < 999
                                   else np.nan) for m in METS})

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(one, [(j, v) for j in jobs for v in VARIANTS]))
    _write(OUT / "invivo_fits.csv", rows)
    summary = []
    for roi in ("mrsi_acc", "mrsi_wm75", "svs_acc"):
        for v in VARIANTS:
            sel = [r for r in rows if r["roi"] == roi and r["variant"] == v]
            by = {(r["volunteer"], r["visit"]): r for r in sel}
            for m in METS:
                d = [by[(p, 2)][m] - by[(p, 1)][m] for p in PAIRS if (p, 1) in by and (p, 2) in by]
                summary.append(dict(
                    roi=roi, variant=v, metabolite=m, n_pairs=len(d),
                    mean=float(np.mean([r[m] for r in sel])),
                    within_sd=float(np.sqrt(np.mean(np.square(d)) / 2)) if d else np.nan,
                    reported_sd=float(np.nanmean([r[f"{m}_sd"] for r in sel])),
                    snr=float(np.mean([r["snr"] for r in sel]))))
    for v in VARIANTS:     # MRSI ACC vs SVS ACC, same session
        mr = {(r["volunteer"], r["visit"]): r for r in rows if r["roi"] == "mrsi_acc" and r["variant"] == v}
        sv = {(r["volunteer"], r["visit"]): r for r in rows if r["roi"] == "svs_acc" and r["variant"] == v}
        both = [k for k in mr if k in sv]
        for m in METS:
            diff = np.array([mr[k][m] - sv[k][m] for k in both])
            summary.append(dict(roi="mrsi_acc - svs_acc", variant=v, metabolite=m,
                                n_pairs=len(both), mean=float(diff.mean()),
                                within_sd=float(diff.std(ddof=1)), reported_sd=np.nan, snr=np.nan))
    _write(OUT / "invivo_summary.csv", summary)
    print(f"\n{'roi':18s} {'metab':9s} " + " ".join(f"{v:>22s}" for v in VARIANTS)
          + "   (mean | within-subject SD [reported SD]; agreement rows: mean diff | SD)")
    for roi in ("mrsi_acc", "mrsi_wm75", "svs_acc", "mrsi_acc - svs_acc"):
        for m in METS:
            cells = []
            for v in VARIANTS:
                s = next(x for x in summary if x["roi"] == roi and x["variant"] == v
                         and x["metabolite"] == m)
                rep = "" if np.isnan(s["reported_sd"]) else f" [{s['reported_sd']:.3f}]"
                cells.append(f"{s['mean']:+.3f} | {s['within_sd']:.3f}{rep}")
            print(f"{roi:18s} {m:9s} " + " ".join(f"{c:>22s}" for c in cells))


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["invivo", "mc"]
    if "invivo" in which:
        part_invivo()
    if "mc" in which:
        part_mc()
