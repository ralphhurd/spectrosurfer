"""MM prior knowledge x spline stiffness (RH, 2026-10-18).

Ziegs, Wright & Henning (MRM 2023;89:11-28, 9.4T FID-MRSI) compared LCModel
DKNTMN 0.15 (LCModel's default), 0.25 and 1, with and without a simulated MM
spectrum, and chose MM + 0.25. Our pipeline uses 0.02, where the spline carries
the bulk of the non-metabolite signal and may compete with an MM prior -- so an
MM prior rejected at 0.02 may still be right at a stiffer spline. This crosses
the four MM models with DKNTMN:

* models: ``default`` (LCModel's simulated MM09-MM20 + lipids), ``nomm`` (MM and
  lipid terms omitted), ``split4`` (MM20 split), ``mmexp`` (measured, Landheer 2020);
* DKNTMN: 0.02 (ours), 0.15, 0.25, 1.0 (LCModel caps it at a third of the range).

Part A -- ground truth: the ideal ACC / wm75 spectra (metabolites + the high-S/N
five-session non-metabolite background, own and swapped), S/N 40 / 60, 16 draws,
the same noise for every combination; ratio-to-tCr bias against the truth.

Part B -- in vivo: V2-V8 test-retest regional spectra (``fermi_pcon_nohsvd``)
and each session's SVS ACC, refitted with every combination; within-subject SD
and mean.

Part C -- analytic backgrounds (RH, 2026-10-18): the ground-truth backgrounds of
Part A came from 0.02 fits of the five-session averages, which could favour 0.02.
A broad analytic background no fit produced removes that: a 25 Hz Gaussian at
2.1 ppm (under NAA / Glu / Gln / GABA, where MM20 sits) and at 3.85 ppm (the
creatine study's, Hurd et al. MRM 2026;95:1896), each peak-matched to the real
background and built into an FID exactly as the real ones were.

    uv run --extra imaging python scripts/mm_basis/dkntmn_mm.py [gt|invivo|gauss]
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ideal_ref"))
sys.path.insert(0, str(HERE.parent / "test_retest"))
import background_split as split  # noqa: E402
import background_swap as bs  # noqa: E402
import compare_mm  # noqa: E402
from dkntmn_sweep import with_dkntmn  # noqa: E402

OUT = Path("~/Desktop/dkntmn_mm").expanduser()
MODELS = ("default", "nomm", "split4", "mmexp")
KNOTS = (0.02, 0.15, 0.25, 1.0)
METS = ("GABA", "Glu", "Gln", "Glu+Gln", "GSH", "NAA+NAAG", "MYO", "GPC+Pch")


def control(text: str, model: str, knot: float) -> str:
    return with_dkntmn(compare_mm.variant(text, model), knot)


def part_gt():
    bs.OUT = OUT / "gt"
    bs.OUT.mkdir(parents=True, exist_ok=True)
    metab = {r: np.load(bs.IDEAL / f"ideal_{r}_metabolites_only_avglw.npy") for r in bs.SNR}
    pp = {r: split.parts(r)[0] for r in bs.SNR}
    tcr = {r: bs.fit(metab[r], bs.OUT / f"{r}_metab_tcr", bs.control(r))[1]["Cre+PCr"].concentration
           for r in bs.SNR}
    other = {"acc": "wm75", "wm75": "acc"}
    cases = {}
    for r in bs.SNR:
        cases[(r, "own")] = metab[r] + sum(pp[r].values())
        cases[(r, "other")] = metab[r] + tcr[r] / tcr[other[r]] * sum(pp[other[r]].values())
    rows = []
    for (r, bg), fid in cases.items():
        tr = bs.truth(r)
        work0 = bs.OUT / f"{r}_{bg}"
        work0.mkdir(exist_ok=True)
        sigma = 0.01 * np.abs(fid).max()
        for i in range(4):
            s = np.mean([bs.fit(fid + sigma * bs.noise(len(fid), 900 + j), work0 / f"cal{i}{j}",
                                bs.control(r))[0].snr for j in range(3)])
            sigma *= s / bs.SNR[r]
        jobs = [(m, k, d) for m in MODELS for k in KNOTS for d in range(bs.DRAWS)]

        def one(job):
            m, k, d = job
            work = work0 / f"{m}_{k:.2f}"
            work.mkdir(exist_ok=True)
            return job, bs.fit(fid + sigma * bs.noise(len(fid), 100 + d), work / f"s{d:02d}",
                               control(bs.control(r), m, k))

        with ThreadPoolExecutor(max_workers=16) as pool:
            res = list(pool.map(one, jobs))
        for m in MODELS:
            for k in KNOTS:
                fits = [c for (mm, kk, _), (_, c) in res if (mm, kk) == (m, k)]
                for met in METS:
                    est = np.array([c[met].ratio if met in c else 0.0 for c in fits])
                    rows.append(dict(region=r, background=bg, model=m, dkntmn=k, metabolite=met,
                                     truth=tr[met], bias=float(est.mean() - tr[met]),
                                     sd=float(est.std(ddof=1))))
        print(f"done {r} {bg}", flush=True)
    _write(OUT / "gt.csv", rows)
    print("\nGround truth: mean |bias| (ratio to tCr) over acc/wm75 x own/other background")
    print(f"  {'model':8s} {'DKNTMN':>6s} " + "".join(f"{m:>9s}" for m in METS) + "      all")
    for m in MODELS:
        for k in KNOTS:
            vals = [np.mean([abs(x["bias"]) for x in rows if x["model"] == m and x["dkntmn"] == k
                             and x["metabolite"] == met]) for met in METS]
            print(f"  {m:8s} {k:6.2f} " + "".join(f"{v:9.3f}" for v in vals) + f"  {np.mean(vals):7.3f}")


GAUSS = {"G2.10": 2.10, "G3.85": 3.85}
#: Placement controls (RH, 2026-10-18): the same Gaussian away from the NAA
#: singlet, to test whether the 2.1 ppm Cre/PCr drift is NAA-lineshape coupling.
GAUSS_EXTRA = {"G2.50": 2.50, "G1.50": 1.50}
#: Width controls (RH, 2026-10-18: "perhaps 25 Hz is too narrow for non-metabolite
#: signal around 2 ppm"): name -> (centre ppm, FWHM Hz).
GAUSS_WIDE = {"G2.10w50": (2.10, 50.0), "G2.10w75": (2.10, 75.0)}


def gaussian_fids(region: str) -> dict[str, np.ndarray]:
    """Peak-matched 25 Hz Gaussians as FIDs on the saved spectra's scale/frequency."""
    from mrs_core.lcmodel.coord import read_coord

    from mrsi_pipeline.sim.phantom import _analytic_fid
    from mrsi_pipeline.sim.truth import gaussian_background

    coord = read_coord(bs.IDEAL / f"ideal_{region}_avg.COORD")
    ppm, composite = coord.ppm, coord.composite()
    saved = (np.load(bs.IDEAL / f"ideal_{region}_clean_avglw.npy")
             - np.load(bs.IDEAL / f"ideal_{region}_metabolites_only_avglw.npy"))
    ctl = bs.control(region)
    n, dwell, hzppm = len(saved), float(split.ir.key(ctl, "DELTAT")), float(split.ir.key(ctl, "HZPPPM"))

    def fid(curve):
        P, S = split.ir.extended(ppm, curve, curve)
        return _analytic_fid(S, P, points=n, dwell=dwell, hzppm=hzppm) / len(split.ir.SESSIONS)

    # The scale and shift that took the real composite onto the saved FID.
    total = fid(composite)
    best = None
    for df in np.arange(-8.0, 8.0001, 0.02):
        x = split.ir.apply(total, df, 0.0, 0.0, dwell, hzppm)
        a = np.vdot(x, saved) / np.vdot(x, x)
        r = np.linalg.norm(saved - a * x) / np.linalg.norm(saved)
        if best is None or r < best[0]:
            best = (r, df, a)
    _, df, a = best
    out = {}
    specs = {**{k: (c, 25.0) for k, c in {**GAUSS, **GAUSS_EXTRA}.items()}, **GAUSS_WIDE}
    for name, (centre, fwhm) in specs.items():
        g = gaussian_background(ppm, hzppm=hzppm, centre_ppm=centre, fwhm_hz=fwhm)
        g = g * composite.max() / g.max()                     # peak-matched
        out[name] = a * split.ir.apply(fid(g), df, 0.0, 0.0, dwell, hzppm)
    return out


def part_gauss():
    bs.OUT = OUT / "gauss"
    bs.OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in bs.SNR:
        metab = np.load(bs.IDEAL / f"ideal_{r}_metabolites_only_avglw.npy")
        tr = bs.truth(r)
        for bg, gfid in gaussian_fids(r).items():
            fid = metab + gfid
            work0 = bs.OUT / f"{r}_{bg}"
            work0.mkdir(exist_ok=True)
            sigma = 0.01 * np.abs(fid).max()
            for i in range(4):
                s = np.mean([bs.fit(fid + sigma * bs.noise(len(fid), 900 + j),
                                    work0 / f"cal{i}{j}", bs.control(r))[0].snr for j in range(3)])
                sigma *= s / bs.SNR[r]
            jobs = [(m, k, d) for m in MODELS for k in KNOTS for d in range(bs.DRAWS)]

            def one(job):
                m, k, d = job
                work = work0 / f"{m}_{k:.2f}"
                work.mkdir(exist_ok=True)
                return job, bs.fit(fid + sigma * bs.noise(len(fid), 100 + d), work / f"s{d:02d}",
                                   control(bs.control(r), m, k))

            with ThreadPoolExecutor(max_workers=16) as pool:
                res = list(pool.map(one, jobs))
            for m in MODELS:
                for k in KNOTS:
                    fits = [c for (mm, kk, _), (_, c) in res if (mm, kk) == (m, k)]
                    for met in METS:
                        est = np.array([c[met].ratio if met in c else 0.0 for c in fits])
                        rows.append(dict(region=r, background=bg, model=m, dkntmn=k,
                                         metabolite=met, truth=tr[met],
                                         bias=float(est.mean() - tr[met]),
                                         sd=float(est.std(ddof=1))))
            print(f"done {r} {bg}", flush=True)
    _write(OUT / "gauss.csv", rows)
    for bg in GAUSS:
        print(f"\nAnalytic background {bg} (25 Hz Gaussian, peak-matched): mean |bias| "
              f"(ratio to tCr) over acc / wm75")
        print(f"  {'model':8s} {'DKNTMN':>6s} " + "".join(f"{m:>9s}" for m in METS) + "      all")
        for m in MODELS:
            for k in KNOTS:
                vals = [np.mean([abs(x["bias"]) for x in rows if x["background"] == bg
                                 and x["model"] == m and x["dkntmn"] == k
                                 and x["metabolite"] == met]) for met in METS]
                print(f"  {m:8s} {k:6.2f} " + "".join(f"{v:9.3f}" for v in vals)
                      + f"  {np.mean(vals):7.3f}")


def part_invivo():
    from test_retest import PAIRS
    jobs = []
    for v_name, pair in PAIRS.items():
        for visit, scan in enumerate(pair, 1):
            for roi in ("acc", "wm75"):
                base = compare_mm.TR_WORK / f"{scan}_regions" / f"{scan}_{roi}"
                jobs.append((v_name, visit, scan, f"mrsi_{roi}", Path(f"{base}.RAW"),
                             Path(f"{base}.CONTROL")))
            s = compare_mm.svs_acc(scan.split("_")[0])
            if s:
                jobs.append((v_name, visit, scan, "svs_acc", *s))

    def one(job_mk):
        (v_name, visit, scan, roi, raw, ctl), m, k = job_mk
        work = OUT / "invivo" / f"{m}_{k:.2f}"
        work.mkdir(parents=True, exist_ok=True)
        stem = work / f"{scan}_{roi}"
        Path(f"{stem}.RAW").write_bytes(raw.read_bytes())
        tab = compare_mm.ir.run(compare_mm.ir.edit(control(ctl.read_text(), m, k), stem, stem.name,
                                                   truth=False), stem, pdf=False)
        c = {x.metabolite: x for x in tab.concentrations}
        return dict(volunteer=v_name, visit=visit, scan=scan, roi=roi, model=m, dkntmn=k,
                    **{met: (c[met].ratio if met in c else 0.0) for met in METS})

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(one, [(j, m, k) for j in jobs for m in MODELS for k in KNOTS]))
    _write(OUT / "invivo_fits.csv", rows)
    summ = []
    for roi in ("mrsi_acc", "mrsi_wm75", "svs_acc"):
        for m in MODELS:
            for k in KNOTS:
                by = {(r["volunteer"], r["visit"]): r for r in rows
                      if r["roi"] == roi and r["model"] == m and r["dkntmn"] == k}
                for met in METS:
                    d = [by[(p, 2)][met] - by[(p, 1)][met] for p in PAIRS
                         if (p, 1) in by and (p, 2) in by]
                    summ.append(dict(roi=roi, model=m, dkntmn=k, metabolite=met,
                                     mean=float(np.mean([r[met] for r in by.values()])),
                                     within_sd=float(np.sqrt(np.mean(np.square(d)) / 2))))
    _write(OUT / "invivo_summary.csv", summ)
    for roi in ("mrsi_acc", "mrsi_wm75", "svs_acc"):
        print(f"\n--- in vivo {roi}: mean | within-subject SD (ratio to tCr)")
        print(f"  {'model':8s} {'DKNTMN':>6s} " + "".join(f"{m:>15s}" for m in METS))
        for m in MODELS:
            for k in KNOTS:
                cells = [next(x for x in summ if x["roi"] == roi and x["model"] == m
                              and x["dkntmn"] == k and x["metabolite"] == met) for met in METS]
                print(f"  {m:8s} {k:6.2f} " + "".join(
                    f"{x['mean']:7.3f}|{x['within_sd']:.3f}" for x in cells))


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["gt", "invivo"]
    if "gt" in which:
        part_gt()
    if "invivo" in which:
        part_invivo()
    if "gauss" in which:
        part_gauss()
