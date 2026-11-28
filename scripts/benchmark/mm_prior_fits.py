"""SpectroSurfer (LCModel) fits of a six-ways set with a measured MM prior (RH, 2026-11-28).

The criticism to answer: prior knowledge of the main non-metabolite contribution (a
measured MM spectrum) with a stiffer spline should separate metabolites from background
better than LCModel's simulated MM set with our flexible spline (DKNTMN 0.02). Every draw
of the set (``noiseless.RAW``, ``r000..r099.RAW``) is refitted with its own ACC control,
changed only in the MM model and the knot spacing:

* ``ss002_<prior>`` / ``ss015_<prior>`` -- the simulated MM09-MM20 omitted and the measured
  ``MMprior`` (``mm_basis/mm_priors.py``: ``lit`` Landheer 2020, ``pcc`` / ``cso`` Osprey's
  Philips MM) in their place, lipids kept (``compare_mm.variant(.., 'mmexp')``), at DKNTMN
  0.02 and 0.15 (LCModel's default);
* ``ss015_none`` -- no prior, DKNTMN 0.15 (the stiffness change alone).

Writes ``<set>/priors/<arm>/<bg>/fwhm<w>/{noiseless,rNNN}.{CONTROL,tab,COORD,...}`` and a
long CSV ``<set>/priors/<arm>/<arm>_fits.csv`` (condition, draw: 0 = noiseless, metabolite in
the scorer's names, amplitude, relCRLB) that ``score_six_ways.py --osprey label=path`` reads.

    SIX_WAYS_SET=~/Desktop/ideal_ref/background_six_ways uv run --extra imaging \
        python scripts/benchmark/mm_prior_fits.py [--arms ss002_lit ...] [--workers 14]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for sub in ("mm_basis", "ideal_ref"):
    sys.path.insert(0, str(HERE.parent / sub))
import compare_mm  # noqa: E402
import ideal_reference as ir  # noqa: E402
import mm_priors  # noqa: E402
from dkntmn_sweep import with_dkntmn  # noqa: E402

SET = Path(os.environ.get("SIX_WAYS_SET", "~/Desktop/ideal_ref/background_six_ways")).expanduser()
ARMS = {f"ss{k:03.0f}_{p}".replace(".", ""): (p, d) for p in mm_priors.PRIORS for d, k in ((0.02, 2), (0.15, 15))}
ARMS["ss015_none"] = (None, 0.15)
#: LCModel names -> the scorer's (Osprey) vocabulary (as mrspeclab_run.RENAME)
RENAME = {"Cre": "Cr", "Pch": "PCh", "MYO": "mI", "ASP": "Asp", "ASC": "Asc"}


def control(text: str, arm: str) -> str:
    prior, knot = ARMS[arm]
    if prior is not None:
        compare_mm.MMEXP_BASIS = mm_priors.basis_path(prior)
        text = compare_mm.variant(text, "mmexp")
    return with_dkntmn(text, knot)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--limit", type=int, default=None, help="draws per condition (smoke test)")
    a = ap.parse_args()
    man = json.loads((SET / "benchmark_manifest.json").read_text())
    for arm in a.arms:
        jobs = []
        for c in man["conditions"]:
            src = SET / c["folder"]
            text = control((src / "r000.CONTROL").read_text(), arm)
            out = SET / "priors" / arm / c["folder"]
            out.mkdir(parents=True, exist_ok=True)
            names = ["noiseless"] + [f"r{k:03d}" for k in range(c["n_draws"])]
            jobs += [(c["condition"], k, src / f"{n}.RAW", out / n, text)
                     for k, n in enumerate(names[: (a.limit + 1) if a.limit else None])]

        def one(job):
            cond, k, raw, stem, text = job
            Path(f"{stem}.RAW").write_bytes(raw.read_bytes())
            return cond, k, ir.run(ir.edit(text, stem, stem.name, truth=False), stem, pdf=False)

        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(one, jobs))
        rows = [f"{cond},{k},{RENAME.get(x.metabolite, x.metabolite)},{x.concentration:.6g},{x.pct_sd / 100:.6g}"
                for cond, k, tab in res for x in tab.concentrations]
        path = SET / "priors" / arm / f"{arm}_fits.csv"
        path.write_text("condition,draw,metabolite,amplitude,relCRLB\n" + "\n".join(rows) + "\n")
        print(f"{arm}: {len(res)} fits -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
