"""Two follow-ups to the 2.1 ppm Gaussian background (RH, 2026-10-18).

With a 25 Hz Gaussian at 2.1 ppm (``dkntmn_mm.py`` part C), PCr/tCr rose (ACC
0.48 -> 0.56, truth 0.437), GABA went to 0, and LCModel's reported "Data shift"
moved +0.005 ppm; the PDFs showed MM09 inflated (no 0.9 ppm signal in the test)
with the spline pushed negative everywhere.

1. **Fixed referencing** -- the fit's shift pinned at the truth: ``PPMSHF`` = the
   metabolites-only spectrum's shift, with ``SHIFMN(2)``/``SHIFMX(2)`` +-0.0005 ppm
   around it. (The reported "Data shift" does not change -- it is LCModel's
   pre-fit estimate -- but the fit does, and a correctly referenced spectrum is
   untouched.)
2. **A realistic MM pattern** -- a matching MM09: a 25 Hz Gaussian at 0.91 ppm
   added to the 2.1 ppm one, sized by the MM09 / MM20 peak ratio of the real
   composite (``ideal_<region>_avg.COORD``).

Backgrounds: real, G2.10, G2.10+G0.91; fits: default / split4 at DKNTMN 0.02,
each with LCModel's own referencing and with it fixed; S/N 40 / 60, 16 draws.

    uv run --extra imaging python scripts/mm_basis/refix_mm09.py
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
import background_split as split  # noqa: E402
import background_swap as bs  # noqa: E402
import compare_mm  # noqa: E402
import dkntmn_mm  # noqa: E402

OUT = Path("~/Desktop/refix").expanduser()
MODELS = ("default", "split4")
METS = ("GABA", "Glu", "Gln", "GSH", "NAA+NAAG", "MYO", "GPC+Pch")
HALF_WIDTH_PPM = 0.0005


def fixed(text: str, shift: float) -> str:
    lines = (f" PPMSHF={shift:.4f}\n SHIFMN(2)={shift - HALF_WIDTH_PPM:.4f}\n"
             f" SHIFMX(2)={shift + HALF_WIDTH_PPM:.4f}\n")
    return text.replace(" $END", lines + " $END")


def mm09_fid(region: str) -> np.ndarray:
    """A 25 Hz Gaussian at 0.91 ppm, scaled to the G2.10 one by the real
    composite's MM09 / MM20 peak ratio."""
    from mrs_core.lcmodel.coord import read_coord

    coord = read_coord(bs.IDEAL / f"ideal_{region}_avg.COORD")
    ratio = coord.contribution("MM09").max() / coord.contribution("MM20").max()
    old = dict(dkntmn_mm.GAUSS)
    dkntmn_mm.GAUSS.clear()
    dkntmn_mm.GAUSS.update({"G0.91": 0.91, "G2.10": 2.10})
    g = dkntmn_mm.gaussian_fids(region)
    dkntmn_mm.GAUSS.clear()
    dkntmn_mm.GAUSS.update(old)
    return g["G2.10"], ratio * g["G0.91"], ratio


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bs.OUT = OUT
    rows = []
    for r in bs.SNR:
        metab = np.load(bs.IDEAL / f"ideal_{r}_metabolites_only_avglw.npy")
        true_shift = bs.fit(metab, OUT / f"{r}_metab_shift", bs.control(r))[0].data_shift_ppm
        g21, g09, ratio = mm09_fid(r)
        print(f"{r}: true shift {true_shift:+.4f} ppm; MM09/MM20 peak ratio {ratio:.2f}", flush=True)
        backgrounds = {"real": sum(split.parts(r)[0].values()), "G2.10": g21,
                       "G2.10+G0.91": g21 + g09}
        tr = bs.truth(r)
        for bg, b in backgrounds.items():
            fid = metab + b
            work0 = OUT / f"{r}_{bg}"
            work0.mkdir(exist_ok=True)
            sigma = 0.01 * np.abs(fid).max()
            for i in range(4):
                s = np.mean([bs.fit(fid + sigma * bs.noise(len(fid), 900 + j), work0 / f"cal{i}{j}",
                                    bs.control(r))[0].snr for j in range(3)])
                sigma *= s / bs.SNR[r]
            variants = {(m, ref): (fixed(compare_mm.variant(bs.control(r), m), true_shift)
                                   if ref == "fixed" else compare_mm.variant(bs.control(r), m))
                        for m in MODELS for ref in ("lcmodel", "fixed")}

            def one(job):
                key, d = job
                work = work0 / f"{key[0]}_{key[1]}"
                work.mkdir(exist_ok=True)
                return key, bs.fit(fid + sigma * bs.noise(len(fid), 100 + d), work / f"s{d:02d}",
                                   variants[key])

            with ThreadPoolExecutor(max_workers=16) as pool:
                res = list(pool.map(one, [(k, d) for k in variants for d in range(bs.DRAWS)]))
            for key in variants:
                fits = [(t, c) for k, (t, c) in res if k == key]
                pcr = np.array([c["PCr"].concentration / (c["Cre"].concentration + c["PCr"].concentration)
                                for _, c in fits])
                row = dict(region=r, background=bg, model=key[0], referencing=key[1],
                           snr=float(np.mean([t.snr for t, _ in fits])),
                           pcr_frac=float(pcr.mean()), pcr_frac_sd=float(pcr.std(ddof=1)))
                for m in ("MM09", "MM20"):
                    row[f"{m}_ratio"] = float(np.mean([c[m].ratio if m in c else np.nan for _, c in fits]))
                for met in METS:
                    est = np.array([c[met].ratio if met in c else 0.0 for _, c in fits])
                    row[f"{met}_bias"] = float(est.mean() - tr[met])
                rows.append(row)
                print(f"  {r:5s} {bg:12s} {key[0]:8s} {key[1]:8s} S/N {row['snr']:3.0f}  PCr/tCr "
                      f"{row['pcr_frac']:.3f}±{row['pcr_frac_sd']:.3f}  MM09 {row['MM09_ratio']:.2f}  "
                      f"MM20 {row['MM20_ratio']:.2f}  " + "  ".join(
                          f"{met} {row[met + '_bias']:+.3f}" for met in METS), flush=True)
    with open(OUT / "refix_mm09.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
