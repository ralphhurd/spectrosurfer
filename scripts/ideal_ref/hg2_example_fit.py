"""One 2HG simulation fit, shown like an LCModel page (RH, 2026-12-14).

Picks the draw whose 2HG estimate is the median of its 40 (region / composition /
S/N / true 2HG from the arguments), refits its .RAW with LCModel's PostScript and
COORD output on (same control as ``hg2_detectability.py``), and draws:

* left: the noise-free truth -- the simulated spectrum, the tumor lipid/MM added and the
  true 2HG (both as exact differences of the noiseless simulation RAWs, refitted for
  their data on the same axis and scale);
* right: the noisy spectrum with LCModel's fit, baseline, fitted vs true 2HG and the
  residual above, LCModel-style, with the concentration table.

Also writes LCModel's own page as a PDF (ps2pdf).

    uv run python scripts/ideal_ref/hg2_example_fit.py --region acc \\
        --composition glioma_lipmm_hi --snr 20 --hg2 3
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hg2_detectability as h  # noqa: E402
import ideal_reference as ir  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lcmodel.raw import read_raw  # noqa: E402


TITLE = {"healthy": "healthy", "glioma": "glioma (metabolites only)",
         "glioma_lipmm": "glioma + lipid/MM (Lip13 0.5× NAA, MM ×1.5)",
         "glioma_lipmm_hi": "glioma + high lipid/MM (Lip13 2× NAA, MM ×2)"}


def refit(raw: Path, out: Path, *, hzppm: float, dwell: float, nunfil: int):
    from mrsi_pipeline.lcmodel.control import LCModelControl
    from mrsi_pipeline.lcmodel.runner import run_control
    from mrsi_pipeline.lcmodel.tab import parse_tab
    out.mkdir(parents=True, exist_ok=True)
    local = out / raw.name
    shutil.copy2(raw, local)
    stem = local.with_suffix("")
    c = LCModelControl(basis=h.BASIS, raw=local, title=stem.name, tab=stem.with_suffix(".tab"),
                       csv=stem.with_suffix(".csv"), ps=stem.with_suffix(".ps"),
                       coord=stem.with_suffix(".COORD"), hzpppm=hzppm, deltat=dwell,
                       nunfil=nunfil)
    c.write(stem.with_suffix(".CONTROL"))
    run_control(c)
    pdf = stem.with_suffix(".pdf")
    subprocess.run(["ps2pdf", str(c.ps), str(pdf)], check=True)
    return read_coord(c.coord), parse_tab(c.tab), pdf


def frame_map(fid: np.ndarray, co, *, hzppm: float, dwell: float):
    """f(fid) -> Re spectrum on ``co.ppm`` in the phase/shift/scale of LCModel's COORD data,
    fitted from ``fid`` (the FID that fit was run on) to ``co.data``."""
    from scipy.optimize import least_squares
    n = len(fid)
    f = np.fft.fftshift(np.fft.fftfreq(n, dwell))

    def spec(x, sign, ph0, ph1, shift):
        s = np.fft.fftshift(np.fft.fft(x))
        ppm = 4.65 + sign * f / hzppm + shift
        o = np.argsort(ppm)
        z = (np.interp(co.ppm, ppm[o], s.real[o]) + 1j * np.interp(co.ppm, ppm[o], s.imag[o]))
        return (z * np.exp(1j * (ph0 + ph1 * (co.ppm - 4.65)))).real

    best = None
    for sign in (-1, 1):
        for ph0 in np.linspace(-np.pi, np.pi, 8, endpoint=False):
            def res(p, sign=sign):
                y = spec(fid, sign, *p[:3])
                return p[3] * y - co.data
            y0 = spec(fid, sign, ph0, 0.0, 0.0)
            g0 = float(np.dot(y0, co.data) / max(np.dot(y0, y0), 1e-30))
            sol = least_squares(res, [ph0, 0.0, 0.0, g0])
            if best is None or sol.cost < best[1].cost:
                best = (sign, sol)
    sign, sol = best
    rel = float(np.linalg.norm(sol.fun) / np.linalg.norm(co.data))
    print(f"frame map: sign {sign}, ph0 {sol.x[0]:.3f}, ph1 {sol.x[1]:.3f}, "
          f"shift {sol.x[2]:+.4f} ppm, rel. misfit {rel:.3f}")
    return lambda x: sol.x[3] * spec(x, sign, *sol.x[:3])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--region", default="acc")
    ap.add_argument("--composition", default="glioma_lipmm_hi")
    ap.add_argument("--snr", type=int, default=20)
    ap.add_argument("--hg2", type=float, default=3.0)
    a = ap.parse_args()

    fits = pd.concat([pd.read_csv(h.OUT / f) for f in ("hg2_fits.csv", "hg2_fits_lipmm.csv")
                      if (h.OUT / f).exists()], ignore_index=True)
    g = fits[(fits.region == a.region) & (fits.composition == a.composition)
             & (fits.snr == str(a.snr)) & (fits.hg2_mM == a.hg2)]
    if g.empty:
        raise SystemExit("no such fits")
    k = int(g.iloc[(g["2HG_mM"] - g["2HG_mM"].median()).abs().argsort().iloc[0]].draw)
    row = g[g.draw == k].iloc[0]
    stem = f"{a.composition}_{a.hg2:g}mM_s{a.snr}_r{k:03d}"
    work = h.OUT / a.region
    tmpl = ir.control_text(ir.SHOWN[a.region], a.region)
    hzppm, dwell = float(ir.key(tmpl, "HZPPPM")), float(ir.key(tmpl, "DELTAT"))
    raw = work / f"{stem}.RAW"
    nunfil = int(ir.key((work / f"{stem}.CONTROL").read_text(), "NUNFIL"))
    out = h.OUT / "example_fits"
    co, tab, pdf = refit(raw, out, hzppm=hzppm, dwell=dwell, nunfil=nunfil)
    conc = {x.metabolite: x for x in tab.concentrations}
    to_mm = row["2HG_mM"] / conc["2HG"].concentration       # same absolute scale as the CSV

    # Noise-free truth in the fit's own frame. LCModel writes each fit's data after its
    # own phase and frequency correction, so truth curves come from the simulation's
    # FIDs instead: true 2HG = RAW(composition, hg2) - RAW(composition, 0), the added
    # tumor lipid/MM = RAW(composition, 0) - RAW(glioma, 0), all noise-free, both exact.
    # They are put on the plot with the phase / shift / scale that maps this draw's own
    # FID onto LCModel's COORD data (fitted below; the map is checked by its residual).
    def fid(comp: str, mm: float) -> np.ndarray:
        return read_raw(work / f"{comp}_{mm:g}mM_noiseless.RAW")[0]

    noisy = read_raw(raw)[0]
    to_coord = frame_map(noisy, co, hzppm=hzppm, dwell=dwell)
    d_hg = to_coord(fid(a.composition, a.hg2))
    d_0 = to_coord(fid(a.composition, 0.0))
    true_hg = d_hg - d_0
    added = (d_0 - to_coord(fid("glioma", 0.0))) if a.composition in h.LIPMM else None

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(15, 7.2), sharey=True, constrained_layout=True)
    ppm = co.ppm
    top = float(np.nanmax(co.data))
    low = -0.30 * top                       # strip below zero for single components
    mag = 3.0                               # 2HG traces magnified in that strip
    # --- left: truth ---
    axl.plot(ppm, d_hg, color="0.15", lw=1.2, label=f"simulated spectrum with {a.hg2:g} mM 2HG, no noise")
    if added is not None:
        axl.fill_between(ppm, 0, added, color="#9ecae1", alpha=0.7, lw=0,
                         label="added tumor lipid/MM")
    axl.plot(ppm, low + mag * true_hg, color="#e6550d", lw=1.6,
             label=f"true 2HG ({a.hg2:g} mM), ×{mag:g}, offset")
    axl.axhline(low, color="0.85", lw=0.6)
    axl.set_title(f"Truth: {ir.REGION_NAME[a.region]}, {TITLE[a.composition]}", fontsize=11)
    # --- right: LCModel-style fit ---
    res = co.residual
    off = top * 1.06 - float(np.nanmin(res))
    hg = co.contribution("2HG")
    axr.plot(ppm, co.data, color="0.15", lw=0.7, label="data (noise added)")
    axr.plot(ppm, co.fit, color="#d62728", lw=1.3, label="LCModel fit")
    axr.plot(ppm, co.background, color="0.5", lw=1.0, label="LCModel baseline")
    axr.plot(ppm, low + mag * true_hg, color="0.35", lw=1.1, ls="--", label=f"true 2HG, ×{mag:g}")
    axr.plot(ppm, low + mag * hg, color="#e6550d", lw=1.6, label=f"fitted 2HG, ×{mag:g}, offset")
    axr.axhline(low, color="0.85", lw=0.6)
    axr.plot(ppm, res + off, color="0.15", lw=0.6)
    axr.axhline(off, color="0.8", lw=0.6)
    axr.text(4.28, off + float(np.nanmax(res)), "residual (data − fit)", fontsize=9, va="bottom")
    e = conc["2HG"]
    axr.set_title(f"LCModel fit, noise S/N {a.snr} (LCModel reports S/N {tab.snr:g}, "
                  f"FWHM {tab.fwhm_ppm:.3f} ppm)\n2HG {e.concentration * to_mm:.2f} mM, "
                  f"%SD {e.pct_sd:g} (true {a.hg2:g} mM; draw {k}, the median of 40)", fontsize=11)
    lines = ["               mM    %SD"]
    for m in ("2HG", "NAA+NAAG", "Cre+PCr", "GPC+Pch", "Glu", "Gln", "GABA", "GSH",
              "Lip13a+Lip13b", "MM20+Lip20"):
        if m in conc:
            lines.append(f"{m:<14}{conc[m].concentration * to_mm:6.2f}  {conc[m].pct_sd:4g}")
    axr.text(1.01, 0.5, "\n".join(lines), transform=axr.transAxes, ha="left", va="center",
             family="monospace", fontsize=8.5,
             bbox=dict(facecolor="white", edgecolor="0.8", boxstyle="round,pad=0.4"))
    for ax in (axl, axr):
        ax.set_xlim(4.3, 0.1)  # LCModel's ppm direction
        ax.set_ylim(low - 0.08 * top, off + 1.6 * float(np.nanmax(res)))
        ax.set_xlabel("ppm")
        ax.set_yticks([])
        ax.axvspan(2.2, 2.3, color="#fdd0a2", alpha=0.45, lw=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09),
                  ncol=3)
    fig.suptitle("2HG simulation, sLASER TE 30, slaser_30ms_37c_2HG basis. "
                 "Shaded band: 2HG main peak, 2.25 ppm. mM on the healthy tCr anchor", fontsize=10)
    png = h.OUT / f"hg2_example_{a.region}_{a.composition}_{a.hg2:g}mM_s{a.snr}.png"
    fig.savefig(png, dpi=150)
    print(png)
    print(pdf)


if __name__ == "__main__":
    main()
