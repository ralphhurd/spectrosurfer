"""Osprey's measured Philips MM spectra vs our non-metabolite backgrounds (RH, 2026-11-02).

Osprey-MRSI ships one basis with experimental (metabolite-nulled) macromolecules:
``BASIS_Philips_UnEdited_se_MRSI_PRESS_GABA20_wMM_expMM.mat`` (PRESS TE 20, 3 T), entries
``MM_PRESS_PCC`` and ``MM_PRESS_CSO``. Our backgrounds are the non-metabolite part of
LCModel's fit of each ideal regional spectrum (``ideal_<region>_avg.COORD``: the spline
baseline plus LCModel's simulated MM09-MM20 / Lip09-Lip20 curves), for ACC, cortical
wm75 and putamen (sLASER TE 30).

* **A**: ours per unit tCr (each region's spectrum divided by its own Cr+PCr peak height
  at 3.03 ppm): the whole background, and its MM + lipid part without the spline.
* **B**: shapes. Each curve divided by its own maximum at 0.85-1.0 ppm (MM09), so the
  Philips measurement (arbitrary units, other sequence and TE) can be laid over ours:
  our MM + lipid part, and our whole background including the spline (which carries
  the 2.2-2.4, 3.0 and 3.9 ppm MM that LCModel's simulated set lacks).

    uv run python scripts/benchmark/philips_mm_vs_backgrounds.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io  # noqa: E402

from mrs_core.lcmodel.coord import read_coord  # noqa: E402

IDEAL = Path("~/Desktop/ideal_ref").expanduser()
BASIS = Path("~/Desktop/osprey-mrsi/fit/basissets/mrsi/BASIS_Philips_UnEdited_se_MRSI_PRESS_GABA20_wMM_expMM.mat")
REGIONS = {"acc": (IDEAL / "ideal_acc_avg.COORD", "ACC", "#08306B"),
           "wm75": (IDEAL / "ideal_wm75_avg.COORD", "cortical wm75", "#238B45"),
           "put": (IDEAL / "subcort" / "ideal_put_avg.COORD", "putamen", "#D94801")}
PHILIPS = {"MM_PRESS_PCC": ("Philips measured MM, PCC", "#6A51A3", "-"),
           "MM_PRESS_CSO": ("Philips measured MM, CSO (WM)", "#6A51A3", "--")}
LO, HI = 0.5, 4.2
#: MM resonance positions (dotted)
MM_POS = ((0.93, "MM09"), (1.21, "MM12"), (1.39, "MM14"), (1.67, "MM17"), (2.01, "MM20"), (3.0, "MM30"),
          (3.93, "MM39"))


def philips():
    b = scipy.io.loadmat(BASIS.expanduser(), squeeze_me=True, struct_as_record=False)["BASIS"]
    names = [str(n) for n in b.name]
    ppm = np.asarray(b.ppm, float)
    fids = np.asarray(b.fids)
    # FFT direction fixed empirically: the NAA basis spectrum must peak at 2.01 ppm
    best = None
    for f in (lambda x: np.fft.fftshift(np.fft.fft(x)), lambda x: np.fft.fftshift(np.fft.ifft(x))):
        s = f(fids[:, names.index("NAA")]).real
        k = (ppm > 1.5) & (ppm < 2.5)
        err = abs(ppm[k][np.argmax(s[k])] - 2.01)
        if best is None or err < best[0]:
            best = (err, f)
    err, f = best
    if err > 0.03:
        raise SystemExit(f"Philips basis axis not understood (NAA peak off by {err:.2f} ppm)")
    return ppm, {n: f(fids[:, names.index(n)]).real for n in PHILIPS}


def ours():
    out = {}
    for key, (path, label, colour) in REGIONS.items():
        c = read_coord(path)
        k = (c.ppm > 2.95) & (c.ppm < 3.1)
        tcr = (c.contribution("Cre") + c.contribution("PCr"))[k].max()
        mm = sum(c.contribution(n) for n in c.non_metabolites)
        out[key] = (c.ppm, c.composite() / tcr, mm / tcr, c.background / tcr, label, colour)
    return out


def peak09(ppm, y):
    k = (ppm > 0.85) & (ppm < 1.0)
    return y[k].max()


def main() -> int:
    pp, ph = philips()
    reg = ours()
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 8.6), sharex=True)
    for key, (ppm, total, mm, base, label, colour) in reg.items():
        a.plot(ppm, total, color=colour, lw=1.6, label=f"{label}: whole background (spline + MM + lipid)")
        a.plot(ppm, mm, color=colour, lw=1.0, ls="--", label=f"{label}: MM + lipid only")
        b.plot(ppm, mm / peak09(ppm, mm), color=colour, lw=1.0, ls="--", label=f"{label}: MM + lipid (LCModel simulated)")
        b.plot(ppm, total / peak09(ppm, total), color=colour, lw=1.4, alpha=0.75,
               label=f"{label}: whole background (with the spline)")
    for n, (label, colour, ls) in PHILIPS.items():
        y = ph[n]
        b.plot(pp, y / peak09(pp, y), color=colour, lw=1.6, ls=ls, label=label)
    for ax in (a, b):
        ax.axhline(0, color="#343a40", lw=0.6)
        ax.grid(color="#dee2e6", lw=0.5)
        ax.set_xlim(HI, LO)
        for x, t in MM_POS:
            ax.axvline(x, color="#adb5bd", lw=0.5, ls=":")
    a.set_ylabel("per unit tCr peak height")
    a.set_title("A  Our non-metabolite backgrounds (LCModel fit of the ideal regional spectra, sLASER TE 30)",
                fontsize=9.5, loc="left")
    b.set_ylabel("normalised to MM09 (0.85–1.0 ppm) peak")
    b.set_title("B  Shapes: Osprey's measured Philips MM (PRESS TE 20, metabolite-nulled) vs our MM + lipid",
                fontsize=9.5, loc="left")
    b.set_xlabel("ppm")
    a.legend(fontsize=7, frameon=False, ncol=2, loc="lower center")
    b.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    k = (pp > LO) & (pp < HI)
    lim = max(np.nanmax([np.nanmax((v / peak09(pp, v))[k]) for v in ph.values()]), 1.2)
    b.set_ylim(-0.1, lim * 1.08)
    for x, t in MM_POS:
        b.text(x, lim * 1.05, t, fontsize=6.5, color="#868e96", ha="center", va="top")
    fig.text(0.01, 0.005, "Dotted lines: MM resonance positions. Philips spectra are in arbitrary units and from another "
             "sequence, TE and vendor; only their shape is comparable. Our 'MM + lipid' are LCModel's simulated "
             "components as fitted; the spline carries the rest.", fontsize=7, color="#5c6773", wrap=True)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    out = IDEAL / "philips_mm_vs_backgrounds.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
