"""A measured (inversion-nulled) MM basis entry from Landheer et al. 2020 (RH, 2026-10-17).

RH has avoided a measured MM basis: MM is not the only non-metabolite signal,
one size is unlikely to fit all, and inversion nulling can remove or broaden
short-T2 metabolites; temperature, ischaemia etc. change the non-metabolite
signal. It is worth trying for an application where GABA and Glu are the
expected changes (a new user), so this builds one to test against LCModel's
simulated MM09-MM20 and the split MM20 (``scripts/ideal_ref/mm20_split.py``).

Source (GPL-3.0; kept outside this repository): Landheer K, Gajdosik M, Treacy M,
Juchem C. Concentration and effective T2 relaxation times of macromolecules at
3T. Magn Reson Med 2020;84:2327-37. 10 volunteers, double-inversion-recovery
semi-LASER, prefrontal voxel, TE 32 ms (ours: sLASER TE 30), jMRUI text,
2048 points, 0.25 ms, 123.26 MHz; jMRUI convention ppm = 4.7 + f/MHz.

Steps:

1. read the 10 FIDs; conjugate to LCModel's convention (ppm = 4.65 - f/hz);
2. align each to the mean (frequency by cross-correlation over 0.6-4.2 ppm,
   zero-order phase by complex least squares) and average;
3. represent the averaged absorption spectrum on 0.4-4.2 ppm by a non-negative
   sum of narrow Gaussians (NNLS) -- the measured shape without its noise, and
   nothing from residual water above 4.2 ppm;
4. rebuild it as a complex spectrum on the basis grid (``_analytic_fid``) and
   append it, as ``MMexp`` with ISHIFT 0, to a copy of the default basis.

The encoding is checked by re-encoding the basis's own NAA through the same
writer (``NAAchk``, with NAA omitted). It matches the original to ~1 % whether
NAAchk keeps NAA's ISHIFT or is pre-rolled by it -- the 1 % is LCModel's special
use of the name 'NAA' (a referencing peak), not the encoding. Outputs (all outside the repo) in
``~/Desktop/synthetic_assets/mm_landheer2020/``: ``slaser_30ms_mmexp.basis``,
``mmexp.png``, ``mmexp_curve.csv``.

    uv run --extra imaging python scripts/mm_basis/build_mm_basis.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ideal_ref"))
import ideal_reference as ir  # noqa: E402
from mrs_core.lcmodel.raw import write_raw  # noqa: E402

from mrsi_pipeline.recon.cli import _default_basis  # noqa: E402
from mrsi_pipeline.sim.basis import read_basis  # noqa: E402
from mrsi_pipeline.sim.phantom import _analytic_fid  # noqa: E402

ASSET = Path("~/Desktop/synthetic_assets/mm_landheer2020").expanduser()
DATA = ASSET / "repo" / "MRS_MM_3T"
REGION, TE = "Prefrontal", 32
N, DT, MHZ = 2048, 0.25e-3, 123.26
#: jMRUI files are referenced with water at 4.7 ppm on the carrier (peaks then
#: land at 0.93, 2.04, 3.0, 3.95 -- the expected MM positions).
DATA_PPM_REF = 4.7
#: The basis reads its stored spectrum (ISHIFT 0) as ppm = 4.65 - f/hz (checked:
#: the default basis's NAA sits at 1.956 there and ISHIFT 11 = roll by -11 bins
#: puts it at 2.009); ``_analytic_fid`` places curves against WATER_PPM 4.7.
BASIS_PPM_REF = 4.65
FIT_PPM = (0.4, 4.2)
SIGMA_PPM, STEP_PPM = 0.015, 0.01   # Gaussian dictionary


def read_jmrui(path: Path) -> np.ndarray:
    rows, started = [], False
    for line in path.read_text().splitlines():
        if line.startswith("Signal 1 out of"):
            started = True
            continue
        if started and line.strip():
            rows.append([float(x) for x in line.split()[:2]])
    a = np.array(rows)
    return np.conj(a[:, 0] + 1j * a[:, 1])          # jMRUI (+f) -> LCModel (-f)


def axis(n=N, dt=DT, mhz=MHZ):
    f = np.fft.fftshift(np.fft.fftfreq(n, dt))
    return f, DATA_PPM_REF - f / mhz


def spectrum(fid):
    return np.fft.fftshift(np.fft.fft(fid))


def align(fids):
    f, ppm = axis()
    t = np.arange(N) * DT
    win = (ppm > 0.6) & (ppm < 4.2)
    ref = np.mean(fids, axis=0)
    out = []
    for _ in range(2):
        R = spectrum(ref)
        out = []
        for x in fids:
            best = max(((np.abs(np.vdot(spectrum(x * np.exp(2j * np.pi * d * t))[win], R[win])), d)
                        for d in np.arange(-10, 10.001, 0.1)))
            y = x * np.exp(2j * np.pi * best[1] * t)
            Y = spectrum(y)
            a = np.vdot(Y[win], R[win])
            out.append(y * a / abs(a))
        ref = np.mean(out, axis=0)
    return ref, out


def smooth(avg):
    """Absorption spectrum of ``avg`` as a non-negative sum of Gaussians."""
    _, ppm = axis()
    S = spectrum(avg)
    # zero-order phase maximising the absorption integral over the MM band
    win = (ppm > FIT_PPM[0]) & (ppm < FIT_PPM[1])
    ph = max(np.linspace(-np.pi, np.pi, 721), key=lambda p: (S[win] * np.exp(1j * p)).real.sum())
    real = (S * np.exp(1j * ph)).real
    centres = np.arange(FIT_PPM[0], FIT_PPM[1] + 1e-9, STEP_PPM)
    D = np.exp(-0.5 * ((ppm[win, None] - centres[None, :]) / SIGMA_PPM) ** 2)
    w, _ = nnls(D, real[win])
    fine = np.linspace(0.0, 4.6, 4601)
    curve = np.exp(-0.5 * ((fine[:, None] - centres[None, :]) / SIGMA_PPM) ** 2) @ w
    return ppm, real, fine, curve, float(np.degrees(ph))


# ---- basis writing ---------------------------------------------------------------

def _entry_header(text: str, name: str) -> str:
    """The $NMUSED ... $BASIS ... $END header of entry ``name``."""
    m = re.search(r"( \$NMUSED.*?METABO = '" + re.escape(name) + r"'.*?\$END\n)", text, re.S)
    head = m.group(1)
    return head[head.rindex(" $NMUSED"):]


def entry(text: str, template: str, name: str, spec: np.ndarray, ishift: int = 0,
          conc: float = 1.0) -> str:
    head = _entry_header(text, template)
    head = re.sub(r"METABO = '[^']*'", f"METABO = '{name}'", head)
    head = re.sub(r"ISHIFT = -?\d+", f"ISHIFT = {ishift}", head)
    head = re.sub(r"CONC = +[-0-9.Ee+]+,", f"CONC =  {conc:g},", head)
    vals = np.column_stack([spec.real, spec.imag]).ravel()
    lines = ["".join(f"{v:13.5E}" for v in vals[i:i + 6]) for i in range(0, len(vals), 6)]
    return head + "\n".join(lines) + "\n"


def main():
    ASSET.mkdir(exist_ok=True)
    fids = [read_jmrui(v / REGION / f"TE_{TE}.txt") for v in sorted(DATA.glob("Volunteer_*"))]
    avg, aligned = align(fids)
    ppm, real, fine, curve, ph = smooth(avg)

    basis_path = Path(_default_basis())
    text = basis_path.read_text()
    b = read_basis(basis_path)
    from mrsi_pipeline.sim.phantom import WATER_PPM
    fid = _analytic_fid(curve, fine + (WATER_PPM - BASIS_PPM_REF), points=b.ndatab,
                        dwell=b.badelt, hzppm=b.hzppm, taper_ppm=0.0)
    spec = np.fft.fft(fid)
    # Scale: integral comparable to NAA's entry (LCModel fits the amplitude).
    spec *= np.abs(b.metabolites["NAA"].spectrum).sum() / np.abs(spec).sum()

    naa = b.metabolites["NAA"]
    df = 1.0 / (b.ndatab * b.badelt)
    out = ASSET / "slaser_30ms_mmexp.basis"
    chk = {}
    for sign in (+1, -1):     # which way does ISHIFT move a stored spectrum?
        shifted = np.roll(naa.spectrum, sign * naa.ishift)
        chk[sign] = entry(text, "NAA", "NAAchk", shifted, ishift=0, conc=naa.conc)
    out.write_text(text.rstrip("\n") + "\n" + entry(text, "NAA", "MMexp", spec) )

    # Encoding check on the regional MC wm75 spectrum (noiseless).
    work = ASSET / "check"
    work.mkdir(exist_ok=True)
    clean = np.load(Path("~/Desktop/ideal_ref/ideal_wm75_clean_avglw.npy").expanduser())
    ctl = (Path("~/Desktop/ideal_ref/conditions/wm75/own_1.00/r000.CONTROL").expanduser()
           .read_text())
    stem = work / "orig"
    write_raw(f"{stem}.RAW", clean, stem.name)
    ref_tab = ir.run(ir.edit(ctl, stem, "orig", truth=False), stem, pdf=False)
    ref_naa = next(c.concentration for c in ref_tab.concentrations if c.metabolite == "NAA")
    best = None
    for sign, ent in chk.items():
        bpath = work / f"chk{sign:+d}.basis"
        bpath.write_text(text.rstrip("\n") + "\n" + ent)
        c2 = re.sub(r"FILBAS\s*=\s*'[^']*'", f"FILBAS='{bpath}'", ctl)
        c2 = c2.replace(" $END", " NOMIT = 1\n CHOMIT(1) = 'NAA'\n $END")
        c2 = c2.replace("'NAA+NAAG'", "'NAAchk+NAAG'")
        stem = work / f"chk{sign:+d}"
        write_raw(f"{stem}.RAW", clean, stem.name)
        tab = ir.run(ir.edit(c2, stem, stem.name, truth=False), stem, pdf=False)
        got = next((c.concentration for c in tab.concentrations if c.metabolite == "NAAchk"), np.nan)
        print(f"ISHIFT sign {sign:+d}: NAAchk {got:.4g} vs NAA {ref_naa:.4g}  "
              f"(S/N {tab.snr:g} vs {ref_tab.snr:g})")
        if best is None or abs(got - ref_naa) < abs(best[1] - ref_naa):
            best = (sign, got)
    sign = best[0]
    # MMexp was built in true ppm (ISHIFT 0); report which convention the check found.
    print(f"encoding: stored spectrum + ISHIFT = roll by {sign:+d} x ISHIFT; MMexp uses "
          f"ISHIFT 0 with its peaks placed directly in ppm = {BASIS_PPM_REF} - f/hz")

    np.savetxt(ASSET / "mmexp_curve.csv", np.column_stack([fine, curve]), delimiter=",",
               header="ppm,absorption (arbitrary)", comments="")
    fig, ax = plt.subplots(figsize=(9, 4))
    for y in aligned:
        Y = (spectrum(y) * np.exp(1j * np.radians(ph))).real
        ax.plot(ppm, Y, color="0.75", lw=0.5)
    ax.plot(ppm, real, "k", lw=1, label="mean of 10 (aligned)")
    ax.plot(fine, curve, color="#D55E00", lw=1.5, label="MMexp (NNLS Gaussian sum)")
    for v in (0.93, 2.04, 3.0, 3.93):
        ax.axvline(v, color="0.85", lw=0.5)
    ax.set_xlim(4.4, 0.2)
    ax.set_xlabel("ppm")
    ax.set_title(f"Landheer 2020, {REGION.lower()} TE {TE} ms, 10 volunteers -> MMexp basis entry")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ASSET / "mmexp.png", dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
