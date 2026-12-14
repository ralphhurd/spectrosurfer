"""Is elevated 2HG (2-3 mM) detectable with sLASER TE 30? A simulation (RH, 2026-12-14).

No tumor data yet, so the question is answered on the ideal in vivo reference spectra
(``ideal_reference.py``): the wm75 and ACC five-session averages fitted by LCModel give
a realistic truth -- metabolites plus the non-metabolite part (spline + MM + lipid) --
already put into a real session's frame and lineshape (``ideal_<region>_clean.npy``).

1. **2HG in the truth's own lineshape.** The truth curves are LCModel's basis spectra
   times one common lineshape. That lineshape is fitted as a Voigt + frequency shift +
   zero/first-order phase, jointly over NAA, Cre, Glu and MYO, from the basis entries
   onto the truth's curves (each with its own amplitude, whose ratio to the truth
   amplitude gives the basis -> truth unit). The same lineshape applied to the
   simulated 2HG entry (``slaser_add_metabolite.py``) gives its truth curve.
2. **Same construction as the clean FID.** The 2HG curve goes through exactly the steps
   that built ``clean.npy`` (analytic FID, the incremental Gaussian to the session's
   width, gain, frequency); every step is linear, and the gain is recovered by
   rebuilding the 0 mM FID and matching it to the saved one (checked to 1e-6).
3. **Compositions.** ``healthy`` = the truth as is; ``glioma`` = a crude IDH-glioma-like
   change (NAA+NAAG x0.5, Glu x0.7, tCho x1.5, tCr x0.8). 2HG at 0, 1, 2, 3, 5 mM,
   mM from the session's tCr anchor (absolute, so tumor tCr loss does not rescale it).
4. **Fits.** The production LCModel control (0.12.0 defaults: metabolite ratio priors
   off) with ``slaser_30ms_37c_2HG.basis``; noiseless, then ``--draws`` white-noise
   draws at each S/N level (sigma calibrated on LCModel's reported S/N; levels cover a
   single MRSI voxel up to a large region).
5. **Readouts.** Mean and SD (absolute, mM) of 2HG; the fraction with %SD <= 20 and
   <= 30 (LCModel's usual "detected"); the 0 mM FALSE-POSITIVE rate under the same
   rules; and a detection threshold set at the 95th percentile of the 0 mM estimates,
   with the power at each level against it. Crosstalk: Glu, Gln, GABA, GSH, Glu+Gln.

Outputs (subject-derived) to ~/Desktop/ideal_ref/hg2.

    uv run python scripts/ideal_ref/hg2_detectability.py [--draws 40] [--workers 14]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ideal_reference as ir  # noqa: E402
from ideal_mc import anchor_tcr_mm  # noqa: E402
from mrs_core.basis import read_basis  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lineshape import gaussian_weights, incremental_gaussian  # noqa: E402

from mrsi_pipeline.sim.phantom import _analytic_fid  # noqa: E402
from mrsi_pipeline.sim.truth import truth_from_coord  # noqa: E402

BASIS = Path.home() / "Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_2HG.basis"
OUT = ir.OUT / "hg2"
LEVELS_MM = (0.0, 1.0, 2.0, 3.0, 5.0)
#: LCModel S/N levels: single MRSI voxel (~8-16 here) to a large region (wm75 56).
SNR = (10, 20, 40, 80)
COMPOSITIONS = {
    "healthy": {},
    "glioma": {"NAA": 0.5, "NAAG": 0.5, "Glu": 0.7, "GPC": 1.5, "Pch": 1.5,
               "Cre": 0.8, "PCr": 0.8},
}
LINESHAPE_REF = ("NAA", "Cre", "Glu", "MYO")
WATCH = ("2HG", "Glu", "Gln", "Glu+Gln", "GABA", "GSH", "NAA+NAAG", "Cre+PCr", "GPC+Pch")


def _basis_curve(fid, basis, ppm_out, L, G, shift, ph0, ph1):
    """Re[phased FFT(fid x Voigt)] on the coord's ppm axis."""
    t = np.arange(len(fid)) * basis.badelt
    env = (np.exp(-np.pi * L * t) * np.exp(-(np.pi * G * t) ** 2 / (4 * np.log(2)))
           * np.exp(2j * np.pi * shift * t))
    spec = np.fft.fftshift(np.fft.fft(fid * env))
    f = np.fft.fftshift(np.fft.fftfreq(len(fid), basis.badelt))
    ppm = 4.65 - f / basis.hzppm
    spec = spec * np.exp(1j * (ph0 + ph1 * (ppm - 4.65)))
    order = np.argsort(ppm)
    return np.interp(ppm_out, ppm[order], spec.real[order])


def lineshape(truth, basis):
    """Joint Voigt/shift/phase from the basis onto the truth curves; the basis->truth unit."""
    fids = {}
    for m in LINESHAPE_REF:
        e = basis.metabolites[m]
        fids[m] = np.fft.ifft(np.roll(e.spectrum, -e.ishift))   # at true ppm, like 2HG
    target = {m: truth.amplitudes[m] * truth.unit_curves[m] for m in LINESHAPE_REF}

    def res(p):
        out = []
        for m in LINESHAPE_REF:
            c = _basis_curve(fids[m], basis, truth.ppm, *p)
            a = np.dot(c, target[m]) / np.dot(c, c)
            out.append(target[m] - a * c)
        return np.concatenate(out)

    best = None
    for ph0 in np.linspace(-np.pi, np.pi, 8, endpoint=False):
        sol = least_squares(res, [2.0, 3.0, 0.0, ph0, 0.0])
        if best is None or sol.cost < best.cost:
            best = sol
    p = best.x
    report, units = {}, []
    for m in LINESHAPE_REF:
        c = _basis_curve(fids[m], basis, truth.ppm, *p)
        a = np.dot(c, target[m]) / np.dot(c, c)
        corr = float(np.dot(c, target[m]) / np.linalg.norm(c) / np.linalg.norm(target[m]))
        unit = a / truth.amplitudes[m]          # basis curve amplitude per truth unit
        units.append(unit)
        report[m] = dict(corr=corr, unit=float(unit))
    return p, float(np.median(units)), report


def build(truth, spectrum_real, info, *, points, dwell, hzppm):
    """The ideal_reference construction of clean.npy, without the gain."""
    P, S = ir.extended(truth.ppm, spectrum_real, truth.composite)
    clean = _analytic_fid(S, P, points=points, dwell=dwell, hzppm=hzppm) / len(ir.SESSIONS)
    lw_t, lw_r = info["naa_fwhm_ppm"]["truth"], info["naa_fwhm_ppm"]["real"]
    if lw_r > lw_t:
        g = incremental_gaussian(lw_t, lw_r, hzppm=hzppm)
        clean = clean * gaussian_weights(points, dwell, gaussian_hz=g)
    return ir.apply(clean, info["sim_align"]["df_hz"], 0.0, 0.0, dwell, hzppm)


def build_delta(curve, truth, info, *, points, dwell, hzppm):
    """A metabolite-only curve through the same linear steps (no composite)."""
    P, S = ir.extended(truth.ppm, curve, np.zeros_like(curve))
    fid = _analytic_fid(S, P, points=points, dwell=dwell, hzppm=hzppm) / len(ir.SESSIONS)
    lw_t, lw_r = info["naa_fwhm_ppm"]["truth"], info["naa_fwhm_ppm"]["real"]
    if lw_r > lw_t:
        g = incremental_gaussian(lw_t, lw_r, hzppm=hzppm)
        fid = fid * gaussian_weights(points, dwell, gaussian_hz=g)
    return ir.apply(fid, info["sim_align"]["df_hz"], 0.0, 0.0, dwell, hzppm)


def lcm_fit(fid, stem: Path, *, hzppm, dwell):
    from mrsi_pipeline.lcmodel.control import LCModelControl
    from mrsi_pipeline.lcmodel.raw import write_raw
    from mrsi_pipeline.lcmodel.runner import run_control
    from mrsi_pipeline.lcmodel.tab import parse_tab
    raw = write_raw(stem.with_suffix(".RAW"), np.asarray(fid, np.complex128), stem.name)
    c = LCModelControl(basis=BASIS, raw=raw, title=stem.name, tab=stem.with_suffix(".tab"),
                       csv=stem.with_suffix(".csv"), hzpppm=hzppm, deltat=dwell,
                       nunfil=len(fid))
    c.write(stem.with_suffix(".CONTROL"))
    run_control(c)
    tab = parse_tab(c.tab)
    conc = {x.metabolite: x.concentration for x in tab.concentrations}
    sd = {x.metabolite: x.pct_sd for x in tab.concentrations}
    return conc, sd, tab.snr


def region(name: str, draws: int, workers: int) -> list[dict]:
    work = OUT / name
    work.mkdir(parents=True, exist_ok=True)
    tmpl = ir.control_text(ir.SHOWN[name], name)
    hzppm, dwell = float(ir.key(tmpl, "HZPPPM")), float(ir.key(tmpl, "DELTAT"))
    info = json.loads((ir.OUT / f"ideal_{name}_avg.json").read_text())
    saved = np.load(ir.OUT / f"ideal_{name}_clean.npy")
    points = len(saved)
    truth = truth_from_coord(read_coord(ir.OUT / f"ideal_{name}_avg.COORD"))
    basis = read_basis(BASIS)

    mine = build(truth, truth.spectrum(), info, points=points, dwell=dwell, hzppm=hzppm)
    gain = np.vdot(mine, saved) / np.vdot(mine, mine)
    err = np.linalg.norm(saved - gain * mine) / np.linalg.norm(saved)
    if err > 1e-6:
        raise SystemExit(f"{name}: rebuilt clean FID differs from the saved one ({err:.2e})")

    p, unit, ls_report = lineshape(truth, basis)
    e = basis.metabolites["2HG"]
    hg_curve = _basis_curve(np.fft.ifft(e.spectrum), basis, truth.ppm, *p) * unit  # per truth unit
    hg_fid = gain * build_delta(hg_curve, truth, info, points=points, dwell=dwell, hzppm=hzppm)

    tcr_mm = anchor_tcr_mm(ir.SHOWN[name], name)
    tcr_units = truth.amplitudes["Cre"] + truth.amplitudes["PCr"]
    per_mm = tcr_units / tcr_mm                          # truth units per mM

    # sigma: calibrated on LCModel S/N with the healthy 0 mM spectrum
    rng = np.random.default_rng(ir.SEED)
    unit_noise = (rng.standard_normal(points) + 1j * rng.standard_normal(points)) / np.sqrt(2)
    sigma0 = info["sigma"]
    sig = {}
    for level in SNR:
        s = sigma0 * info["target_snr"] / level
        for _ in range(6):
            _, _, snr = lcm_fit(saved + s * unit_noise, work / "calib", hzppm=hzppm, dwell=dwell)
            if abs(snr - level) <= max(1, 0.05 * level):
                break
            s *= snr / level
        sig[level] = s

    rows = []
    nl0 = None
    for comp, scale in COMPOSITIONS.items():
        base = gain * build(truth, truth.spectrum(scale), info, points=points, dwell=dwell,
                            hzppm=hzppm)
        true_mm = {m: truth.amplitudes.get(m, 0.0) * scale.get(m, 1.0) / per_mm
                   for m in truth.amplitudes}
        for mm in LEVELS_MM:
            clean = base + mm * per_mm * hg_fid
            stem = work / f"{comp}_{mm:g}mM"
            conc, sd, snr = lcm_fit(clean, Path(f"{stem}_noiseless"), hzppm=hzppm, dwell=dwell)
            if nl0 is None:
                nl0 = conc
                to_mm = tcr_mm / conc["Cre+PCr"]          # absolute scale, healthy noiseless
            rows.append(dict(region=name, composition=comp, hg2_mM=mm, snr="noiseless",
                             draw=-1, snr_fit=snr,
                             **{f"{m}_mM": conc.get(m, np.nan) * to_mm for m in WATCH},
                             **{f"{m}_sd": sd.get(m, np.nan) for m in WATCH},
                             **{f"true_{m}_mM": true_mm.get(m, np.nan) for m in ("Glu", "Gln", "GABA", "GSH")},
                             ))
            for level in SNR:
                def one(k, level=level, clean=clean, stem=stem, mm=mm, comp=comp):
                    g = np.random.default_rng(ir.SEED * 100 + level * 1000 + k)
                    n = (g.standard_normal(points) + 1j * g.standard_normal(points)) / np.sqrt(2)
                    c, s_, snr_ = lcm_fit(clean + sig[level] * n,
                                          Path(f"{stem}_s{level}_r{k:03d}"), hzppm=hzppm, dwell=dwell)
                    return dict(region=name, composition=comp, hg2_mM=mm, snr=level, draw=k,
                                snr_fit=snr_,
                                **{f"{m}_mM": c.get(m, np.nan) * to_mm for m in WATCH},
                                **{f"{m}_sd": s_.get(m, np.nan) for m in WATCH})
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    rows += list(pool.map(one, range(draws)))
            print(f"{name} {comp} {mm:g} mM done", flush=True)
    meta = dict(region=name, gain_rebuild_err=float(err), lineshape=dict(
        lorentz_hz=float(p[0]), gauss_hz=float(p[1]), shift_hz=float(p[2]),
        ph0=float(p[3]), ph1=float(p[4]), fits=ls_report),
        tcr_mm=tcr_mm, sigma=sig, to_mm=to_mm)
    (work / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draws", type=int, default=40)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--regions", nargs="+", default=["wm75", "acc"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in a.regions:
        rows += region(r, a.draws, a.workers)
    with (OUT / "hg2_fits.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT / "hg2_fits.csv")


if __name__ == "__main__":
    main()
