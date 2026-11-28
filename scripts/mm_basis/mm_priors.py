"""Measured macromolecule priors for the six-ways fitter comparison (RH, 2026-11-28).

The expected criticism of the six-ways result: a fitter given prior knowledge of the
largest non-metabolite contribution (a measured MM spectrum) should separate better
than LCModel's simulated MM set with a flexible spline (DKNTMN 0.02). Three measured
MM spectra are tried as that prior:

* ``lit`` -- Landheer et al. MRM 2020;84:2327 (sLASER TE 32, prefrontal, 10 volunteers;
  ``build_mm_basis.py``'s NNLS Gaussian curve, ``mmexp_curve.csv``);
* ``pcc`` / ``cso`` -- Osprey-MRSI's measured Philips MM (PRESS TE 20, PCC / CSO;
  ``BASIS_Philips_UnEdited_se_MRSI_PRESS_GABA20_wMM_expMM.mat``), represented the same
  way (a non-negative sum of narrow Gaussians on 0.4-4.2 ppm: the shape without its
  noise or residual water).

Each prior *replaces* the fitter's own MM model (lipids kept). The basis entry is called
``MMprior`` everywhere: LCModel's COORD split counts any ``MM*`` name as non-metabolite,
and Osprey's ``scrubMMLipFromBasis`` would delete a column named ``MMexp``/``MMmeas``
(its reserved names for the per-subject measured-MM path, which needs per-file MM data).

Outputs (outside the repo) in ``~/Desktop/synthetic_assets/mm_priors/``:
``slaser_30ms_mm<prior>.basis`` (our basis + ``MMprior``), ``mm_<prior>_curve.csv``,
``mm_priors.png``. ``data_fid(prior)`` gives the prior as an FID on the ACC regional
spectra's scale and frequency (for the MM-truth simulation set).

    uv run --extra imaging python scripts/mm_basis/mm_priors.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ideal_ref"))
sys.path.insert(0, str(HERE.parent / "benchmark"))
import build_mm_basis as bmb  # noqa: E402

ASSET = Path("~/Desktop/synthetic_assets/mm_priors").expanduser()
NAME = "MMprior"
PRIORS = {"lit": "Landheer 2020, sLASER TE 32, prefrontal",
          "pcc": "Osprey Philips MM, PRESS TE 20, PCC",
          "cso": "Osprey Philips MM, PRESS TE 20, CSO (WM)"}
FIT_PPM = bmb.FIT_PPM
FINE = np.linspace(0.0, 4.6, 4601)


def basis_path(prior: str) -> Path:
    return ASSET / f"slaser_30ms_mm{prior}.basis"


def _nnls_curve(ppm: np.ndarray, real: np.ndarray) -> np.ndarray:
    """A non-negative sum of narrow Gaussians fitted to ``real`` on FIT_PPM, on FINE."""
    win = (ppm > FIT_PPM[0]) & (ppm < FIT_PPM[1])
    centres = np.arange(FIT_PPM[0], FIT_PPM[1] + 1e-9, bmb.STEP_PPM)
    g = lambda x: np.exp(-0.5 * ((x[:, None] - centres[None, :]) / bmb.SIGMA_PPM) ** 2)  # noqa: E731
    w, _ = nnls(g(ppm[win]), real[win])
    return g(FINE) @ w


def curves() -> dict[str, np.ndarray]:
    """prior -> absorption curve on FINE (true ppm), each scaled to unit maximum."""
    out = {}
    lit = np.loadtxt(bmb.ASSET / "mmexp_curve.csv", delimiter=",", skiprows=1)
    out["lit"] = np.interp(FINE, lit[:, 0], lit[:, 1])
    import philips_mm_vs_backgrounds as pmb
    pp, ph = pmb.philips()
    o = np.argsort(pp)
    for key, name in (("pcc", "MM_PRESS_PCC"), ("cso", "MM_PRESS_CSO")):
        out[key] = _nnls_curve(pp[o], ph[name][o])
    return {k: v / v.max() for k, v in out.items()}


def build_basis(prior: str, curve: np.ndarray) -> Path:
    """Our basis plus ``MMprior`` (ISHIFT 0, integral comparable to NAA's), as build_mm_basis."""
    from mrsi_pipeline.recon.cli import _default_basis
    from mrsi_pipeline.sim.basis import read_basis
    from mrsi_pipeline.sim.phantom import WATER_PPM, _analytic_fid
    src = Path(_default_basis())
    text = src.read_text()
    b = read_basis(src)
    fid = _analytic_fid(curve, FINE + (WATER_PPM - bmb.BASIS_PPM_REF), points=b.ndatab,
                        dwell=b.badelt, hzppm=b.hzppm, taper_ppm=0.0)
    spec = np.fft.fft(fid)
    spec *= np.abs(b.metabolites["NAA"].spectrum).sum() / np.abs(spec).sum()
    out = basis_path(prior)
    out.write_text(text.rstrip("\n") + "\n" + bmb.entry(text, "NAA", NAME, spec))
    return out


def data_fid(prior: str, region: str = "acc") -> np.ndarray:
    """The prior as an FID on the saved regional spectra's scale and frequency.

    Placed exactly as ``dkntmn_mm.gaussian_fids`` places its Gaussians (curve on the COORD
    axis -> ``_analytic_fid`` -> the shift/scale that took the real composite onto the saved
    FID), and scaled by least squares to the region's real non-metabolite composite over
    0.6-4.0 ppm, so the MM truth has a realistic size.
    """
    import dkntmn_mm
    from mrs_core.lcmodel.coord import read_coord
    split, bs = dkntmn_mm.split, dkntmn_mm.bs
    from mrsi_pipeline.sim.phantom import _analytic_fid
    coord = read_coord(bs.IDEAL / f"ideal_{region}_avg.COORD")
    ppm, composite = coord.ppm, coord.composite()
    saved = (np.load(bs.IDEAL / f"ideal_{region}_clean_avglw.npy")
             - np.load(bs.IDEAL / f"ideal_{region}_metabolites_only_avglw.npy"))
    ctl = bs.control(region)
    n, dwell, hzppm = len(saved), float(split.ir.key(ctl, "DELTAT")), float(split.ir.key(ctl, "HZPPPM"))

    def fid(c):
        P, S = split.ir.extended(ppm, c, c)
        return _analytic_fid(S, P, points=n, dwell=dwell, hzppm=hzppm) / len(split.ir.SESSIONS)

    total = fid(composite)
    best = None
    for df in np.arange(-8.0, 8.0001, 0.02):
        x = split.ir.apply(total, df, 0.0, 0.0, dwell, hzppm)
        a = np.vdot(x, saved) / np.vdot(x, x)
        r = np.linalg.norm(saved - a * x) / np.linalg.norm(saved)
        if best is None or r < best[0]:
            best = (r, df, a)
    _, df, a = best
    y = np.interp(ppm, FINE, curves()[prior])
    k = (ppm > 0.6) & (ppm < 4.0)
    y = y * (y[k] @ composite[k]) / (y[k] @ y[k])
    return a * split.ir.apply(fid(y), df, 0.0, 0.0, dwell, hzppm)


def main() -> int:
    ASSET.mkdir(parents=True, exist_ok=True)
    cs = curves()
    for p, c in cs.items():
        print("wrote", build_basis(p, c))
        np.savetxt(ASSET / f"mm_{p}_curve.csv", np.column_stack([FINE, c]), delimiter=",",
                   header="ppm,absorption (unit max)", comments="")
    from mrs_core.lcmodel.coord import read_coord
    import dkntmn_mm
    coord = read_coord(dkntmn_mm.bs.IDEAL / "ideal_acc_avg.COORD")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    comp = coord.composite()
    k = (coord.ppm > 0.85) & (coord.ppm < 1.0)
    ax.plot(coord.ppm, comp / comp[k].max(), color="#9aa3ad", lw=1.4,
            label="ACC truth background (spline + simulated MM + lipid), MM09-normalised")
    for (p, c), col in zip(cs.items(), ("#2a78d6", "#7b4fc9", "#eb6834")):
        kk = (FINE > 0.85) & (FINE < 1.0)
        ax.plot(FINE, c / c[kk].max(), color=col, lw=1.3, label=PRIORS[p])
    ax.set_xlim(4.2, 0.5)
    ax.axhline(0, color="#343a40", lw=0.6)
    ax.set_xlabel("ppm")
    ax.set_ylabel("normalised at 0.9 ppm")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Measured MM priors (NNLS Gaussian curves) vs the ACC truth background", fontsize=9.5, loc="left")
    fig.tight_layout()
    fig.savefig(ASSET / "mm_priors.png", dpi=130)
    print("wrote", ASSET / "mm_priors.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
