"""Experimental non-metabolite backgrounds extracted with the Landheer MM prior (RH, 2026-11-29).

Using the Landheer 2020 MM spectrum itself as a simulation's background
(``background_six_ways.py --mm-truth lit``) hands any fitter given that prior an exact
basis match -- equivalent to adding one of our experimental non-metabolites as a basis
function. Instead, for each of the three high-S/N averaged spectra the six-ways set is
built from (ACC and wm75 of the cortical slab, putamen of the left BG slab;
``ideal_reference.py``):

1. refit the averaged DATA with its own truth control, the simulated MM09-MM20 replaced
   by the measured Landheer MM (``compare_mm.variant(.., 'mmexp')``; lipids, spline and
   DKNTMN unchanged, GSSG still omitted as in the truth fits);
2. background = data - fitted metabolites, i.e. the fitted spline + Landheer MM + lipids
   PLUS the fit residual (RH: keep the residual), read from that fit's .COORD;
3. carry it through exactly the scaling and frequency shift that turned the original
   truth fit into ``ideal_<tag>_clean_avglw.npy`` (recovered from that file), so it
   lands in the same frame as the metabolites the six-ways set uses.

Writes ``<donor dir>/ideal_<tag>_landheer_bg_avglw.npy`` and the refit
(``ideal_<tag>_avg_lit.{CONTROL,COORD,tab,PS,pdf}``) beside the original, and a check
figure ``~/Desktop/ideal_ref/landheer_backgrounds.png`` (old background vs new).

    uv run --extra imaging python scripts/ideal_ref/landheer_backgrounds.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for sub in ("mm_basis", "ideal_ref"):
    sys.path.insert(0, str(HERE.parent / sub))
import compare_mm  # noqa: E402
import ideal_reference as ir  # noqa: E402
import mm_priors  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lcmodel.raw import read_raw  # noqa: E402

from mrsi_pipeline.sim.phantom import _analytic_fid  # noqa: E402
from mrsi_pipeline.sim.truth import truth_from_coord  # noqa: E402

IDEAL = Path("~/Desktop/ideal_ref").expanduser()
DONORS = {"acc": IDEAL, "wm75": IDEAL, "put": IDEAL / "subcort"}


def landheer_control(text: str) -> str:
    """The truth control with the simulated MMs swapped for the Landheer MM prior."""
    kept = [ln for ln in text.splitlines()
            if not re.match(r"\s*(NOMIT|CHOMIT)", ln, re.I)]          # variant() writes its own
    compare_mm.MMEXP_BASIS = mm_priors.basis_path("lit")
    out = compare_mm.variant("\n".join(kept) + "\n", "mmexp")
    omit = list(compare_mm.SIM_MM) + list(ir.TRUTH_OMIT)              # keep GSSG out, as the truth
    out = re.sub(r"^\s*NOMIT\s*=.*\n", "", out, flags=re.M | re.I)
    out = re.sub(r"^\s*CHOMIT\(\d+\)\s*=.*\n", "", out, flags=re.M | re.I)
    block = "\n".join([f" NOMIT = {len(omit)}"] + [f" CHOMIT({i}) = '{m}'" for i, m in enumerate(omit, 1)])
    return re.sub(r"^(\s*\$END)", block + r"\n\1", out, count=1, flags=re.M)


def frame(coord_path: Path, saved: np.ndarray, points: int, dwell: float, hzppm: float):
    """(gain, df_hz) with saved == gain * exp(2 pi i df t) * analytic(truth of coord_path)."""
    t = truth_from_coord(read_coord(coord_path))
    P, S = ir.extended(t.ppm, t.spectrum(), t.composite)
    f0 = _analytic_fid(S, P, points=points, dwell=dwell, hzppm=hzppm)
    tt = np.arange(points) * dwell
    n = 400
    r = saved[:n] / f0[:n]
    df = np.polyfit(tt[:n], np.unwrap(np.angle(r)), 1)[0] / (2 * np.pi)
    gain = np.median((saved[:n] * np.exp(-2j * np.pi * df * tt[:n])) / f0[:n])
    rebuilt = gain * np.exp(2j * np.pi * df * tt) * f0
    err = np.abs(rebuilt - saved).max() / np.abs(saved).max()
    if err > 1e-3:
        raise SystemExit(f"{coord_path.name}: frame not recovered ({err:.1e})")
    return gain, df


def background_spectrum(coord_path: Path):
    """data - fitted metabolites (= fitted spline + MM + lipids + residual), on the .COORD axis."""
    c = read_coord(coord_path)
    return c.ppm, c.data - c.metabolite_signal(), c


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 1, figsize=(8.5, 8.5), sharex=True)
    for ax, (tag, d) in zip(axs, DONORS.items()):
        avg = d / f"ideal_{tag}_avg"
        text = Path(f"{avg}.CONTROL").read_text()
        hzppm, dwell = float(ir.key(text, "HZPPPM")), float(ir.key(text, "DELTAT"))
        fid, _ = read_raw(f"{avg}.RAW")
        points = len(fid)
        stem = d / f"ideal_{tag}_avg_lit"
        Path(f"{stem}.RAW").write_bytes(Path(f"{avg}.RAW").read_bytes())
        from mrsi_pipeline.lcmodel.tab import parse_tab
        orig = parse_tab(f"{avg}.tab")
        tab = ir.run(ir.edit(landheer_control(text), stem,
                             f"ideal {tag}: averaged data refit with the Landheer MM prior", truth=False), stem)
        gain, df = frame(Path(f"{avg}.COORD"), np.load(d / f"ideal_{tag}_clean_avglw.npy"), points, dwell, hzppm)
        ppm, bg, c = background_spectrum(Path(f"{stem}.COORD"))
        # FREE refit, as the original truth fit was. Its fitted phase differs a little from the
        # original's, and that is not a frame error to undo: the phase changes the background
        # itself (mostly the residual water's dispersion tail across the window), so data -
        # metabolites is defined only together with its own fit's phase. (Tested 2026-11-29:
        # pinning the phases makes LCModel move its shift and stops even the original control
        # reproducing its own .COORD on the putamen.) The background is placed with the donor's
        # existing scaling and frequency, as the current donor backgrounds are under the ACC
        # metabolites.
        tt = np.arange(points) * dwell
        def an(pp, yy):
            P, S = ir.extended(pp, yy, yy)
            return _analytic_fid(S, P, points=points, dwell=dwell, hzppm=hzppm)
        fid_bg = gain * np.exp(2j * np.pi * df * tt) * an(ppm, bg)
        print(f"{tag}: refit phases {tab.phase0_deg} deg, {tab.phase1_deg_per_ppm} deg/ppm, shift {tab.data_shift_ppm} "
              f"(original {orig.phase0_deg}, {orig.phase1_deg_per_ppm}, {orig.data_shift_ppm})")
        np.save(d / f"ideal_{tag}_landheer_bg_avglw.npy", fid_bg)
        old = np.load(d / f"ideal_{tag}_clean_avglw.npy") - np.load(d / f"ideal_{tag}_metabolites_only_avglw.npy")
        sp = lambda x: np.fft.fftshift(np.fft.fft(x))                       # noqa: E731
        axis = ir.axes(points, dwell, hzppm)[2]
        mm = next((x for x in tab.concentrations if x.metabolite.startswith("MM")), None)
        print(f"{tag}: Landheer refit S/N {tab.snr}, FWHM {tab.fwhm_ppm}, MM prior "
              f"{mm.metabolite if mm else '?'} %SD {mm.pct_sd if mm else '?'}; frame gain {abs(gain):.4g}, df {df:.3f} Hz; "
              f"residual rms / background rms (window) {np.std(c.data - c.fit) / np.std(bg):.3f}")
        ax.plot(axis, sp(old).real, color="#9aa3ad", lw=1.0, label="current (LCModel simulated MM: spline + MM + lipid)")
        ax.plot(axis, sp(fid_bg).real, color="#2a78d6", lw=0.9, label="new (data − metabolites, Landheer MM fit, residual kept)")
        ax.set_xlim(4.3, 0.1)
        ax.set_title(f"{tag} background", loc="left", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    axs[-1].set_xlabel("ppm")
    fig.tight_layout()
    fig.savefig(IDEAL / "landheer_backgrounds.png", dpi=130)
    print("wrote", IDEAL / "landheer_backgrounds.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
