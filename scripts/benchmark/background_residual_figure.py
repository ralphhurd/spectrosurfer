"""Non-metabolite background and residual of every fitter on the six-ways sims (RH, 2026-11-17).

The six-ways truth (``scripts/ideal_ref/background_six_ways.py``) is the same ACC
metabolites under three measured non-metabolite backgrounds (spline + MM + lipid of the
ACC, putamen and wm75 truths). Because the background is known exactly, each fitter's
estimate of it can be compared with the truth, and the bias in a metabolite read off
the spectral region where the background estimate goes wrong:

* a  true background (black) and each fitter's fitted non-metabolite signal
  (spline baseline + its MM / lipid components), mean over the draws;
* b  background error = fitted - true;
* c  mean residual (data - complete fit);
* d  Glx (or, ``--metric mI``, mI) bias against the mean background error in that
  metabolite's bands (Glu/Gln: 2.05-2.50 and
  3.70-3.80 ppm), one point per fitter x condition.

Curves are in units of the noiseless tCr (3.03 ppm) peak height. Each fitter's own data
spectrum (noiseless) is matched to ours by scale and ppm shift, and the truth is mapped
through that.

Inputs: LCModel ``.COORD`` beside each draw; MRSpecLAB ``mrspeclab/<arm>/<cond>/<NNNNNN>/lcm.coord``
(000000 = noiseless); Osprey ``components/osprey_<arm>.mat`` from ``osprey_six_ways_components.m``.

    uv run python scripts/benchmark/background_residual_figure.py [--draws 30] [--fwhm 0.045]
    uv run python scripts/benchmark/background_residual_figure.py --suffix _four \
        --fitters lcm osp_default osp_wide_ourbasis msl_default
    SIX_WAYS_SET=~/Desktop/ideal_ref/background_six_ways_G3.85 uv run python \
        scripts/benchmark/background_residual_figure.py --metric mI \
        --fitters lcm osp_default osp_wide_ourbasis msl_default msl_ourbasis
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lcmodel.raw import read_raw  # noqa: E402

IDEAL = Path("~/Desktop/ideal_ref").expanduser()
#: SIX_WAYS_SET selects another set (e.g. background_six_ways_G3.85)
SET = Path(os.environ.get("SIX_WAYS_SET", IDEAL / "background_six_ways")).expanduser()
COMP = SET / "components"
DONORS = {"acc": (IDEAL, "acc"), "wm75": (IDEAL, "wm75"), "put": (IDEAL / "subcort", "put")}
BG_LABEL = {"acc": "ACC background (native)", "put": "putamen background", "wm75": "wm75 background"}
SW, HZPPM, REF = 5000.0, 127.765091, 4.65
#: (key, bias-table name, legend label, colour, line style) -- palette as fitters_bias_crlb_figure.py
FITTERS = [("lcm", "LCModel", "SpectroSurfer (LCModel)", "#2a78d6", "-"),
           ("osp_default", "Osprey default", "Osprey-MRSI default (its basis, fit 1.8–4.0 ppm)", "#eb6834", "-"),
           ("osp_ourbasis", "Osprey, our basis", "Osprey-MRSI, our basis, fit 1.8–4.0 ppm", "#1baf7a", "--"),
           ("osp_ph0fixed", "Osprey, our basis, ph0 = 0", "Osprey-MRSI, our basis, fit 1.8–4.0 ppm, ph0 fixed at 0", "#b5179e", "-"),
           ("osp_matched", "Osprey matched", "Osprey-MRSI, our basis + LCModel-matched", "#eda100", "-"),
           ("osp_wide", "Osprey default, 0.2-4.3 ppm", "Osprey-MRSI default, fit 0.2–4.3 ppm", "#7b4fc9", ":"),
           ("osp_wide_ourbasis", "Osprey, our basis, 0.2-4.3 ppm", "Osprey-MRSI, our basis, fit 0.2–4.3 ppm", "#7b4fc9", "-."),
           ("msl_default", "MRSpecLAB default", "MRSpecLAB default (no MM/lipid model)", "#e87ba4", "-"),
           ("msl_ourbasis", "MRSpecLAB, our basis", "MRSpecLAB, our basis + its control", "#008300", "--")]
#: measured-MM prior arms (RH, 2026-11-28; mm_basis/mm_priors.py, mm_prior_fits.py): the prior replaces
#: each fitter's own MM model; 'pri_' = SpectroSurfer's LCModel with our control at DKNTMN 0.02 / 0.15
PRIOR_LABEL = {"lit": "Landheer MM", "pcc": "Philips PCC MM", "cso": "Philips CSO MM"}
for _p, _shade in zip(PRIOR_LABEL, ("#0b4a8f", "#4f9be8", "#93c3f5")):
    FITTERS += [(f"pri_ss002_{_p}", f"SpectroSurfer + {PRIOR_LABEL[_p]}",
                 f"SpectroSurfer (LCModel) + {PRIOR_LABEL[_p]} prior, DKNTMN 0.02", _shade, "-"),
                (f"pri_ss015_{_p}", f"SpectroSurfer + {PRIOR_LABEL[_p]}, DKNTMN 0.15",
                 f"SpectroSurfer (LCModel) + {PRIOR_LABEL[_p]} prior, DKNTMN 0.15", _shade, "--")]
for _p, _shade in zip(PRIOR_LABEL, ("#005c00", "#2fa52f", "#86cf86")):
    FITTERS.append((f"msl_ourbasis_mm{_p}", f"MRSpecLAB + {PRIOR_LABEL[_p]}",
                    f"MRSpecLAB, our basis + {PRIOR_LABEL[_p]} prior, its control", _shade, "-"))
for _p, _shade in zip(PRIOR_LABEL, ("#a3400f", "#eb6834", "#f4a77f")):
    FITTERS.append((f"osp_mm{_p}", f"Osprey + {PRIOR_LABEL[_p]}",
                    f"Osprey-MRSI, our basis + {PRIOR_LABEL[_p]} prior, 1.8–4.0 ppm", _shade, "-"))
FITTERS.append(("pri_ss015_none", "SpectroSurfer, DKNTMN 0.15",
                "SpectroSurfer (LCModel), simulated MM, DKNTMN 0.15", "#6c7a89", "--"))
#: spant ABfit (RH, 2026-11-30; abfit_six_ways.R): its adaptive baseline + simulated MM/lipids
FITTERS += [("abf_ourbasis", "ABfit, our basis", "ABfit (spant), our basis + its simulated MM/lipids", "#8c564b", "-"),
            ("abf_default", "ABfit default", "ABfit (spant) default (its simulated PRESS basis)", "#c49c94", "--")]
GLX_BAND = ((2.05, 2.50), (3.70, 3.80))
#: where LCModel places the fitted NAA peak with our basis (its .COORD axis); ABfit's axis is
#: re-referenced to it for display (``abfit``)
NAA_PPM = 2.008
#: --metric -> (bias-table metabolite, its bands, text for the bands)
METRICS = {"Glx": ("Glx", GLX_BAND, "Glu/Gln (2.05–2.50, 3.70–3.80 ppm)"),
           "mI": ("mI", ((3.45, 3.70), (4.00, 4.12)), "mI (3.45–3.70, 4.00–4.12 ppm)")}
INK, MUTED, GRID = "#212529", "#5c6773", "#e3e6ea"


# ---------------------------------------------------------------- truth, in our FFT frame
def _spec(fid: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft(fid))


def truth_parts(bg: str, fwhm: str) -> tuple[np.ndarray, np.ndarray]:
    """(metabolite, background) FIDs of the condition, broadened as the noiseless.RAW."""
    def load(d, kind):
        p, tag = DONORS[d]
        return np.load(p / f"ideal_{tag}_{kind}_avglw.npy")

    def tcr(d):
        from mrsi_pipeline.lcmodel.tab import parse_tab
        return parse_tab(SET / f"tcr_{d}.tab").by_metabolite()["Cre+PCr"].concentration

    metab = load("acc", "metabolites_only")
    own = SET / f"background_{bg}.npy"                  # an analytic set (background_six_ways --gauss)
    back = (np.load(own) if own.is_file()
            else (load(bg, "clean") - load(bg, "metabolites_only")) * tcr("acc") / tcr(bg))
    nl = read_raw(SET / bg / f"fwhm{fwhm}" / "noiseless.RAW")[0]
    base = metab + back
    n = 1024                                          # the Gaussian envelope, where it is well defined
    t = np.arange(len(nl))
    w = np.real(nl[:n] / base[:n])
    # fit exp(-(b t)^2) to the ratio over the early points (robust to late-point division noise)
    good = np.abs(base[:n]) > 0.05 * np.abs(base[:n]).max()
    b = np.sqrt(max(np.polyfit(t[:n][good] ** 2, -np.log(np.clip(w[good], 1e-6, None)), 1)[0], 0.0))
    env = np.exp(-(b * t) ** 2)
    check = np.abs(base * env - nl).max() / np.abs(nl).max()
    if check > 1e-3:
        raise SystemExit(f"{bg} {fwhm}: broadening not recovered ({check:.1e})")
    return metab * env, back * env


def ppm_axis(n: int, sign: int) -> np.ndarray:
    f = (np.arange(n) - n // 2) * SW / n
    return REF + sign * f / HZPPM


def align(p_f: np.ndarray, d_f: np.ndarray, s_ours: np.ndarray):
    """Map our (unphased) spectra into a fitter's frame: scale, ppm shift and phase.

    The fitter's noiseless data is matched as d = Re[a e^{i(phi0 + phi1 (p - 4.65))} S(p + shift)].
    The phase matters: LCModel writes its .COORD data and curves AFTER its own fitted phase
    (e.g. -24 deg, -7.8 deg/ppm for MRSpecLAB on the 3.85 ppm Gaussian), so an unphased truth
    would show the dispersion tails of large peaks as "background error". Osprey exports the
    unphased data with a model in the same frame, so its phase comes out ~0.
    Returns (mapping, relative misfit, (phi0 deg, phi1 deg/ppm, shift ppm)).
    """
    m = (p_f > 0.5) & (p_f < 4.1)
    rel_p = p_f - 4.65
    best = None
    for sign in (1, -1):
        ax = ppm_axis(len(s_ours), sign)
        o = np.argsort(ax)
        for sh in np.arange(-0.15, 0.1501, 0.002):
            sre = np.interp(p_f[m] + sh, ax[o], s_ours.real[o])
            sim = np.interp(p_f[m] + sh, ax[o], s_ours.imag[o])
            z = sre + 1j * sim
            for ph1 in np.deg2rad(np.arange(-20.0, 20.01, 0.5)):
                zz = z * np.exp(1j * ph1 * rel_p[m])
                X = np.c_[zz.real, -zz.imag]               # Re(c z) with c = c1 + i c2
                c, *_ = np.linalg.lstsq(X, d_f[m], rcond=None)
                r = np.sum((d_f[m] - X @ c) ** 2)
                if best is None or r < best[0]:
                    best = (r, sign, sh, ph1, c)
    r, sign, sh, ph1, c = best
    # refine the first-order phase around the grid optimum
    ax = ppm_axis(len(s_ours), sign)
    o = np.argsort(ax)
    z = np.interp(p_f[m] + sh, ax[o], s_ours.real[o]) + 1j * np.interp(p_f[m] + sh, ax[o], s_ours.imag[o])
    for ph in ph1 + np.deg2rad(np.arange(-0.5, 0.501, 0.02)):
        zz = z * np.exp(1j * ph * rel_p[m])
        X = np.c_[zz.real, -zz.imag]
        cc, *_ = np.linalg.lstsq(X, d_f[m], rcond=None)
        rr = np.sum((d_f[m] - X @ cc) ** 2)
        if rr < r:
            r, ph1, c = rr, ph, cc
    coef = c[0] + 1j * c[1]

    def to_f(spec):
        zs = np.interp(p_f + sh, ax[o], spec.real[o]) + 1j * np.interp(p_f + sh, ax[o], spec.imag[o])
        return (coef * np.exp(1j * ph1 * rel_p) * zs).real

    to_f.gain = float(abs(coef))          # the fitter's amplitude scale relative to ours
    return to_f, r / np.sum(d_f[m] ** 2), (float(np.degrees(np.angle(coef))), float(np.degrees(ph1)), float(sh))


# ---------------------------------------------------------------- fitters' curves
def _coord_stack(paths):
    cs = [read_coord(p) for p in paths]
    return dict(ppm=cs[0].ppm, data=np.array([c.data for c in cs]), fit=np.array([c.fit for c in cs]),
                nonmet=np.array([c.composite() for c in cs]),
                met=np.array([c.metabolite_signal() for c in cs]))


def lcmodel(cond: str, draws: int, root: Path | None = None):
    bg, fw = cond.split("_fwhm")
    d = (root or SET) / bg / f"fwhm{fw}"
    nl = _coord_stack([d / "noiseless.COORD"])
    dr = _coord_stack([d / f"r{k:03d}.COORD" for k in range(draws)])
    return nl, dr


def mrspeclab(arm: str, cond: str, draws: int):
    d = SET / "mrspeclab" / arm / cond
    nl = _coord_stack([d / "000000" / "lcm.coord"])
    return nl, _coord_stack([d / f"{k:06d}" / "lcm.coord" for k in range(1, draws + 1)])


def osprey(arm: str, cond: str, draws: int):
    from scipy.io import loadmat
    C = loadmat(COMP / f"osprey_{arm}.mat", squeeze_me=True, struct_as_record=False)["C"]
    c = next(x for x in np.atleast_1d(C) if x.cond == cond)
    nonmet = c.baseline + c.mmlip
    met = getattr(c, "metab", None)                    # older exports lack the metabolite sum
    met = np.full_like(c.fit, np.nan) if met is None or np.size(met) == 0 else met
    pick = lambda a, sl: np.nan_to_num(np.atleast_2d(a.T)[sl], nan=0.0) if a is not met \
        else np.atleast_2d(a.T)[sl]  # noqa: E731
    p = np.asarray(c.ppm, float)
    lo, hi = sorted(np.atleast_1d(c.range).astype(float))   # Osprey's fit range: the model is
    keep = (p >= lo) & (p <= hi) & np.isfinite(np.atleast_2d(c.fit.T)[0])   # not fitted outside it
    nd = min(draws, c.data.shape[1] - 1)
    mk = lambda sl: dict(ppm=p[keep], data=pick(c.data, sl)[:, keep], fit=pick(c.fit, sl)[:, keep],  # noqa: E731
                         nonmet=pick(nonmet, sl)[:, keep], met=pick(met, sl)[:, keep])
    return mk(slice(0, 1)), mk(slice(1, nd + 1))


def abfit(arm: str, cond: str, draws: int):
    """spant ABfit (abfit_six_ways.R + abfit_curves.R): its phased real spectra, 0.2-4.0 ppm.

    spant reports the spectra on the data's own axis, not re-referenced by its fitted shift as
    LCModel's .COORD is (NAA at 1.956 against LCModel's 2.008 on the two-Gaussian set). For
    display the axis is re-referenced the same way: one constant per condition, putting the
    noiseless fit's NAA peak at NAA_PPM. The truth is mapped onto each fitter's own axis
    (``align``), so the scores do not depend on it."""
    import pandas as pd
    c = pd.read_csv(SET / "abfit" / arm / f"{cond}_curves.csv")
    p = c[c.draw == 0].ppm.to_numpy()
    m0 = c[c.draw == 0].met.to_numpy()
    w = (p > 1.85) & (p < 2.15)
    p = p + (NAA_PPM - p[w][np.argmax(m0[w])])

    def mk(ks):
        g = [c[c.draw == k] for k in ks]
        return dict(ppm=p, **{f: np.array([x[f].to_numpy() for x in g]) for f in ("data", "fit", "nonmet", "met")})
    nd = min(draws, int(c.draw.max()))
    return mk([0]), mk(range(1, nd + 1))


def curves(key: str, cond: str, draws: int):
    if key == "lcm":
        return lcmodel(cond, draws)
    src, arm = key.split("_", 1)
    if src == "pri":                                   # mm_prior_fits.py: LCModel with an MM prior
        return lcmodel(cond, draws, SET / "priors" / arm)
    if src == "abf":
        return abfit(arm, cond, draws)
    return mrspeclab(arm, cond, draws) if src == "msl" else osprey(arm, cond, draws)


def available(key: str) -> bool:
    """Whether a fitter's curves exist for this set."""
    if key == "lcm":
        return True
    src, arm = key.split("_", 1)
    if src == "pri":
        return (SET / "priors" / arm).is_dir()
    if src == "msl":
        return (SET / "mrspeclab" / arm).is_dir()
    if src == "abf":
        return any((SET / "abfit" / arm).glob("*_curves.csv"))
    return (COMP / f"osprey_{arm}.mat").is_file()


# ---------------------------------------------------------------- per fitter x condition
def summarise(key: str, cond: str, draws: int, bands=GLX_BAND) -> dict:
    bg, fw = cond.split("_fwhm")
    metab, back = truth_parts(bg, fw)
    nl, dr = curves(key, cond, draws)
    p = nl["ppm"]
    o = np.argsort(p)
    p = p[o]
    d0 = nl["data"][0][o]
    to_f, misfit, phase = align(p, d0, _spec(metab + back))
    tb = to_f(_spec(back))
    norm = d0[(p > 2.95) & (p < 3.10)].max()          # tCr peak height of the noiseless data
    mean = lambda a: a.mean(axis=0)[o] / norm          # noqa: E731
    out = dict(ppm=p, true_bg=tb / norm, fit_bg=mean(dr["nonmet"]), resid=mean(dr["data"] - dr["fit"]),
               nl_fit_bg=nl["nonmet"][0][o] / norm, misfit=misfit, phase=phase,
               true_met=to_f(_spec(metab)) / norm, fit_met=mean(dr["met"]))
    out["bg_err"] = out["fit_bg"] - out["true_bg"]
    out["true_all"] = out["true_bg"] + out["true_met"]          # the noiseless data, in this frame
    out["fit_all"] = mean(dr["fit"])
    out["met_err"] = out["fit_met"] - out["true_met"]
    # decomposition check: fit = metabolites + background (+ nothing else), per draw
    gap = dr["fit"] - dr["nonmet"] - dr["met"]
    out["closure"] = float(np.nanmax(np.abs(gap.mean(axis=0)))) / norm if np.isfinite(gap).any() else np.nan
    band = np.zeros_like(p, bool)
    for lo, hi in bands:
        band |= (p >= lo) & (p <= hi)
    out["band_err"] = out["bg_err"][band].mean()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--fwhm", default="0.045", help="linewidth shown in panels a-c")
    ap.add_argument("--fitters", nargs="+", metavar="KEY",
                    help=f"subset of {[f[0] for f in FITTERS]} (drawn solid); default all")
    ap.add_argument("--metric", choices=list(METRICS), default="Glx",
                    help="metabolite for panel d (and the gray bands)")
    ap.add_argument("--suffix", default="", help="appended to the output file names")
    a = ap.parse_args()
    man = json.loads((SET / "benchmark_manifest.json").read_text())
    conds = [c["condition"] for c in man["conditions"]]
    prior = lambda k: k.startswith("pri_") or "_mm" in k  # noqa: E731  (only when asked for)
    have = [f for f in FITTERS if available(f[0]) and (not prior(f[0]) or (a.fitters and f[0] in a.fitters))]
    if a.fitters:
        have = [(k, b, lab, col, "-") for k, b, lab, col, _ in have if k in a.fitters]
    res = {(k, c): summarise(k, c, a.draws, METRICS[a.metric][1]) for k, *_ in have for c in conds}
    for (k, c), r in res.items():
        if r["misfit"] > 0.02:
            print(f"warning: {k} {c} truth alignment misfit {r['misfit']:.3f}")
    # bias tables (score_six_ways.py): the main one, then any later arms scored separately
    bias = None
    for f in (SET / "mrspeclab" / "six_ways_lcmodel_vs_osprey.csv", COMP / "six_ways_lcmodel_vs_osprey.csv",
              SET / "six_ways_lcmodel_vs_osprey.csv", SET / "abfit" / "six_ways_lcmodel_vs_osprey.csv"):
        if f.is_file():
            w = pd.read_csv(f)
            bias = w if bias is None else pd.concat([bias, w[~w.fitter.isin(bias.fitter.unique())]])

    label_of = {c["condition"]: c["background"] for c in man["conditions"]}
    bgs = list(dict.fromkeys(c.split("_fwhm")[0] for c in conds))
    bgs.sort(key=lambda b: list(BG_LABEL).index(b) if b in BG_LABEL else len(BG_LABEL))   # acc, put, wm75
    single = len(bgs) == 1                                 # one background: rows = the linewidths
    rows_c = conds if single else [f"{bg}_fwhm{a.fwhm}" for bg in bgs]
    marks = dict(zip(rows_c if single else bgs, "os^Dv"))
    nrow = len(rows_c)
    fig = plt.figure(figsize=(14, 3.4 * nrow))
    gs = fig.add_gridspec(nrow, 4, width_ratios=[1.2, 1.2, 1.2, 1.05], hspace=0.34, wspace=0.3)
    for i, cond in enumerate(rows_c):
        axs = [fig.add_subplot(gs[i, j]) for j in range(3)]
        for k, _b, label, col, ls in have:
            r = res[(k, cond)]
            axs[0].plot(r["ppm"], r["fit_bg"], ls, color=col, lw=1.3, label=label)
            axs[1].plot(r["ppm"], r["bg_err"], ls, color=col, lw=1.3)
            axs[2].plot(r["ppm"], r["resid"], ls, color=col, lw=1.1)
        r0 = res[("lcm", cond)]
        axs[0].plot(r0["ppm"], r0["true_bg"], color=INK, lw=2.2, label="true background", zorder=5)
        titles = ["fitted vs true background", "background error (fitted − true)",
                  "mean residual (data − fit)"]
        for j, ax in enumerate(axs):
            for lo, hi in METRICS[a.metric][1]:
                ax.axvspan(lo, hi, color="#eef1f4", zorder=0)
            if j:
                ax.axhline(0, color=INK, lw=0.8, zorder=1)
            ax.set_xlim(4.2, 0.2)
            ax.set_title(f"{'abc'[j]}{i + 1}  {titles[j]}", loc="left", fontsize=9, color=INK)
            _style(ax)
            if i == nrow - 1:
                ax.set_xlabel("ppm", fontsize=8.5, color=INK)
        bg, fw = cond.split("_fwhm")
        row = f"FWHM {fw} ppm" if single else BG_LABEL.get(bg, label_of[cond])   # single: named in the note
        axs[0].set_ylabel(f"{row}\n× noiseless tCr height", fontsize=8.5, color=INK)
        axs[1].set_ylim(-0.26, 0.40)
        axs[2].set_ylim(-0.10, 0.10)
        if i == 0:
            handles = axs[0].get_legend_handles_labels()

    ax = fig.add_subplot(gs[:, 3])
    for k, bname, label, col, ls in have:
        for c in conds:
            b = bias[(bias.fitter == bname) & (bias.condition == c) & (bias.metabolite == METRICS[a.metric][0])]
            if b.empty:
                continue
            mk = marks[c] if single else marks[c.split("_fwhm")[0]]
            ax.plot(res[(k, c)]["band_err"], b.bias.iloc[0], mk, color=col, ms=7, mec="white", mew=0.8,
                    alpha=0.95 if single or c.endswith(a.fwhm) else 0.55)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(0, color=INK, lw=0.8)
    for key, mk in marks.items():
        ax.plot([], [], mk, color=MUTED, ms=7,
                label=f"FWHM {key.split('_fwhm')[1]}" if single else BG_LABEL.get(key, key))
    ax.legend(loc="upper left" if a.metric == "mI" else "lower left", fontsize=7.5, frameon=False, labelcolor=INK)
    ax.set_xlabel(f"mean background error, {a.metric} bands\n(× tCr height; < 0 = underestimated)",
                  fontsize=8.5, color=INK)
    ax.set_ylabel(f"{a.metric} bias (ratio to tCr)", fontsize=8.5, color=INK)
    ax.set_title(f"d  {a.metric} bias vs background error\n" + ("(fitter × linewidth)" if single else
                 "(fitter × condition; faded = other width)"),
                 loc="left", fontsize=9, color=INK)
    _style(ax)
    fig.legend(*handles, loc="upper center", ncol=5 if len(have) > 4 else len(have) + 1, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.995),
               labelcolor=INK)
    what = (f"ACC metabolites over a single {label_of[conds[0]]} (no MM or lipid in the truth), S/N 35; "
            f"mean over {a.draws} noise draws" if single else
            ("Six-ways sims: ACC metabolites under three measured backgrounds, each re-extracted from its "
             "averaged data after a fit with the Landheer MM prior (data − fitted metabolites, residual kept), "
             if SET.name.endswith("_LHbg") else
             "Six-ways sims: ACC metabolites under three measured backgrounds (spline + MM + lipid), ") +
            f"S/N 35; panels a–c at LCModel FWHM {a.fwhm} ppm, mean over {a.draws} noise draws")
    fig.text(0.01, 0.005, f"{what}. Gray bands: {METRICS[a.metric][2]}."
             "\nFitted non-metabolite = spline baseline + the fitter's own MM/lipid "
             "components. Residual and background error together show where the fitter moved signal between "
             "background and metabolites.", fontsize=7.5, color=MUTED, va="bottom")
    fig.subplots_adjust(top=1 - 0.09 * 3 / nrow, bottom=0.09 * 3 / nrow, left=0.06, right=0.985)
    out = SET / "mrspeclab"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"background_residual_fitters{a.suffix}.{ext}", dpi=170)
    rows = [dict(fitter=k, condition=c, band_bg_err=r["band_err"], metric=a.metric, align_misfit=r["misfit"],
                 closure=r["closure"], phase0_deg=r["phase"][0], phase1_deg_ppm=r["phase"][1],
                 shift_ppm=r["phase"][2]) for (k, c), r in res.items()]
    pd.DataFrame(rows).to_csv(out / f"background_residual_fitters{a.suffix}.csv", index=False, float_format="%.4f")
    print("wrote", out / f"background_residual_fitters{a.suffix}.png")
    for (k, c), r in res.items():
        if not np.isfinite(r["closure"]) or r["closure"] > 0.01:
            print(f"warning: {k} {c}: fit - (metabolites + background) up to {r['closure']:.3g} x tCr height")
    metabolite_figure(res, have, rows_c, label_of, single, nrow, a, out)
    return 0


def metabolite_figure(res, have, rows_c, label_of, single, nrow, a, out) -> None:
    """Companion figure: what each fitter put into the METABOLITES.

    a fitted vs true metabolite spectrum, b metabolite error (fitted - true), c mean residual.
    data - fit = (true - fitted metabolites) + (true - fitted background) + noise, so b, c
    and the background error of the main figure sum to zero (up to the noise mean).
    """
    fig = plt.figure(figsize=(12, 3.4 * nrow))
    gs = fig.add_gridspec(nrow, 3, hspace=0.34, wspace=0.28)
    titles = ["fitted vs true metabolites", "metabolite error (fitted − true)", "mean residual (data − fit)"]
    for i, cond in enumerate(rows_c):
        axs = [fig.add_subplot(gs[i, j]) for j in range(3)]
        for k, _b, label, col, ls in have:
            r = res[(k, cond)]
            axs[0].plot(r["ppm"], r["fit_met"], ls, color=col, lw=1.2, label=label)
            axs[1].plot(r["ppm"], r["met_err"], ls, color=col, lw=1.2)
            axs[2].plot(r["ppm"], r["resid"], ls, color=col, lw=1.0)
        r0 = res[("lcm", cond)]
        axs[0].plot(r0["ppm"], r0["true_met"], color=INK, lw=1.0, ls=(0, (3, 2)), label="true metabolites",
                    zorder=5)
        for j, ax in enumerate(axs):
            for lo, hi in METRICS[a.metric][1]:
                ax.axvspan(lo, hi, color="#eef1f4", zorder=0)
            if j:
                ax.axhline(0, color=INK, lw=0.8, zorder=1)
            ax.set_xlim(4.2, 0.2)
            ax.set_title(f"{'abc'[j]}{i + 1}  {titles[j]}", loc="left", fontsize=9, color=INK)
            _style(ax)
            if i == nrow - 1:
                ax.set_xlabel("ppm", fontsize=8.5, color=INK)
        bg, fw = cond.split("_fwhm")
        row = f"FWHM {fw} ppm" if single else BG_LABEL.get(bg, label_of[cond])   # single: named in the note
        axs[0].set_ylabel(f"{row}\n× noiseless tCr height", fontsize=8.5, color=INK)
        axs[1].set_ylim(-0.3, 0.3)
        axs[2].set_ylim(-0.10, 0.10)
        if i == 0:
            handles = axs[0].get_legend_handles_labels()
    fig.legend(*handles, loc="upper center", ncol=len(have) + 1, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.995), labelcolor=INK)
    fig.text(0.01, 0.005, f"Mean over {a.draws} noise draws. Fitted metabolites = the sum of the fitter's metabolite "
             "basis components (no spline, MM or lipid).\nMetabolite error + background error + residual = 0 "
             f"(noise mean aside). Gray bands: {METRICS[a.metric][2]}.", fontsize=7.5, color=MUTED, va="bottom")
    fig.subplots_adjust(top=1 - 0.09 * 3 / nrow, bottom=0.09 * 3 / nrow, left=0.07, right=0.985)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"metabolite_fit_fitters{a.suffix}.{ext}", dpi=170)
    print("wrote", out / f"metabolite_fit_fitters{a.suffix}.png")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


if __name__ == "__main__":
    raise SystemExit(main())
