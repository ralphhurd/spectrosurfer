"""ACC bias under three non-metabolite backgrounds at two linewidths (RH, 2026-11-01).

The ideal ACC metabolites (``ideal_acc_metabolites_only_avglw.npy``) under the
non-metabolite part (spline + MM + lipid, i.e. clean - metabolites-only) of

* the ACC truth itself (native);
* the cortical-slab wm75 truth;
* the putamen truth (left BG slab),

each donor rescaled to the ACC tCr as in ``background_swap_put.py`` (noiseless fits of
the metabolites-only spectra, each with its own control). Each composite is broadened
(common T2* Gaussian) to an LCModel FWHM of 0.038 and 0.045 ppm -- the closest
LCModel step, since LCModel reports FWHM in ~0.005 ppm steps -- and fitted at
LCModel S/N 35 with the ACC's real regional control, 100 draws per condition.
Estimate - truth in mM as ``ideal_conditions.py``: truth = the ACC truth's ratios to
tCr x the SVS-anchored tCr; draws scaled by the condition's own noiseless tCr. The
truth (metabolites) is the same in every condition, so any difference between
backgrounds is what the background alone does to the fit.

    uv run python scripts/ideal_ref/background_six_ways.py [--draws 100] [--workers 14]
    uv run python scripts/ideal_ref/background_six_ways.py --from-disk   # no refits
    uv run python scripts/ideal_ref/background_six_ways.py --gauss 3.85 [--from-disk]
    uv run python scripts/ideal_ref/background_six_ways.py --gauss 3.85:25,2.10:50

``--mm-truth lit`` (RH, 2026-11-28): the ACC metabolites over a measured MM spectrum only
(``mm_basis/mm_priors.py``), in ``background_six_ways_MMlit/``.

``--landheer-bg`` (RH, 2026-11-29): the three measured donors, but each background re-extracted
from its averaged data with the Landheer MM prior in the fit (data - fitted metabolites, the
residual kept; ``landheer_backgrounds.py``), in ``background_six_ways_LHbg/``. Unlike
``--mm-truth lit`` it does not hand a Landheer-prior fitter its own basis function.

``--gauss C`` (RH, 2026-11-17): the same ACC metabolites over ONE analytic background, a
25 Hz Gaussian at C ppm peak-matched to the ACC composite (``dkntmn_mm.gaussian_fids``, as
Hurd et al. MRM 2026;95:1896), at the two linewidths; written to
``background_six_ways_G<C>/`` (condition ``g<C>_fwhm<w>``, its unbroadened background FID in
``background_g<C>.npy``). No MM or lipid in the truth, so the fitters' baseline models are
compared on a background that is only smooth.

Writes ~/Desktop/ideal_ref/background_six_ways/acc_background_six_ways.{png,csv} (mM).
``--from-disk`` re-reads every draw's LCModel .tab and writes the ratio-to-tCr
version, ``acc_background_six_ways_ratio.{png,csv}`` (each draw's metabolite / tCr
against the truth's; removes any tCr swing, which scales every mM value), plus
``benchmark_manifest.json`` and ``README.md`` describing the simulated FIDs kept on
disk for an external-fitter benchmark (Osprey-MRSI). Keep this folder.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multicoil"))
import ideal_conditions as ic  # noqa: E402
import ideal_reference as ir  # noqa: E402
from ideal_mc import anchor_tcr_mm  # noqa: E402
from ideal_snr import fit  # noqa: E402
from method_boxplot import COMBOS, ROW1, ROW2  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402

from mrsi_pipeline.lcmodel.tab import parse_tab  # noqa: E402
from mrsi_pipeline.sim.truth import truth_from_coord  # noqa: E402

IDEAL = Path("~/Desktop/ideal_ref").expanduser()
OUT = IDEAL / "background_six_ways"
#: donor -> (directory, file tag, real session whose control fits it, label)
DONORS = {"acc": (IDEAL, "acc", "testcsi36_8", "native ACC background"),
          "wm75": (IDEAL, "wm75", "testcsi35_8", "wm75 background"),
          "put": (IDEAL / "subcort", "put", "testcsi39_6", "putamen background")}
FWHMS = (0.038, 0.045)
SNR = 35
#: hue = background, shade = linewidth (dark = narrow)
COLORS = {"acc": ("#08306B", "#6BAED6"), "wm75": ("#00441B", "#74C476"),
          "put": ("#7F2704", "#FD8D3C")}


#: --gauss: donor key -> unbroadened background FID (replaces clean - metabolites)
GAUSS_BACK: dict[str, np.ndarray] = {}


def use_gauss(spec: str) -> None:
    """Switch the module to an analytic-background set.

    ``spec``: ``C`` (one 25 Hz Gaussian at C ppm) or comma-separated ``C:W`` terms (centre
    ppm, FWHM Hz), e.g. ``3.85:25,2.10:50``. Each Gaussian is peak-matched to the ACC
    composite on its own (``dkntmn_mm.gaussian_fids``) and the terms are summed.
    """
    global OUT, DONORS, COLORS
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mm_basis"))
    import dkntmn_mm
    terms = []
    for t in spec.split(","):
        c, _, w = t.partition(":")
        terms.append((float(c), float(w) if w else 25.0))
    names = []
    for c, w in terms:
        name = f"G{c:.2f}" if w == 25.0 else f"G{c:.2f}w{w:g}"
        if w == 25.0 and name not in dkntmn_mm.GAUSS:
            dkntmn_mm.GAUSS_EXTRA[name] = c
        elif w != 25.0:
            dkntmn_mm.GAUSS_WIDE[name] = (c, w)
        names.append(name)
    if len(terms) == 1 and terms[0][1] == 25.0:            # the original single-line set
        key, folder = f"g{terms[0][0]:.2f}".replace(".", ""), f"G{terms[0][0]:.2f}"
    else:
        key = "".join(f"g{c:.2f}w{w:g}".replace(".", "") for c, w in terms)
        folder = "+".join(f"G{c:.2f}w{w:g}" for c, w in terms)
    label = " + ".join(f"{w:g} Hz Gaussian at {c:.2f} ppm" for c, w in terms)
    OUT = IDEAL / f"background_six_ways_{folder}"
    DONORS = {key: (IDEAL, "acc", "testcsi36_8", label)}
    COLORS = {key: ("#3B1F6B", "#A08BD0")}
    OUT.mkdir(parents=True, exist_ok=True)
    g = dkntmn_mm.gaussian_fids("acc")
    GAUSS_BACK[key] = sum(g[n] for n in names)
    np.save(OUT / f"background_{key}.npy", GAUSS_BACK[key])


def use_mm(prior: str) -> None:
    """Switch the module to a measured-MM truth set (RH, 2026-11-28): the ACC metabolites
    over the measured MM spectrum ``prior`` of ``mm_basis/mm_priors.py`` (``lit`` = Landheer
    2020), least-squares sized to the ACC truth's non-metabolite composite over 0.6-4.0 ppm;
    no spline, no lipid. Written to ``background_six_ways_MM<prior>/`` (condition
    ``mm<prior>_fwhm<w>``). The best case for a fitter given that MM spectrum as its prior."""
    global OUT, DONORS, COLORS
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mm_basis"))
    import mm_priors
    key = f"mm{prior}"
    OUT = IDEAL / f"background_six_ways_MM{prior}"
    DONORS = {key: (IDEAL, "acc", "testcsi36_8", f"measured MM ({mm_priors.PRIORS[prior]})")}
    COLORS = {key: ("#5B3A00", "#D9A441")}
    OUT.mkdir(parents=True, exist_ok=True)
    GAUSS_BACK[key] = mm_priors.data_fid(prior, "acc")
    np.save(OUT / f"background_{key}.npy", GAUSS_BACK[key])


#: --landheer-bg: take each donor's background from ideal_<tag>_landheer_bg_avglw.npy
LANDHEER = False


def use_landheer() -> None:
    global OUT, DONORS, LANDHEER
    LANDHEER = True
    OUT = IDEAL / "background_six_ways_LHbg"
    DONORS = {k: (d, tag, sess, f"{lab} (Landheer-fit extraction)") for k, (d, tag, sess, lab) in DONORS.items()}
    OUT.mkdir(parents=True, exist_ok=True)


def load(donor: str, kind: str) -> np.ndarray:
    d, tag, _, _ = DONORS[donor]
    return np.load(d / f"ideal_{tag}_{kind}_avglw.npy")


def _conc(tab) -> dict[str, float]:
    conc = {c.metabolite: c.concentration for c in tab.concentrations}
    for c, (x, y) in COMBOS.items():
        if c not in conc and x in conc and y in conc:
            conc[c] = conc[x] + conc[y]
    return conc


def from_disk(ylim_mm) -> None:
    """Ratio-to-tCr figure and the benchmark manifest from the fits already on disk."""
    import json

    from mrs_core.lcmodel.raw import read_raw
    tcr_mm = anchor_tcr_mm("testcsi36_8", "acc")
    amp = truth_from_coord(read_coord(IDEAL / "ideal_acc_avg.COORD")).amplitudes
    t_tcr = amp["Cre"] + amp["PCr"]
    truth = {m: amp.get(m, 0.0) / t_tcr for m in ROW1 + ROW2}
    for c, (x, y) in COMBOS.items():
        truth[c] = truth[x] + truth[y]
    out = dict(truth=truth, tcr_mm=tcr_mm, cond={})
    colors, labels, manifest = {}, {}, []
    for d in DONORS:
        for j, target in enumerate(FWHMS):
            sub = OUT / d / f"fwhm{target:.3f}"
            draws = sorted(sub.glob("r[0-9][0-9][0-9].tab"))
            tabs = [parse_tab(t) for t in draws]
            conc = [_conc(t) for t in tabs]
            nl_tab = parse_tab(sub / "noiseless.tab")
            nl = _conc(nl_tab)
            est = {m: np.array([c.get(m, 0.0) / c["Cre+PCr"] for c in conc]) for m in truth}
            key = (d, target)
            out["cond"][key] = dict(
                fwhm=nl_tab.fwhm_ppm, snr=float(np.mean([t.snr for t in tabs])),
                err={m: est[m] - truth[m] for m in truth},
                noiseless={m: nl.get(m, 0.0) / nl["Cre+PCr"] - truth[m] for m in truth})
            colors[key], labels[key] = COLORS[d][j], DONORS[d][3]
            clean, hdr = read_raw(sub / "noiseless.RAW")
            noisy, _ = read_raw(draws[0].with_suffix(".RAW"))
            manifest.append(dict(
                condition=f"{d}_fwhm{target:.3f}", background=DONORS[d][3],
                target_fwhm_ppm=target, lcmodel_fwhm_ppm=nl_tab.fwhm_ppm,
                mean_lcmodel_snr=round(out["cond"][key]["snr"], 1), n_draws=len(draws),
                noise_sigma_per_point=float(np.std(noisy - clean)),   # complex, unit-variance noise x sigma
                noise_seeds=f"ideal_conditions.noise(n, k), k = 0..{len(draws) - 1} "
                            f"(numpy default_rng(SEED*1000 + k), SEED = {ir.SEED})",
                folder=str(sub.relative_to(OUT)), noiseless_fid="noiseless.RAW",
                draw_fids="r000.RAW .. r%03d.RAW" % (len(draws) - 1),
                lcmodel_control="r000.CONTROL (the ACC regional control of testcsi36_8)",
                n_points=int(len(clean))))
    nd = len(next(iter(out["cond"].values()))["err"]["NAA"])
    lim = (ylim_mm[0] / tcr_mm, ylim_mm[1] / tcr_mm)
    title = (f"Ideal ACC regional simulation, ratio to tCr — the same metabolites under the native "
             f"ACC, wm75 and putamen non-metabolite backgrounds, two linewidths, S/N 35; {nd} draws each")
    note = ("As acc_background_six_ways.png, but each draw scored as its own metabolite / tCr ratio "
            "against the truth's ratio, so a shift in the tCr fit no longer scales every value. "
            f"Axis = the mM plot's {ylim_mm[0]:g} to {ylim_mm[1]:g} mM divided by the truth tCr "
            f"({tcr_mm:.2f} mM), so the two plots compare at a glance. Box: IQR; whiskers 2.5–97.5 %.")
    print(ic.figure("acc", out, lim, colors=colors, labels=labels, title=title, note=note,
                    path=OUT / "acc_background_six_ways_ratio.png",
                    ylabel="estimate − truth (ratio to tCr)", unit="ratio to tCr"))
    (OUT / "benchmark_manifest.json").write_text(json.dumps(dict(
        description="Simulated ACC regional spectra for an external-fitter benchmark: the ACC "
                    f"truth's metabolites under {'; '.join(v[3] for v in DONORS.values())} at two "
                    "linewidths, S/N 35, 100 noise draws each (scripts/ideal_ref/background_six_ways.py).",
        truth_coord=str(IDEAL / "ideal_acc_avg.COORD"),
        truth_ratio_to_tcr={m: round(v, 5) for m, v in truth.items()},
        truth_tcr_mM=tcr_mm, basis="slaser_30ms_37c_no_mm_pol_Oct_22.basis (LCModel .basis)",
        acquisition=dict(te_ms=30, sequence="sLASER (GE slaser_cni)", spectral_width_hz=5000.0,
                         n_points=manifest[0]["n_points"], b0_tesla=3.0,
                         center_frequency_mhz=127.765091, format="LCModel .RAW (complex FID)"),
        conditions=manifest), indent=1))
    (OUT / "README.md").write_text(
        "# ACC background six-ways simulation — benchmark data (keep)\n\n"
        "Kept for a benchmark of SpectroSurfer's LCModel fit against Osprey-MRSI "
        "(docs/osprey-mrsi-benchmark-plan.md in the pipeline repo). Each condition folder "
        "(`<background>/fwhm<target>/`) holds the noiseless FID (`noiseless.RAW`), 100 noisy "
        "draws (`r000.RAW` ... `r099.RAW`) and LCModel's fit of each (`.tab`, `.COORD`, `.PS`, "
        "`.CONTROL`); `cal*` are the S/N calibration fits. Truth and settings are in "
        "`benchmark_manifest.json`. Figures: `acc_background_six_ways.png` (mM) and "
        "`_ratio.png` (ratio to tCr). Built by `scripts/ideal_ref/background_six_ways.py`; "
        "the folder name `wm75/fwhm0.045` etc. is the requested width, LCModel's own is in "
        "the manifest (0.043).\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--ylim", type=float, nargs=2, default=(-3.0, 4.0))
    ap.add_argument("--from-disk", action="store_true",
                    help="no refits: ratio-to-tCr figure + benchmark manifest from the saved fits")
    ap.add_argument("--gauss", metavar="SPEC",
                    help="analytic background instead of the three measured ones: C (25 Hz at C ppm) "
                         "or C:W,C:W,... (centre ppm : FWHM Hz), e.g. 3.85:25,2.10:50")
    ap.add_argument("--landheer-bg", action="store_true",
                    help="the three donors' backgrounds re-extracted with the Landheer MM prior (residual kept)")
    ap.add_argument("--mm-truth", metavar="PRIOR", choices=("lit", "pcc", "cso"),
                    help="measured-MM background instead (mm_basis/mm_priors.py; lit = Landheer 2020)")
    a = ap.parse_args()
    if a.gauss is not None:
        use_gauss(a.gauss)
    elif a.mm_truth is not None:
        use_mm(a.mm_truth)
    elif a.landheer_bg:
        use_landheer()
    if a.from_disk:
        from_disk(tuple(a.ylim))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    tmpl = ir.control_text("testcsi36_8", "acc")
    dwell = float(ir.key(tmpl, "DELTAT"))
    tcr_mm = anchor_tcr_mm("testcsi36_8", "acc")
    amp = truth_from_coord(read_coord(IDEAL / "ideal_acc_avg.COORD")).amplitudes
    truth = {m: amp.get(m, 0.0) / (amp["Cre"] + amp["PCr"]) * tcr_mm for m in ROW1 + ROW2}
    for c, (x, y) in COMBOS.items():
        truth[c] = truth[x] + truth[y]
    acc = next(iter(DONORS)) if GAUSS_BACK else "acc"   # the donor whose metabolites are used
    metab = {d: load(d, "metabolites_only") for d in DONORS}
    tcr = {d: fit(metab[d], OUT / f"tcr_{d}", ir.control_text(DONORS[d][2], DONORS[d][1]))[0]["Cre+PCr"]
           for d in DONORS}
    out = dict(truth=truth, tcr_mm=tcr_mm, cond={})
    colors, labels = {}, {}
    for d in DONORS:
        if GAUSS_BACK:
            back = GAUSS_BACK[d]
        else:
            raw_bg = load(d, "landheer_bg") if LANDHEER else load(d, "clean") - metab[d]
            back = raw_bg * tcr["acc"] / tcr[d]
            if LANDHEER:                    # background_residual_figure.truth_parts reads it from here
                np.save(OUT / f"background_{d}.npy", back)
        base = metab[acc] + back
        work = OUT / d
        work.mkdir(exist_ok=True)
        sigma = 1e-3 * np.abs(base[:64]).mean()
        for j, target in enumerate(FWHMS):
            sub = work / f"fwhm{target:.3f}"
            sub.mkdir(exist_ok=True)
            clean, fwhm, g = ic.broaden_to(base, target, tmpl, dwell, sub)
            nl, _ = fit(clean, sub / "noiseless", tmpl)
            scale = tcr_mm / nl["Cre+PCr"]
            sigma, snr = ic.calibrate_sigma(clean, SNR, tmpl, sub, sigma)

            def one(k, clean=clean, sigma=sigma, sub=sub):
                return fit(clean + sigma * ic.noise(len(clean), k), sub / f"r{k:03d}", tmpl)

            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                res = list(pool.map(one, range(a.draws)))
            est = {m: np.array([c.get(m, 0.0) for c, _ in res]) * scale for m in truth}
            key = (d, target)
            out["cond"][key] = dict(
                fwhm=fwhm, snr=float(np.mean([t.snr for _, t in res])),
                err={m: est[m] - truth[m] for m in truth},
                noiseless={m: nl.get(m, 0.0) * scale - truth[m] for m in truth})
            colors[key], labels[key] = COLORS[d][j], DONORS[d][3]
            print(f"{DONORS[d][3]:22s} FWHM target {target:.3f} -> {fwhm:.3f} (Gaussian {g:.1f} Hz), "
                  f"S/N {out['cond'][key]['snr']:.0f}", flush=True)
    nd = a.draws
    title = (f"Ideal ACC regional simulation — the same metabolites under the native ACC, wm75 and "
             f"putamen non-metabolite backgrounds, at two linewidths, S/N {SNR}; {nd} draws each, "
             f"tCr = {tcr_mm:.2f} mM")
    note = ("Metabolites = the ACC truth (LCModel fit of the aligned sum of testcsi26_8, 29_12, 35_8, "
            "36_8, 39_8; default recon); background = each truth's non-metabolite part (spline + MM + "
            "lipid), rescaled to the ACC tCr; wm75 from the same cortical sessions, putamen from the "
            "L-BG slab (testcsi26_6, 28_6, 29_10, 35_6, 39_6). Broadened to LCModel FWHM (its ~0.005 ppm "
            "steps); fitted with the ACC's real regional control. Box: IQR; whiskers 2.5–97.5 %; axis "
            f"fixed at {a.ylim[0]:g} to {a.ylim[1]:g} mM (beyond clipped).")
    print(ic.figure("acc", out, tuple(a.ylim), colors=colors, labels=labels, title=title, note=note,
                    path=OUT / "acc_background_six_ways.png"))


if __name__ == "__main__":
    main()
