"""Ideal ACC and wm75 reference spectra, and a simulation of each (RH, 2026-10-14).

From ``~/Desktop/ideal_ref.pptx``:

1. regional spectra from the default recon with per-coil ECC off (RH ran it,
   GUI_output 2026-10-14: Fermi, smooth ZF-ECC, no per-coil ECC, no HSVD);
2. the ACC and wm75 regions of five exemplary sessions (testcsi26_8, 29_12,
   35_8, 36_8, 39_8), aligned and summed as acquired;
3. that high-S/N, high-resolution average fitted by LCModel -> the ground truth
   (metabolites + the matching non-metabolite part: spline + MM + lipid);
4. a simulated single-session spectrum from that truth with white noise at the
   in vivo median regional LCModel S/N (ACC 37, wm75 56), fitted the same way,
   shown beside a real session.

**Alignment.** Each session is matched to the highest-S/N session over
1.8-3.4 ppm: frequency by maximising the magnitude-spectrum overlap, then
zero- and first-order phase by a weighted linear fit of the phase difference.
The simulation is put into a real session's frame the same way, so LCModel has
the same shift and phase to find.

**No added water.** With HSVD off the real regional spectra keep their residual
water; inside the fitted window its tail is part of the averaged fit's spline,
so the truth's composite already carries it and adding water again would count
it twice.

Outputs (subject-derived) go to ~/Desktop/ideal_ref; the two truths are copied
to ~/Desktop/truth/ideal_{acc,wm75}.COORD for mrsi-bias.

**Subcortical set** (``--set subcort``, RH 2026-10-23): the putamen and wm75 regions
of the left basal-ganglia slab of testcsi26_6, 28_6, 29_10, 35_6 and 39_6, averaged
and fitted the same way, into ~/Desktop/ideal_ref/subcort; the truths are copied to
~/Desktop/truth/ideal_put.COORD and ideal_wm75_subslab.COORD (the slab's own white
matter, kept apart from the cortical slab's ideal_wm75).

    uv run python scripts/ideal_ref/ideal_reference.py [--set subcort]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrs_core.lcmodel.plots import ps_to_pdf  # noqa: E402
from mrs_core.lcmodel.raw import read_raw, write_raw  # noqa: E402
from mrs_core.lcmodel.runner import default_binary  # noqa: E402
from mrs_core.lcmodel.tab import parse_tab  # noqa: E402
from mrs_core.lineshape import gaussian_weights, incremental_gaussian  # noqa: E402

from mrsi_pipeline.sim.phantom import _analytic_fid  # noqa: E402
from mrsi_pipeline.sim.truth import truth_from_coord  # noqa: E402

GUI = Path.home() / "Desktop" / "GUI_output"
OUT = Path.home() / "Desktop" / "ideal_ref"
TRUTH = Path.home() / "Desktop" / "truth"
SESSIONS = ("testcsi26_8", "testcsi29_12", "testcsi35_8", "testcsi36_8", "testcsi39_8")
#: The real session shown beside the simulation: nearest the in vivo median S/N.
SHOWN = {"acc": "testcsi36_8", "wm75": "testcsi35_8"}
TARGET_SNR = {"acc": 37, "wm75": 56}
#: Truth file names under TRUTH (default ideal_<region>.COORD).
TRUTH_NAME: dict[str, str] = {}
#: The region sets; ``cortical`` is the module default (other scripts import it).
SETS = {
    "cortical": dict(out=OUT, sessions=SESSIONS, regions=("acc", "wm75"), shown=SHOWN,
                     target_snr=TARGET_SNR, truth_name={},
                     region_name={"acc": "ACC", "wm75": "white matter (wm75)"}),
    # Left BG slab (RH, 2026-10-23); all five reconstructed with the current defaults.
    # Shown / target S/N: the session nearest the in vivo median putamen and slab-wm75
    # regional S/N (subcortical L-slab scans, set_subcort_targets below).
    "subcort": dict(out=OUT / "subcort",
                    sessions=("testcsi26_6", "testcsi28_6", "testcsi29_10", "testcsi35_6",
                              "testcsi39_6"),
                    regions=("put", "wm75"), shown={}, target_snr={},
                    truth_name={"put": "ideal_put.COORD", "wm75": "ideal_wm75_subslab.COORD"},
                    region_name={"put": "putamen (L)", "wm75": "white matter (wm75, L BG slab)"}),
}
#: The truth exists only on the fitted window (4.3-0.1 ppm), and its non-metabolite
#: part is still ~0.2 of the NAA peak at 4.3 ppm (ACC). Rebuilt as an FID, that step
#: rings at both edges (RH, "nyquist error", 2026-10-15): noiseless-fit residual 0.025
#: at 4.3 and 0.054 at 0.1 ppm, against 0.002 for the metabolites alone. Continuing
#: the composite past each edge with a raised-cosine decay to zero over EXTEND_PPM
#: (window values untouched) removes it (0.002 / 0.0003) and brings the wm75
#: noiseless fit back toward its truth (mean |ratio error| 0.031 -> 0.012). Any width
#: >= 0.2 ppm gives the same result; the library's analytic_composite refuses both
#: truths (tail / fit limits), and a taper inside the window did not help.
EXTEND_PPM = 0.4


def extended(ppm: np.ndarray, spectrum: np.ndarray, composite: np.ndarray,
             width: float = EXTEND_PPM) -> tuple[np.ndarray, np.ndarray]:
    """``spectrum`` on ``ppm`` with the composite continued past both edges."""
    d = float(np.median(np.abs(np.diff(ppm))))
    n = max(int(round(width / d)), 1)
    roll = 0.5 * (1 + np.cos(np.pi * np.arange(1, n + 1) / n))
    i_hi, i_lo = int(np.argmax(ppm)), int(np.argmin(ppm))
    hi = ppm[i_hi] + d * np.arange(1, n + 1)
    lo = ppm[i_lo] - d * np.arange(1, n + 1)
    order = np.argsort(ppm)
    P = np.concatenate([lo[::-1], ppm[order], hi])
    S = np.concatenate([(composite[i_lo] * roll)[::-1], spectrum[order], composite[i_hi] * roll])
    return P, S
REGION_NAME = {"acc": "ACC", "wm75": "white matter (wm75)"}
PPM_CENTER = 4.65
ALIGN_PPM = (1.8, 3.4)
SEED = 20261014


# ---- LCModel control text ---------------------------------------------------------

def control_text(scan: str, region: str) -> str:
    return (GUI / f"{scan}_regions" / f"{scan}_{region}.CONTROL").read_text()


def key(text: str, name: str) -> str:
    m = re.search(rf"^\s*{name}\s*=\s*(.+?)\s*$", text, re.M | re.I)
    return m.group(1).strip().strip("'") if m else ""


#: Omitted from the truth fits (RH, 2026-10-16). With no macromolecule basis
#: beyond LCModel's MM09-MM20, the wm75 fit used GSSG's 3.76-3.80 and 2.1-2.6 ppm
#: lines to absorb unmodelled white-matter MM: 0.04-0.06 x tCr in 3 of 5 sessions
#: (%SD 47-77) and 0.10 x tCr (0.86 mM) in the five-session average -- far above
#: physiological brain GSSG. Omitted, the spline and MM terms take that signal and
#: the truth carries none. The simulated fits keep the real control (GSSG in), so
#: any GSSG they report is the fit's own artefact.
TRUTH_OMIT = ("GSSG",)


def edit(text: str, stem: Path, title: str, *, truth: bool) -> str:
    """Point a regional control at ``stem``; for a truth fit drop CHCOMB/FCALIB,
    omit :data:`TRUTH_OMIT`, and write the .COORD, as the 2026-10-13 donor truths."""
    out = []
    for line in text.splitlines():
        k = line.strip().split("=")[0].strip().upper()
        if truth and (k.startswith("CHCOMB") or k in ("NCOMBI", "FCALIB")):
            continue
        if k in ("LCOORD", "FILCOO") or (truth and (k == "NOMIT" or k.startswith("CHOMIT"))):
            continue
        if k == "TITLE":
            line = f" TITLE='{title}'"
        for f, ext in (("FILRAW", "RAW"), ("FILPS", "PS"), ("FILTAB", "tab"), ("FILCSV", "csv")):
            if k == f:
                line = f" {f}='{stem}.{ext}'"
        if k == "$END":
            out += [" LCOORD=9", f" FILCOO='{stem}.COORD'"]
            if truth and TRUTH_OMIT:
                out.append(f" NOMIT={len(TRUTH_OMIT)}")
                out += [f" CHOMIT({i})='{m}'" for i, m in enumerate(TRUTH_OMIT, start=1)]
        out.append(line)
    return "\n".join(out) + "\n"


def run(text: str, stem: Path, *, pdf: bool = True):
    Path(f"{stem}.CONTROL").write_text(text)
    with open(f"{stem}.CONTROL") as fh:
        subprocess.run([str(default_binary())], stdin=fh, cwd=stem.parent,
                       capture_output=True, check=False)
    if pdf:
        ps_to_pdf(f"{stem}.PS", f"{stem}.pdf")
    return parse_tab(f"{stem}.tab")


# ---- alignment --------------------------------------------------------------------

def axes(n: int, dwell: float, hzppm: float):
    freq = np.fft.fftshift(np.fft.fftfreq(n, dwell))
    return np.arange(n) * dwell, freq, PPM_CENTER - freq / hzppm


def spectrum(fid):
    return np.fft.fftshift(np.fft.fft(fid))


def fid_of(spec):
    return np.fft.ifft(np.fft.ifftshift(spec))


def match(x, ref, dwell, hzppm):
    """(df_hz, ph0_rad, ph1_rad_per_ppm) taking ``x`` onto ``ref``."""
    t, _, ppm = axes(len(x), dwell, hzppm)
    win = (ppm > ALIGN_PPM[0]) & (ppm < ALIGN_PPM[1])
    R = spectrum(ref)
    shifts = np.arange(-6.0, 6.0001, 0.02)
    score = [np.sum(np.abs(spectrum(x * np.exp(2j * np.pi * d * t)))[win] * np.abs(R[win]))
             for d in shifts]
    df = float(shifts[int(np.argmax(score))])
    X = spectrum(x * np.exp(2j * np.pi * df * t))
    cross = R[win] * np.conj(X[win])
    theta = np.unwrap(np.angle(cross))
    w = np.abs(cross)
    ph1, ph0 = np.polyfit(ppm[win] - PPM_CENTER, theta, 1, w=w)
    return df, float(ph0), float(ph1)


def apply(x, df, ph0, ph1, dwell, hzppm):
    t, _, ppm = axes(len(x), dwell, hzppm)
    X = spectrum(x * np.exp(2j * np.pi * df * t))
    return fid_of(X * np.exp(1j * (ph0 + ph1 * (ppm - PPM_CENTER))))


# ---- per region -------------------------------------------------------------------

def region(name: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    tmpl = control_text(SHOWN[name], name)
    hzppm, dwell = float(key(tmpl, "HZPPPM")), float(key(tmpl, "DELTAT"))
    fids, tabs = {}, {}
    for s in SESSIONS:
        fids[s], _ = read_raw(GUI / f"{s}_regions" / f"{s}_{name}.RAW")
        tabs[s] = parse_tab(GUI / f"{s}_regions" / f"{s}_{name}.tab")
    ref = max(SESSIONS, key=lambda s: tabs[s].snr)

    # B. align and sum as acquired
    aligned, log = [], {}
    for s in SESSIONS:
        df, p0, p1 = (0.0, 0.0, 0.0) if s == ref else match(fids[s], fids[ref], dwell, hzppm)
        aligned.append(apply(fids[s], df, p0, p1, dwell, hzppm))
        log[s] = dict(df_hz=round(df, 3), ph0_deg=round(np.degrees(p0), 2),
                      ph1_deg_per_ppm=round(np.degrees(p1), 2), snr=tabs[s].snr,
                      fwhm_ppm=tabs[s].fwhm_ppm,
                      amplitude=float(np.abs(fids[s][:8]).mean()))
    avg = np.sum(aligned, axis=0)
    stem = OUT / f"ideal_{name}_avg"
    write_raw(f"{stem}.RAW", avg, stem.name)

    # C. fit the average -> truth
    t_avg = run(edit(tmpl, stem, f"ideal {name}: aligned sum of 5 sessions (truth fit)",
                     truth=True), stem)
    shutil.copy(f"{stem}.COORD", TRUTH / TRUTH_NAME.get(name, f"ideal_{name}.COORD"))

    # The real session refit with a .COORD (into OUT; GUI_output untouched).
    real_stem = OUT / f"real_{SHOWN[name]}_{name}"
    write_raw(f"{real_stem}.RAW", fids[SHOWN[name]], real_stem.name)
    t_real = run(edit(tmpl, real_stem, f"{SHOWN[name]} {name}: REAL", truth=False), real_stem)

    # D. simulate one session from the truth
    truth = truth_from_coord(read_coord(f"{stem}.COORD"))
    P, S = extended(truth.ppm, truth.spectrum(), truth.composite)
    clean = _analytic_fid(S, P, points=len(avg), dwell=dwell, hzppm=hzppm) / len(SESSIONS)
    # The same truth without its non-metabolite part, carried through every step
    # below identically: the bias-free control for the Monte Carlo.
    metab = _analytic_fid(truth.spectrum() - truth.composite, truth.ppm, points=len(avg),
                          dwell=dwell, hzppm=hzppm) / len(SESSIONS)
    # Lineshape: the average is narrower than a single session (better shim
    # sessions dominate); broaden to the shown session's NAA width with the common
    # T2* Gaussian (mrs_core.lineshape), applied to the composite too.
    clean_avglw, metab_avglw = clean.copy(), metab.copy()     # the average's own width
    lw_truth = truth.linewidth_ppm()
    lw_real = truth_from_coord(read_coord(f"{real_stem}.COORD")).linewidth_ppm()
    if lw_real > lw_truth:
        g_hz = incremental_gaussian(lw_truth, lw_real, hzppm=hzppm)
        w = gaussian_weights(len(clean), dwell, gaussian_hz=g_hz)
        clean, metab = clean * w, metab * w
    # Put the simulation at the real session's frequency, from what LCModel
    # reports for each (a data-domain phase match is meaningless here: the real
    # spectra carry the residual water, the truth does not). Phase is left as
    # built: LCModel phases both, so it only changes the reported numbers.
    probe = OUT / f"ideal_{name}_probe"
    write_raw(f"{probe}.RAW", clean, probe.name)
    t_probe = run(edit(tmpl, probe, "probe", truth=False), probe)
    # Amplitude: the real session's tCr under the same control (FCALIB), not the
    # first FID points, which the real data's residual water dominates.
    tcr = lambda t: next(c.concentration for c in t.concentrations  # noqa: E731
                         if c.metabolite == "Cre+PCr")
    gain = tcr(tabs[SHOWN[name]]) / tcr(t_probe)
    clean, metab = clean * gain, metab * gain
    clean_avglw, metab_avglw = clean_avglw * gain, metab_avglw * gain
    write_raw(f"{probe}.RAW", clean, probe.name)
    built = run(edit(tmpl, probe, "probe", truth=False), probe).data_shift_ppm
    df = (built - tabs[SHOWN[name]].data_shift_ppm) * hzppm
    trial = apply(clean, df, 0.0, 0.0, dwell, hzppm)
    write_raw(f"{probe}.RAW", trial, probe.name)
    if abs(run(edit(tmpl, probe, "probe", truth=False), probe).data_shift_ppm
           - tabs[SHOWN[name]].data_shift_ppm) > abs(built - tabs[SHOWN[name]].data_shift_ppm):
        df = -df                                       # the other sign convention
    clean = apply(clean, df, 0.0, 0.0, dwell, hzppm)
    metab = apply(metab, df, 0.0, 0.0, dwell, hzppm)
    np.save(OUT / f"ideal_{name}_clean.npy", clean)
    np.save(OUT / f"ideal_{name}_metabolites_only.npy", metab)
    np.save(OUT / f"ideal_{name}_clean_avglw.npy", apply(clean_avglw, df, 0.0, 0.0, dwell, hzppm))
    np.save(OUT / f"ideal_{name}_metabolites_only_avglw.npy",
            apply(metab_avglw, df, 0.0, 0.0, dwell, hzppm))
    p0 = p1 = 0.0
    rng = np.random.default_rng(SEED + (name == "wm75"))
    unit = (rng.standard_normal(len(clean)) + 1j * rng.standard_normal(len(clean))) / np.sqrt(2)
    sim_stem = OUT / f"ideal_{name}_sim"
    sim_text = edit(tmpl, sim_stem, f"ideal {name}: SIMULATED from the averaged truth", truth=False)
    # Noise from a real session's tail (-2..-0.5 ppm), then calibrated on LCModel's S/N
    # (S/N goes as 1/sigma).
    _, _, ppm = axes(len(clean), dwell, hzppm)
    tail = (ppm > -2.0) & (ppm < -0.5)
    sigma = float(np.std(spectrum(fids[SHOWN[name]])[tail].real)) / np.sqrt(len(clean))
    for _ in range(8):
        write_raw(f"{sim_stem}.RAW", clean + sigma * unit, sim_stem.name)
        t_sim = run(sim_text, sim_stem)
        if abs(t_sim.snr - TARGET_SNR[name]) <= 2:
            break
        sigma *= t_sim.snr / TARGET_SNR[name]
    # Noiseless check: the truth must come back.
    nl_stem = OUT / f"ideal_{name}_noiseless"
    write_raw(f"{nl_stem}.RAW", clean, nl_stem.name)
    t_nl = run(edit(tmpl, nl_stem, f"ideal {name}: noiseless", truth=False), nl_stem)


    info = dict(region=name, reference_session=ref, sessions=log, sigma=sigma,
                naa_fwhm_ppm=dict(truth=lw_truth, real=lw_real),
                target_snr=TARGET_SNR[name], sim_align=dict(df_hz=df, ph0_deg=np.degrees(p0),
                                                            ph1_deg_per_ppm=np.degrees(p1)),
                truth_fit=dict(snr=t_avg.snr, fwhm_ppm=t_avg.fwhm_ppm),
                sim_fit=dict(snr=t_sim.snr, fwhm_ppm=t_sim.fwhm_ppm,
                             shift_ppm=t_sim.data_shift_ppm, ph0=t_sim.phase0_deg,
                             ph1=t_sim.phase1_deg_per_ppm),
                real_fit=dict(snr=t_real.snr, fwhm_ppm=t_real.fwhm_ppm,
                              shift_ppm=t_real.data_shift_ppm, ph0=t_real.phase0_deg,
                              ph1=t_real.phase1_deg_per_ppm))
    Path(f"{stem}.json").write_text(json.dumps(info, indent=1, default=float))
    return dict(info=info, tabs=dict(truth=t_avg, sim=t_sim, real=t_real, noiseless=t_nl),
                stems=dict(sim=sim_stem, real=real_stem, truth=stem, noiseless=nl_stem))


# ---- figure -----------------------------------------------------------------------

TABLE = ("NAA+NAAG", "Cre+PCr", "GPC+Pch", "Glu", "Gln", "MYO", "Gly", "GABA", "GSH")


def figure(name: str, r: dict) -> Path:
    real, sim = (read_coord(f"{r['stems'][k]}.COORD") for k in ("real", "sim"))
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.6, 3, 1.6], hspace=0.08, wspace=0.12)
    top = max(real.data.max(), sim.data.max()) * 1.05
    scale = {"real": 1.0, "sim": 1.0}
    for j, (lab, c, t) in enumerate((("REAL", real, r["tabs"]["real"]),
                                     ("SIMULATED", sim, r["tabs"]["sim"]))):
        k = "real" if j == 0 else "sim"
        s = top / max(c.data.max() * 1.05, 1e-30) if False else scale[k]
        res = fig.add_subplot(gs[0, j])
        res.plot(c.ppm, (c.data - c.fit) * s, color="#212529", lw=0.6)
        res.axhline(0, color="#adb5bd", lw=0.6)
        res.set_xlim(4.3, 0.1)
        res.set_xticks([])
        res.set_ylim(-0.15 * top, 0.15 * top)
        res.set_yticks([])
        res.set_title(f"{lab} — {REGION_NAME[name]}, LCModel S/N {t.snr:.0f}, "
                      f"FWHM {t.fwhm_ppm:.3f} ppm", fontsize=10, loc="left")
        ax = fig.add_subplot(gs[1, j])
        ax.plot(c.ppm, c.data * s, color="#212529", lw=0.7, label="data")
        ax.plot(c.ppm, c.fit * s, color="#C92A2A", lw=1.0, label="fit")
        ax.plot(c.ppm, c.composite() * s, color="#868e96", lw=0.9,
                label="non-metabolite part (spline + MM + lipid)")
        ax.set_xlim(4.3, 0.1)
        ax.set_ylim(-0.05 * top, top)
        ax.set_yticks([])
        ax.set_xlabel("ppm")
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    # stats table
    tab = fig.add_subplot(gs[2, :])
    tab.axis("off")
    rr, ss = (r["tabs"][k].by_metabolite() for k in ("real", "sim"))
    short = {"NAA+NAAG": "tNAA", "Cre+PCr": "tCr", "GPC+Pch": "tCho"}
    rows = [["fit", "shift (ppm)", "ph0 (°)", "ph1 (°/ppm)"]
            + [short.get(m, m) for m in TABLE]]
    for lab, t, d in (("real", r["tabs"]["real"], rr), ("simulated", r["tabs"]["sim"], ss)):
        rows.append([lab, f"{t.data_shift_ppm:.3f}", f"{t.phase0_deg:.0f}",
                     f"{t.phase1_deg_per_ppm:.1f}"]
                    + [f"{d[m].ratio:.3f} ({d[m].pct_sd:.0f}%)" if m in d else "—" for m in TABLE])
    tb = tab.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.4)
    fig.suptitle(f"{REGION_NAME[name]}: real session ({SHOWN[name]}) vs simulation from the "
                 "5-session averaged truth", fontsize=11.5, y=0.995)
    fig.text(0.01, 0.005, "Both fitted by LCModel with the same control (default recon, "
             f"per-coil ECC off, no HSVD). Truth = LCModel fit of the aligned sum of "
             f"{', '.join(SESSIONS)}; simulation = that truth's spectrum + white noise "
             "at the in vivo median regional S/N, scaled to the real session's tCr. Top: residual "
             "(data − fit), same scale. Table: ratio to tCr (LCModel %SD).",
             fontsize=7.5, color="#5c6773", wrap=True, va="bottom")
    path = OUT / f"ideal_{name}_real_vs_sim.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def configure(name: str) -> tuple[str, ...]:
    """Rebind the module's set globals to ``SETS[name]``; returns its regions."""
    global OUT, SESSIONS, SHOWN, TARGET_SNR, TRUTH_NAME, REGION_NAME
    c = SETS[name]
    OUT, SESSIONS, TRUTH_NAME = c["out"], c["sessions"], c["truth_name"]
    SHOWN, TARGET_SNR, REGION_NAME = c["shown"], c["target_snr"], c["region_name"]
    if not SHOWN:
        set_targets(c["regions"])
    return c["regions"]


def set_targets(regions) -> None:
    """Shown session and target S/N from the in vivo median regional S/N of the set's
    acquisition class (subcortical: every L-BG-slab scan with that region, rejected
    studies out), the shown session the set's member nearest that median."""
    import pandas as pd
    rejected = ("testcsi23_", "testcsi38_", "testcsi48_", "testcsi49_", "testcsi50_")  # 49: wrong FOV
    for name in regions:
        snr = {}
        for f in GUI.glob("testcsi*_regional_results.csv"):
            scan = f.name[: -len("_regional_results.csv")]
            if scan.startswith(rejected):
                continue
            t = pd.read_csv(f)
            if not str(t["quality_class"].iloc[0]).startswith("subcortical"):
                continue
            row = t[t.structure == name]
            if len(row):
                snr[scan] = float(row["snr_af"].iloc[0])
        med = float(np.median(list(snr.values())))
        TARGET_SNR[name] = round(med)
        SHOWN[name] = min(SESSIONS, key=lambda s: abs(snr.get(s, 1e9) - med))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=sorted(SETS), default="cortical")
    regions = configure(ap.parse_args().set)
    print("sessions:", SESSIONS, "| shown:", SHOWN, "| target S/N:", TARGET_SNR)
    for name in regions:
        r = region(name)
        i = r["info"]
        print(f"{name}: truth S/N {i['truth_fit']['snr']:.0f} FWHM {i['truth_fit']['fwhm_ppm']:.3f}"
              f" | real S/N {i['real_fit']['snr']:.0f} FWHM {i['real_fit']['fwhm_ppm']:.3f} "
              f"shift {i['real_fit']['shift_ppm']:.3f} ph {i['real_fit']['ph0']:.0f}/"
              f"{i['real_fit']['ph1']:.1f}"
              f" | sim S/N {i['sim_fit']['snr']:.0f} FWHM {i['sim_fit']['fwhm_ppm']:.3f} "
              f"shift {i['sim_fit']['shift_ppm']:.3f} ph {i['sim_fit']['ph0']:.0f}/"
              f"{i['sim_fit']['ph1']:.1f}")
        print("   aligned:", {s: (v["df_hz"], v["ph0_deg"], v["ph1_deg_per_ppm"])
                              for s, v in i["sessions"].items()})
        nl, tr = r["tabs"]["noiseless"].by_metabolite(), r["tabs"]["truth"].by_metabolite()
        print("   noiseless vs truth ratio:", {m: (round(nl[m].ratio, 3), round(tr[m].ratio, 3))
                                               for m in TABLE if m in nl and m in tr})
        print("  ", figure(name, r))


if __name__ == "__main__":
    main()
