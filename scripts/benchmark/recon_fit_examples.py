"""Example fits for the recon story: one LCModel-style page per arm, ACC, noise draw 1.

The four arms of ``recon_table1_figure.py --recon-story`` (RH 2026-12-07), each on the same
noise draw (sim_cortical series 9, draw 1 = seed SEED0 + 1):

    ss_default           SpectroSurfer recon + LCModel on the regional sum
    abfit_avg_of_fits    spant recon + ABfit per voxel, averaged (spant native)
    abfit_fit_of_avg     spant recon + ABfit on our regional sum (hybrid)
    abfit_fit_of_avg_zf  spant Hamming + zero-fill recon + ABfit on our regional sum (hybrid)

Nothing is approximated. SpectroSurfer's draw is rebuilt from its seed and refitted by
the arm's own chain, and the ACC fit is rerun by LCModel with a COORD file. The ABfit arms
refit the benchmark's own draw-1 NIfTI-MRS files (spant_fit_curves.R). Every fit's ratios
are checked against the benchmark tables before plotting.

spant native has no regional spectrum: it is N voxel fits whose ratios are averaged. Its
page shows the weighted mean of the N fitted curves (data, fit, baseline), its table the
averaged ratios -- what the arm reports -- and the voxel count.

Writes recon_benchmark/draws/recon_fit_examples.pdf (4 pages) and .png (2 x 2 overview).

    uv run --extra imaging python scripts/benchmark/recon_fit_examples.py
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recon_benchmark as rb  # noqa: E402
import recon_benchmark_draws as rbd  # noqa: E402

from mrs_core.lcmodel.runner import default_binary  # noqa: E402

D = rbd.OUT
EX = D / "_examples"
DRAW = 1
SCAN = f"sim_cortical_{rbd.SERIES}_d{DRAW:02d}"
ROI = "acc"
HERE = Path(__file__).resolve().parent


# --- SpectroSurfer: rebuild draw 1, fit it, rerun the ACC fit with a COORD file -------------
def ss_fit() -> Path:
    root = EX / "ss_default"
    coord = root / f"{SCAN}_regions" / f"{SCAN}_{ROI}.COORD"
    if coord.exists():
        return coord
    root.mkdir(parents=True, exist_ok=True)
    rbd.seed_root("ss_default", root, [SCAN])
    k0, sigma, seed, chol, tpl, kw, desc = rbd.noise_free(rbd.SERIES)
    pf = rbd.write_draw(k0, sigma, rbd.SEED0 + DRAW, chol, tpl, kw, desc,
                        EX / "_pfiles" / SCAN / f"P{rbd.SERIES:05d}.7")
    rb.fit_pfile("ss_default", pf, SCAN, root, EX / "ss_default.log")
    shutil.rmtree(pf.parent)
    ctl = (root / f"{SCAN}_regions" / f"{SCAN}_{ROI}.CONTROL").read_text()
    ctl = re.sub(r"^\s*(FILCOO|LCOORD)\s*=.*\n", "", ctl, flags=re.M)
    ctl = ctl.replace("$END", f" FILCOO='{coord}'\n LCOORD=9\n $END", 1)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "CONTROL").write_text(ctl)
        with open(Path(tmp) / "CONTROL") as stdin:
            subprocess.run([str(default_binary())], stdin=stdin, cwd=tmp, check=True,
                           capture_output=True, timeout=600)
    return coord


def read_coord(path: Path) -> pd.DataFrame:
    """LCModel COORD: ppm axis, phased data, fit, background (LCOORD=9 order)."""
    txt = path.read_text()

    def block(header: str, n: int) -> np.ndarray:
        i = txt.index(header)
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?", txt[txt.index("\n", i):])
        return np.array([float(v.replace("D", "E")) for v in nums[:n]])

    n = int(re.search(r"(\d+)\s+points on ppm-axis", txt).group(1))
    return pd.DataFrame({"ppm": block("points on ppm-axis", n),
                         "data": block("phased data points follow", n),
                         "fit": block("points of the fit to the data follow", n),
                         "baseline": block("background values follow", n)})


# --- ABfit: refit the benchmark's draw-1 spectra and keep the curves -------------------------
def abfit_curves(nii: Path, dyns: list[int], tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    stem = EX / tag
    if not Path(f"{stem}_curves.csv").exists():
        EX.mkdir(parents=True, exist_ok=True)
        subprocess.run(["Rscript", str(HERE / "spant_fit_curves.R"), str(nii),
                        ",".join(map(str, dyns)), str(stem)], check=True)
    c = pd.read_csv(f"{stem}_curves.csv")
    c["fit"] = c.fit + c.baseline   # spant's Fit is the metabolite model alone; LCModel's includes the baseline
    return c, pd.read_csv(f"{stem}_restab.csv")


def build() -> dict:
    out = {}
    out["ss_default"] = dict(curves=read_coord(ss_fit()), nvox=None)

    # hybrids: dynamic = the region's position in the index
    for arm, sub in (("abfit_fit_of_avg", "full_spant"), ("abfit_fit_of_avg_zf", "full_spant_zf")):
        idx = json.loads((D / sub / f"{SCAN}_index.json").read_text())
        dyn = idx["reg"].index(ROI) + 1
        c, tab = abfit_curves(D / sub / f"{SCAN}_reg.nii.gz", [dyn], arm)
        ref = pd.read_csv(D / sub / f"{SCAN}_reg_abfit.csv").iloc[dyn - 1]
        assert np.isclose(tab.iloc[0]["tNAA"], ref["tNAA"], rtol=1e-6), (arm, "refit differs")
        out[arm] = dict(curves=c, nvox=None)

    # spant native: the ACC voxels' fits, averaged with our weights
    idx = json.loads((D / "full_spant" / f"{SCAN}_index.json").read_text())
    w = pd.read_csv(D / "spant_default" / f"{SCAN}_regions" / f"{SCAN}_{ROI}_weights.csv")
    w = w[w.included]
    pos = [idx["vox"].index(int(m)) + 1 for m in w.mask_value]
    c, tab = abfit_curves(D / "full_spant" / f"{SCAN}_vox.nii.gz", pos, "abfit_avg_of_fits")
    ref = pd.read_csv(D / "full_spant" / f"{SCAN}_vox_abfit.csv")
    assert np.allclose(tab["tNAA"].to_numpy(), ref["tNAA"].to_numpy()[np.array(pos) - 1], rtol=1e-6)
    grid = np.linspace(0.3, 4.0, 1600)
    wt = dict(zip(pos, w.weight))
    mean = {k: sum(wt[d] * np.interp(grid, g.ppm[::-1], g[k][::-1]) for d, g in c.groupby("dynamic"))
            / sum(wt.values()) for k in ("data", "fit", "baseline")}
    out["abfit_avg_of_fits"] = dict(curves=pd.DataFrame({"ppm": grid, **mean}), nvox=len(pos))
    return out


# --- the page ----------------------------------------------------------------------------------
TITLES = {
    "ss_default": "SpectroSurfer native: recon + LCModel on the regional sum",
    "abfit_avg_of_fits": "spant native: recon + ABfit per voxel, then averaged",
    "abfit_fit_of_avg": "hybrid: spant recon + ABfit on our regional sum",
    "abfit_fit_of_avg_zf": "hybrid: spant Hamming + zero-fill + ABfit on our regional sum",
}
COLOURS = {"ss_default": "#2a78d6", "abfit_avg_of_fits": "#8c564b",
           "abfit_fit_of_avg": "#c98b5e", "abfit_fit_of_avg_zf": "#c98b5e"}
TABLE = [("NAA+NAAG", "tNAA"), ("GPC+Pch", "tCho"), ("Gly+MYO", "Gly+MYO"), ("Glu+Gln", "Glx"),
         ("GSH", "GSH"), ("GABA", "GABA")]


def ratios(arm: str) -> pd.DataFrame:
    s = pd.read_csv(D / "draws_summary.csv")
    for sub in ("full_spant", "full_spant_zf"):
        s = pd.concat([s, pd.read_csv(D / sub / "full_spant_summary.csv")])
    s = s[(s.arm == arm) & (s.structure == ROI)].drop_duplicates("metabolite").set_index("metabolite")
    if arm == "ss_default":
        d = pd.read_csv(D / "draws_long.csv", dtype={"draw": str})
        d = d[(d.arm == arm) & (d.structure == ROI) & (d.draw == f"{DRAW:02d}")].set_index("metabolite")
        val, sd = d.ratio_af, d.reported_sd
    else:
        d = pd.concat([pd.read_csv(D / sub / "full_spant_long.csv") for sub in ("full_spant", "full_spant_zf")])
        d = d[(d.arm == arm) & (d.structure == ROI) & (d.draw == DRAW)].set_index("metabolite")
        val, sd = d.ratio, d.reported_sd
    return pd.DataFrame({"value": val, "sd": sd, "truth": s.truth_ratio, "mean": s.mean_ratio,
                         "esd": s.empirical_sd, "snr": s.snr, "fwhm": s.fwhm})


def page(fig, arm: str, c: pd.DataFrame, nvox, compact: bool = False):
    import matplotlib.gridspec as gs
    c = c[(c.ppm >= 0.3) & (c.ppm <= 4.0)]
    norm = c.fit.max()
    g = gs.GridSpec(2, 2, figure=fig, width_ratios=[3.1, 1] if not compact else [1, 0.001],
                    height_ratios=[1, 5], hspace=0.04, wspace=0.04,
                    left=0.07, right=0.98, top=0.88, bottom=0.1)
    ax_r, ax = fig.add_subplot(g[0, 0]), fig.add_subplot(g[1, 0])
    res = (c.data - c.fit) / norm
    ax_r.plot(c.ppm, res, color="#555", lw=0.6)
    ax_r.axhline(0, color="#bbb", lw=0.5)
    ax.plot(c.ppm, c.data / norm, color="black", lw=0.6, label="data")
    ax.plot(c.ppm, c.fit / norm, color="#d62728", lw=1.0, label="fit")
    ax.plot(c.ppm, c.baseline / norm, color="#2ca02c", lw=0.9, label="baseline")
    lo = min((c.data / norm).min(), (c.baseline / norm).min())
    ax.set_ylim(lo - 0.05, 1.12)
    ax_r.set_ylim(*(np.array([-1, 1]) * max(0.12, np.abs(res).max() * 1.15)))
    for a in (ax, ax_r):
        a.set_xlim(4.0, 0.3)
        a.set_yticks([])
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
    ax_r.set_xticks([])
    ax_r.spines["bottom"].set_visible(False)
    ax_r.text(4.0, ax_r.get_ylim()[1], "residual (same scale)", fontsize=7, color="#555", va="top")
    ax.set_xlabel("Chemical shift (ppm)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)
    sub = f"ACC, sim_cortical series 9, noise draw {DRAW}"
    if nvox:
        sub += f" — weighted mean of the {nvox} ACC voxel fits (no regional spectrum in this arm)"
    fig.suptitle(TITLES[arm], x=0.07, ha="left", fontsize=10.5 if compact else 12,
                 color=COLOURS[arm], fontweight="bold")
    fig.text(0.07, 0.905, sub, fontsize=7.5 if compact else 8.5, color="#555")
    if compact:
        return
    r = ratios(arm)
    at = fig.add_subplot(g[:, 1])
    at.axis("off")
    rows = [["", "draw 1", "±SD", "truth"]]
    for m, name in TABLE:
        if m in r.index:
            x = r.loc[m]
            rows.append([name, f"{x.value:.3f}", f"{x.sd:.3f}", f"{x.truth:.3f}"])
    snr, fwhm = r.snr.iloc[0], r.fwhm.iloc[0]
    tb = at.table(cellText=rows, loc="upper left", cellLoc="right", colLoc="right",
                  bbox=[0, 0.52, 1, 0.42])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    for (i, j), cell in tb.get_celld().items():
        cell.set_edgecolor("none")
        if i == 0:
            cell.set_text_props(fontweight="bold")
        if j == 0:
            cell.set_text_props(ha="left")
            cell._loc = "left"
    at.text(0, 0.97, "Ratio to tCr", fontsize=9, fontweight="bold", transform=at.transAxes)
    at.text(0, 0.47, f"S/N {snr:.0f}, FWHM {fwhm:.3f} ppm\n(over the 50 draws, this arm's own measure)\n\n"
            "±SD: the fitter's reported SD\n(CRLB × ratio). Truth: this arm's\nown target"
            + (" (mean of the per-voxel truths)." if nvox else " (the regional truth)."),
            fontsize=7, color="#555", va="top", transform=at.transAxes)


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    fits = build()
    arms = list(TITLES)
    for arm in arms:   # draw 1 against the arm's mean, so "representative" is checked
        r = ratios(arm)
        z = ((r.value - r["mean"]) / r.esd).reindex([m for m, _ in TABLE])
        print(arm, "draw-1 z vs the 50-draw mean:", " ".join(f"{n} {v:+.1f}" for (_, n), v in zip(TABLE, z)))
    with PdfPages(D / "recon_fit_examples.pdf") as pdf:
        for arm in arms:
            fig = plt.figure(figsize=(11, 6.2))
            page(fig, arm, fits[arm]["curves"], fits[arm]["nvox"])
            pdf.savefig(fig)
            plt.close(fig)
    fig = plt.figure(figsize=(14, 8.5))
    for k, arm in enumerate(arms):
        sf = fig.add_subfigure(fig.add_gridspec(2, 2)[k // 2, k % 2])
        page(sf, arm, fits[arm]["curves"], fits[arm]["nvox"], compact=True)
    fig.savefig(D / "recon_fit_examples.png", dpi=160)
    print("wrote", D / "recon_fit_examples.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
