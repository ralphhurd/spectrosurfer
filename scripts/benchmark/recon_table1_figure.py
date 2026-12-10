"""Table 1 with the recon as the variable: Glx, GSH and GABA against truth per region and recon arm.

The recon counterpart of ``bias_overview_figure.py`` (the fitter Table 1 figure, RH 2026-12-01):
one panel per metabolite (Glx, GSH, GABA; own y-axis); within it four regions; within each
region one box per recon arm spanning mean +/- SD of its estimate over the noise draws, a tick
at the mean, and the region's truth as a line. Same draws and downstream for every arm
(``recon_benchmark_draws.py``: sim_cortical series 9, 0.029 ppm, S/N x1/2; one LCModel
basis/control, phantom-label segmentation, gates and regional sums).

The SpectroSurfer arms form a ladder, one recon step added at a time: 16x16 with no filter or
ECC, + zero-fill 32, + Fermi, + post-zero-fill ECC (= the default).

Writes ``recon_benchmark/draws/recon_table1.{png,pdf,csv,md}``.

``--full-spant``: the same figure for the full spant pipeline (spant_full_pipeline.py):
spant's recon fitted by LCModel or by ABfit, each on our regional sum (fit of the average) or
per voxel then averaged, with SpectroSurfer's default for reference. Writes
``recon_benchmark/draws/full_spant_table1.*``. Avg-of-fits arms are scored against the
mean of the per-voxel truths (mean of ratios), the others against the regional truth; the
truth line is drawn per box.

``--lcmodel``: the full-spant figure with LCModel as the only fitter -- SpectroSurfer native,
and spant's plain and Hamming + zero-fill recons each on our regional sum and per voxel then
averaged. Writes ``recon_benchmark/draws/full_spant_lcmodel_table1.*``.

    uv run python scripts/benchmark/recon_table1_figure.py [--full-spant | --recon-story | --lcmodel]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = Path.home() / "Desktop" / "ideal_ref" / "recon_benchmark" / "draws"
#: arm, legend label, colour (SpectroSurfer ladder cool, spant warm), short table name
ARMS = [
    ("ss_matched", "SpectroSurfer 16×16, no filter or ECC", "#00b894", "SS 16×16"),
    ("ss_zf32", "  + zero-fill 32", "#4fb3d9", "SS + ZF32"),
    ("ss_fermi_zf32", "  + Fermi", "#7b4fc9", "SS + ZF32 + Fermi"),
    ("ss_default", "  + post-ZF ECC (SpectroSurfer default)", "#257de0", "SS default"),
    ("spant_default", "spant default combine", "#f47230", "spant default"),
    ("spant_gls", "spant GLS combine", "#f2a600", "spant GLS"),
    ("spant_zf", "spant Hamming + zero-fill", "#ee7fac", "spant Hamming+ZF"),
]
#: --full-spant: spant's recon, by fitter and by how the region is formed
FULL_ARMS = [
    ("ss_default", "SpectroSurfer native: recon + LCModel on the regional sum", "#257de0", "SpectroSurfer native"),
    ("abfit_avg_of_fits", "spant native: recon + ABfit per voxel, then averaged", "#ee7fac", "spant native"),
    ("abfit_fit_of_avg", "hybrid: spant recon + ABfit on our regional sum", "#7b4fc9", "spant recon + ABfit, our sum"),
    ("spant_default", "hybrid: spant recon + LCModel on our regional sum", "#f47230", "spant recon + LCModel, our sum"),
    ("lcm_avg_of_fits", "hybrid: spant recon + LCModel per voxel, then averaged", "#f2a600", "spant recon + LCModel per voxel"),
]
#: --recon-story: the two native pipelines and two ABfit hybrids (RH 2026-12-07), colours as the
#: fitter overview (bias_overview_figure.py: SpectroSurfer blue, ABfit brown; hybrids lighter)
STORY_ARMS = [
    ("ss_default", "SpectroSurfer native (recon + LCModel on the regional sum)", "#2a78d6", "SpectroSurfer native"),
    ("abfit_avg_of_fits", "spant native (recon + ABfit per voxel, then averaged)", "#8c564b", "spant native"),
    ("abfit_fit_of_avg", "hybrid: spant recon + ABfit on our regional sum", "#c98b5e", "ABfit hybrid, sum"),
    ("abfit_fit_of_avg_zf", "hybrid: spant Hamming + zero-fill + ABfit on our regional sum", "#e8bf8f",
     "ABfit hybrid, Hamming+ZF sum"),
]
#: --lcmodel: the full-spant figure with LCModel as the only fitter (RH 2026-12-08): the recon
#: and the way the region is formed vary, the fitter does not
LCM_ARMS = [
    ("ss_default", "SpectroSurfer native: recon + LCModel on the regional sum", "#2a78d6", "SpectroSurfer native"),
    ("spant_default", "spant recon + LCModel on our regional sum", "#f47230", "spant recon, our sum"),
    ("lcm_avg_of_fits", "spant recon + LCModel per voxel, then averaged", "#f2a600", "spant recon, per voxel"),
    ("spant_zf", "spant Hamming + zero-fill + LCModel on our regional sum", "#d6407f", "spant Hamming+ZF, our sum"),
    ("lcm_avg_of_fits_zf", "spant Hamming + zero-fill + LCModel per voxel, then averaged", "#f3a3c4",
     "spant Hamming+ZF, per voxel"),
]
#: --ge-tools: GE Orchestra's recon beside ours and spant's, LCModel on our regional sum for
#: every arm (RH 2026-12-08). Orchestra = its Spectro.Mcsi spatial recon + our coil
#: combination (no calibration scan in the protocol); "+ its spectral filter" = what its
#: SpectralTransform does to the FIDs before the product output.
GE_ARMS = [
    ("ss_default", "SpectroSurfer native (default recon)", "#2a78d6", "SpectroSurfer native"),
    ("ss_matched", "SpectroSurfer 16×16, no filter or ECC", "#8cc0f0", "SS 16×16"),
    ("spant_default", "spant recon, 16×16", "#f47230", "spant 16×16"),
    ("spant_zf", "spant Hamming + zero-fill 32", "#d6407f", "spant Hamming+ZF"),
    ("orchestra_default", "GE Orchestra recon, 16×16 (our coil combine)", "#16865a", "Orchestra 16×16"),
    ("orchestra_filter", "  + Orchestra's spectral filter (product path)", "#86d1a6", "Orchestra + filter"),
]
#: --ecc64: ECC at 64 beside the default, with per-coil ECC on as the matched control (RH
#: 2026-12-10). The table adds calibration (reported / empirical SD) per metabolite.
ECC64_ARMS = [
    ("ss_matched", "SpectroSurfer 16×16, no filter or ECC", "#8cc0f0", "SS 16×16"),
    ("ss_default", "SpectroSurfer default (Fermi + ZF32 + smooth ZF-ECC, per-coil ECC off)", "#2a78d6",
     "default"),
    ("ss_default_pcon", "  default + per-coil ECC", "#1b4f8f", "default + per-coil"),
    ("ss_ecc64", "ECC at 64, brick, per-coil ECC", "#e07b10", "ECC64 brick"),
    ("ss_ecc64s", "ECC at 64, smooth, per-coil ECC", "#f2b870", "ECC64 smooth"),
]
REGIONS = [("acc", "ACC"), ("wm75", "White matter\n(wm75)"), ("rmidfront", "R middle\nfrontal"),
           ("supfront", "Superior\nfrontal")]
METS = [("Glu+Gln", "Glx"), ("GSH", "GSH"), ("GABA", "GABA")]
INK, MUTED, GRID = "#212529", "#5c6773", "#e3e6ea"
HALO = [pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full-spant", action="store_true")
    ap.add_argument("--recon-story", action="store_true")
    ap.add_argument("--lcmodel", action="store_true", help="full-spant figure, LCModel fits only")
    ap.add_argument("--ge-tools", action="store_true", help="GE Orchestra vs SpectroSurfer vs spant recon")
    ap.add_argument("--ecc64", action="store_true", help="ECC at 64 vs the default (+ calibration)")
    args = ap.parse_args()
    ge, e64 = args.ge_tools, args.ecc64
    story, lcm = args.recon_story, args.lcmodel
    full = args.full_spant or story or lcm
    s = pd.read_csv(OUT / "draws_summary.csv")
    stem, arm_set = (("recon_tools_table1", GE_ARMS) if ge else ("recon_ecc64_table1", ECC64_ARMS) if e64
                     else ("recon_table1", ARMS))
    if full:
        f = pd.read_csv(OUT / "full_spant" / "full_spant_summary.csv")
        s = pd.concat([s[s.arm == "ss_default"], f[f.arm != "spant_default"], f[f.arm == "spant_default"]])
        s = s.drop_duplicates(["arm", "structure", "metabolite"])
        zf = OUT / "full_spant_zf" / "full_spant_summary.csv"
        if zf.exists():
            s = pd.concat([s, pd.read_csv(zf)]).drop_duplicates(["arm", "structure", "metabolite"])
        stem, arm_set = (("recon_story_table1", STORY_ARMS) if story else
                         ("full_spant_lcmodel_table1", LCM_ARMS) if lcm else ("full_spant_table1", FULL_ARMS))
    arms = [a for a in arm_set if a[0] in set(s.arm)]
    n = int(s[s.arm.isin([a for a, *_ in arms])].n.min())

    fig, axes = plt.subplots(1, len(METS), figsize=(12, 4.8))
    w, gap_a, gap_r = 0.8, 0.18, 0.9
    for ax, (m, name) in zip(axes, METS):
        x, top, bot = 0.0, 0.0, 9.0
        for roi, rlab in REGIONS:
            d = s[(s.structure == roi) & (s.metabolite == m)].set_index("arm")
            gx = x
            for arm, _lab, col, _ in arms:
                r = d.loc[arm]
                est, sd = r.mean_ratio, r.empirical_sd
                top, bot = max(top, est + sd), min(bot, est - sd)
                ax.add_patch(Rectangle((x, est - sd), w, 2 * sd, facecolor=col, edgecolor="white", lw=0.8,
                                       alpha=0.9, zorder=3))
                # truth per box: a heavy black bar with a white halo, wider than the box, and a
                # stalk from it to the mean (white tick), so each box's bias reads as a length
                t = r.truth_ratio
                top, bot = max(top, t), min(bot, t)
                xc = x + w / 2
                ax.plot([xc, xc], [t, est], color=INK, lw=0.9, zorder=4.5, solid_capstyle="butt")
                ax.plot([x - 0.14, x + w + 0.14], [t, t], color=INK, lw=2.4, zorder=6,
                        solid_capstyle="butt", path_effects=HALO)
                ax.plot([x + 0.06, x + w - 0.06], [est, est], color="white", lw=1.6, zorder=5,
                        solid_capstyle="butt")
                x += w + gap_a
            ax.text((gx + x - gap_a) / 2, -0.035, rlab, ha="center", va="top", fontsize=7.5, color=INK,
                    transform=ax.get_xaxis_transform())
            x += gap_r
        ax.set_xlim(-0.6, x - gap_r + 0.5)
        pad = 0.08 * (top - bot)
        ax.set_ylim(max(0.0, bot - pad), top + pad)
        ax.set_xticks([])
        ax.set_title(name, fontsize=10, color=INK, fontweight="bold")
        ax.set_ylabel(f"{name}, ratio to tCr", fontsize=8.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.tick_params(colors=INK, labelsize=8)
    h = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="white") for _, _, c, _ in arms]
    labels = [lab for _, lab, _, _ in arms]
    h += [plt.Line2D([], [], color=INK, lw=2.4, path_effects=HALO),
          (Rectangle((0, 0), 1, 1, facecolor=MUTED, edgecolor="none"),
           plt.Line2D([], [], color="white", lw=1.6))]
    labels += ["truth (that box's own target)" if full else "truth", "mean over the draws (white tick)"]
    fig.legend(h, labels,
               ncol=2 if story else 3 if (full or ge or e64) else 4, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8, labelcolor=INK)
    if ge:
        note = ("\nOrchestra = GE Orchestra MATLAB SDK 3.0.3 Spectro.Mcsi (baseline correction, orient, spatial FFT, no "
                "spatial filter) per channel, then our coil combination: GE's own needs a calibration scan the protocol does "
                "not acquire.\n+ spectral filter = Orchestra's apodization (≈ 4 Hz) applied to the FIDs, as its product "
                "path does before the fit. spant recon = read_mrs + comb_coils; Hamming + zero-fill = apodise_xy + zf_xy.")
    elif e64:
        note = ("\nECC at 64 = zero-fill 16 -> 64, ECC on every fine sub-voxel (its full water phase), Gaussian SRF onto the "
                "32 grid with the Fermi 75/40 PSF, then ECC on the output (recon/overdiscrete.py, --spatial kirchner "
                "--b0-source ecc).\nper-coil = per-coil ECC inside the coil combination (off by default since 2026-10-18).")
    elif lcm:
        note = ("\nspant recon = read_mrs + comb_coils, 16×16; Hamming + zero-fill = apodise_xy + zf_xy to 32×32. Every arm "
                "fitted by the same LCModel basis/control. Per voxel then averaged: each voxel fitted, ratios averaged with "
                "our tissue weights,\nscored against the mean of the per-voxel truths; regional sums against the regional "
                "truth.")
    else:
      note = ("\nspant recon = read_mrs + comb_coils, 16×16" + ("; Hamming + zero-fill = apodise_xy + zf_xy to 32×32" if story else "")
            + ". ABfit with our basis + spant's simulated MM/lipids. spant has no "
            "regional layer: its native route fits each voxel and the user averages;\nhere the average uses our voxels and "
            "tissue weights. Per-voxel arms are scored against the mean of the per-voxel truths, regional sums against the "
            "regional truth." if full else "")
    fig.text(0.01, 0.01, f"sim_cortical series 9 (FWHM 0.029 ppm, S/N ×½; ACC regional S/N ≈ 20–35), {n} noise "
             "draws per arm;\n" + ("every arm on the same basis, phantom-label segmentation and gates. " if full else
             "every arm on the same LCModel basis/control, phantom-label segmentation, gates and regional sums. ")
             + "Box: mean ± SD over the draws; white tick: mean; black bar: truth; stalk: bias (mean − truth)."
             + note,
             fontsize=7, color=MUTED)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.80, bottom=0.24 if (full or ge or e64) else 0.17, wspace=0.28)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200)

    # the table itself
    rows = []
    for roi, rlab in REGIONS:
        for arm, _, _, short in arms:
            d = s[(s.structure == roi) & (s.arm == arm)].set_index("metabolite")
            row = {"Region": rlab.replace("\n", " "), "Recon": short,
                   "S/N": d.snr.iloc[0], "FWHM (ppm)": d.fwhm.iloc[0]}
            for m, name in METS:
                row[f"{name} bias"] = d.loc[m].bias_ratio
                row[f"{name} SD"] = d.loc[m].empirical_sd
                if e64:
                    row[f"{name} cal"] = d.loc[m].calibration
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"{stem}.csv", index=False)
    fmt = t.copy()
    fmt["S/N"] = fmt["S/N"].map("{:.0f}".format)
    fmt["FWHM (ppm)"] = fmt["FWHM (ppm)"].map("{:.3f}".format)
    for c in fmt.columns[4:]:
        fmt[c] = fmt[c].map(("{:+.2f}" if c.endswith("bias") else "{:.2f}" if c.endswith("cal")
                             else "{:.3f}").format)
    md = ["| " + " | ".join(fmt.columns) + " |", "|" + "---|" * len(fmt.columns)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in fmt.itertuples(index=False)]
    (OUT / f"{stem}.md").write_text("\n".join(md) + "\n")
    print(fmt.to_string(index=False))
    print("wrote", OUT / f"{stem}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
