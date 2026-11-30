"""Score Osprey-MRSI against LCModel on the ACC background six-ways set (RH, 2026-11-02).

Both fitters saw the same simulated draws (``background_six_ways``, exported as
NIfTI-MRS for Osprey). LCModel's per-draw fits are the ``.tab`` files beside the
``.RAW`` draws; Osprey's come from ``scripts/benchmark/osprey_six_ways.m``. Every draw
is scored as its own metabolite / tCr ratio against the truth's ratio
(``benchmark_manifest.json``), so the comparison does not depend on either fitter's
absolute scale.

Osprey's default model differs from ours in two ways that matter here: its own GE
sLASER TE 30 basis (not the basis the truth was built with), and no glycine (its
``mI`` absorbs Gly, so it is compared with our Gly+MYO as well as with MYO).

    uv run python scripts/benchmark/score_six_ways.py \
        --osprey "Osprey default=<dir>/osprey_default/osprey_default_fits.csv" \
        --osprey "Osprey, our basis=<dir>/osprey_ourbasis/osprey_ourbasis_fits.csv"

Each ``--osprey`` is ``label=path`` (a bare path is labelled "Osprey"). Writes
``six_ways_lcmodel_vs_osprey.{csv,png}`` into ``--out`` (default: the set's folder).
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

from mrsi_pipeline.lcmodel.tab import parse_tab  # noqa: E402

#: the six-ways set; SIX_WAYS_SET selects another (e.g. background_six_ways_G3.85)
SET = Path(os.environ.get("SIX_WAYS_SET", "~/Desktop/ideal_ref/background_six_ways")).expanduser()
#: shown metabolite -> (LCModel parts, Osprey parts, truth parts)
SHOW = {
    "tNAA": (("NAA", "NAAG"), ("NAA", "NAAG"), ("NAA", "NAAG")),
    "tCho": (("GPC", "Pch"), ("GPC", "PCh"), ("GPC", "Pch")),
    "Glu": (("Glu",), ("Glu",), ("Glu",)),
    "Gln": (("Gln",), ("Gln",), ("Gln",)),
    "Glx": (("Glu", "Gln"), ("Glu", "Gln"), ("Glu", "Gln")),
    "mI": (("MYO",), ("mI",), ("MYO",)),
    "Gly+mI": (("Gly", "MYO"), ("Gly", "mI"), ("Gly", "MYO")),   # Osprey Gly is 0 when not fitted
    "GABA": (("GABA",), ("GABA",), ("GABA",)),
    "GSH": (("GSH",), ("GSH",), ("GSH",)),
    "PE": (("PE",), ("PE",), ("PE",)),
    "Tau": (("Tau",), ("Tau",), ("Tau",)),
    "Asp": (("ASP",), ("Asp",), ("ASP",)),
    "Asc": (("ASC",), ("Asc",), ("ASC",)),
}
TCR = {"lcmodel": ("Cre", "PCr"), "osprey": ("Cr", "PCr")}
COND_LABEL = {"acc": "native ACC", "wm75": "wm75", "put": "putamen"}
PALETTE = ("#2b6cb0", "#dd6b20", "#2f855a", "#805ad5", "#b5179e", "#008300", "#eda100", "#6c7a89")


def lcmodel_ratios(man: dict) -> pd.DataFrame:
    rows = []
    for c in man["conditions"]:
        folder = SET / c["folder"]
        for k, tab in enumerate([folder / "noiseless.tab"] + sorted(folder.glob("r[0-9][0-9][0-9].tab"))):
            conc = {x.metabolite: x.concentration for x in parse_tab(tab).concentrations}
            tcr = sum(conc.get(p, 0.0) for p in TCR["lcmodel"])
            for name, (parts, _, _) in SHOW.items():
                rows.append(dict(condition=c["condition"], draw=k, metabolite=name,
                                 ratio=sum(conc.get(p, 0.0) for p in parts) / tcr))
    return pd.DataFrame(rows)


def osprey_ratios(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    amp = raw.pivot_table(index=["condition", "draw"], columns="metabolite", values="amplitude")
    rows = []
    for (cond, draw), r in amp.iterrows():
        tcr = sum(r.get(p, 0.0) for p in TCR["osprey"])
        for name, (_, parts, _) in SHOW.items():
            rows.append(dict(condition=cond, draw=int(draw), metabolite=name,
                             ratio=sum(r.get(p, 0.0) for p in parts) / tcr))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--osprey", action="append", required=True,
                    help="label=path of an osprey_six_ways.m output CSV (repeatable)")
    ap.add_argument("--out", type=Path, default=SET)
    a = ap.parse_args()
    runs = []
    for item in a.osprey:
        label, _, path = item.rpartition("=")
        runs.append((label or "Osprey", Path(path).expanduser()))
    man = json.loads((SET / "benchmark_manifest.json").read_text())
    truth = {name: sum(man["truth_ratio_to_tcr"].get(p, 0.0) for p in parts)
             for name, (_, _, parts) in SHOW.items()}
    fitters = ["LCModel"] + [label for label, _ in runs]
    both = pd.concat([lcmodel_ratios(man).assign(fitter="LCModel")]
                     + [osprey_ratios(path).assign(fitter=label) for label, path in runs])
    both["truth"] = both["metabolite"].map(truth)
    both["error"] = both["ratio"] - both["truth"]
    noisy = both[both.draw > 0]
    summ = (noisy.groupby(["fitter", "condition", "metabolite"])
            .agg(n=("error", "size"), truth=("truth", "first"), bias=("error", "mean"),
                 sd=("error", "std")).reset_index())
    nl = both[both.draw == 0].set_index(["fitter", "condition", "metabolite"])["error"]
    summ["noiseless_bias"] = [nl.get((f, c, m), np.nan) for f, c, m in
                              zip(summ.fitter, summ.condition, summ.metabolite)]
    out = a.out / "six_ways_lcmodel_vs_osprey.csv"
    summ.to_csv(out, index=False, float_format="%.4f")

    conds = [c["condition"] for c in man["conditions"]]
    fig, axes = plt.subplots(len(conds), 1, figsize=(15, 2.6 * len(conds)), sharex=True)
    names = list(SHOW)
    for ax, cond in zip(axes, conds):
        ax.axhline(0, color="#343a40", lw=1)
        nf = len(fitters)
        width = 0.8 / nf
        for j, fitter in enumerate(fitters):
            data = [noisy[(noisy.fitter == fitter) & (noisy.condition == cond)
                          & (noisy.metabolite == m)]["error"].to_numpy() for m in names]
            pos = np.arange(len(names)) + (j - (nf - 1) / 2) * width
            bp = ax.boxplot(data, positions=pos, widths=width * 0.9, whis=(2.5, 97.5), patch_artist=True,
                            manage_ticks=False, flierprops=dict(marker=".", markersize=2),
                            medianprops=dict(color="white"))
            for b in bp["boxes"]:
                b.set(facecolor=PALETTE[j], edgecolor=PALETTE[j], alpha=0.85)
            ax.plot(pos, [d.mean() for d in data], "kD", ms=3)
        bg, fw = cond.split("_fwhm")
        fwhm = next(c["lcmodel_fwhm_ppm"] for c in man["conditions"] if c["condition"] == cond)
        ax.set_ylabel("estimate − truth\n(ratio to tCr)", fontsize=8)
        ax.set_title(f"{COND_LABEL.get(bg, bg)} background, FWHM {fwhm:.3f} ppm", fontsize=9, loc="left")
        ax.grid(axis="y", color="#dee2e6", lw=0.6)
        ax.set_ylim(-1.0, 1.0)
    axes[-1].set_xticks(range(len(names)), [f"{m}\n{truth[m]:.2f}" for m in names], fontsize=8)
    h = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[j]) for j in range(len(fitters))]
    fig.legend(h, fitters, ncol=len(fitters), loc="upper center", frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("ACC background six-ways: LCModel vs Osprey-MRSI, same 100 draws per condition, "
                 "S/N 35 (diamond = mean bias; axis ±1.0, beyond clipped)", fontsize=10, y=0.997)
    fig.text(0.01, 0.003, "Truth = the ACC LCModel truth (our basis). LCModel: SpectroSurfer's fit. Osprey: "
             "Osprey-MRSI's gLCM with its default MRSI model procedure and MM/lipid definitions; 'default' "
             "uses its GE sLASER TE 30 basis, 'our basis' ours imported;\n'matched' also uses our fit range, DKNTMN 0.02 "
             "and LCModel's MM/lipid set, and fits Gly. The default procedure fits no glycine (its mI then holds Gly). "
             "x labels: truth ratio to tCr.",
             fontsize=7.5, color="#5c6773", wrap=True)
    fig.tight_layout(rect=(0, 0.015, 1, 0.955))
    png = out.with_suffix(".png")
    fig.savefig(png, dpi=150)
    print("wrote", out, png)
    pd.set_option("display.width", 200)
    print(summ.pivot_table(index=["condition", "metabolite"], columns="fitter",
                           values=["bias", "sd", "noiseless_bias"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
