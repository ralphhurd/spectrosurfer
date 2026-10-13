"""Test-retest estimates with LCModel's reported SD, every metabolite.

One point per volunteer and session (filled circle = session 1, open square =
session 2), with LCModel's reported SD as the error bar, for every basis
metabolite and the sums. Default recon (fermi_pcon) from the test-retest work.

* Cortical (V2-V8; ACC and wm75): estimated mM from the session's SVS tCr
  anchor, exactly as SpectroSurfer's ``conc_mM_est``
  (:func:`mrsi_pipeline.quant.anchor.estimate`: anchor tCr carried to the
  region's GM/WM mix, then each metabolite's T2 factor). testcsi27 has no
  cortical SVS, so V2's first session borrows V2's second-session anchor
  (testcsi34, same volunteer); it is marked.
* Subcortical (V3-V8, right and left slabs; V2 has no first-session subcortical
  MRSI): ratio to tCr, since no subcortical anchor exists.

An estimate LCModel could not define (%SD 999, usually reported as 0) has no SD
of its own; it gets the mean SD of the other metabolites in the same fit and a
dashed bar. Gly+MYO is not an LCModel combination: its value is the sum and its
bar the quadrature sum of the parts' SDs, an upper bound since the two are
anticorrelated.

    uv run --extra imaging python scripts/test_retest/retest_figure.py cortical
    uv run --extra imaging python scripts/test_retest/retest_figure.py subcortical
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

WORK = Path.home() / "Desktop" / "test_retest_work"
GUI_OUTPUT = Path.home() / "Desktop" / "GUI_output"
OUT = Path("reports") / "figures"
CONFIG = "fermi_pcon"

CORTICAL = {
    "V2": ("testcsi27", "testcsi34_9"), "V3": ("testcsi25_14", "testcsi30_8"),
    "V4": ("testcsi26_8", "testcsi35_8"), "V5": ("testcsi28_8", "testcsi39_8"),
    "V6": ("testcsi29_12", "testcsi36_8"), "V7": ("testcsi31_8", "testcsi40_14"),
    "V8": ("testcsi32_13", "testcsi37_11"),
}
#: Cortical sessions with no cortical SVS, and the same volunteer's study to anchor on.
BORROW_ANCHOR = {"testcsi27": "testcsi34"}
SUBCORTICAL = {
    "V3": {"R": ("testcsi25_4", "testcsi30_4"), "L": ("testcsi25_6", "testcsi30_6")},
    "V4": {"R": ("testcsi26_4", "testcsi35_4"), "L": ("testcsi26_6", "testcsi35_6")},
    "V5": {"R": ("testcsi28_4", "testcsi39_4"), "L": ("testcsi28_6", "testcsi39_6")},
    "V6": {"R": ("testcsi29_5", "testcsi36_4"), "L": ("testcsi29_10", "testcsi36_6")},
    "V7": {"R": ("testcsi31_4", "testcsi40_5"), "L": ("testcsi31_6", "testcsi40_7")},
    "V8": {"R": ("testcsi32_4", "testcsi37_4"), "L": ("testcsi32_6", "testcsi37_9")},
}
SUB_REGIONS = ("caud", "put", "pal", "thal", "ins", "nacc")
REGION_NAME = {"acc": "ACC", "wm75": "white matter (wm75)", "caud": "caudate",
               "put": "putamen", "pal": "pallidum", "thal": "thalamus", "ins": "insula",
               "nacc": "nucleus accumbens"}
COLOR = dict(zip(("V2", "V3", "V4", "V5", "V6", "V7", "V8"),
                 ("#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00",
                  "#CC79A7")))
ROW1 = ["NAA", "NAAG", "NAA+NAAG", "Cre", "PCr", "Cre+PCr", "Glu", "Gln", "Glu+Gln",
        "GPC", "Pch", "GPC+Pch", "Gly", "MYO", "Gly+MYO"]
ROW2 = ["ASP", "PE", "GABA", "Glc", "ASC", "Lac", "Tau", "GSH", "SCY", "Ala", "Suc",
        "Crn", "GSSG", "-CrCH2"]
SUMS = {"NAA+NAAG", "Cre+PCr", "GPC+Pch", "Glu+Gln", "Gly+MYO"}
UNDEFINED = 999.0


def _table(scan: str, sub: bool) -> pd.DataFrame:
    root = WORK / ("subcortical" if sub else "") / CONFIG
    return pd.read_csv(root / f"{scan}_regional_results_all.csv")


def values(scan: str, region: str, sub: bool) -> dict[str, tuple[float, float, bool]]:
    """metabolite -> (value, reported SD, SD imputed?) for one region of one scan."""
    frame = _table(scan, sub)
    reg = frame[frame["structure"] == region]
    if reg.empty:
        return {}
    ratio = dict(zip(reg["metabolite"], reg["ratio_af"].astype(float)))
    crlb = dict(zip(reg["metabolite"], reg["crlb_af"].astype(float)))
    if sub:
        val = dict(ratio)
    else:
        from mrsi_pipeline.quant.anchor import estimate, session_anchors, study_of

        study = study_of(scan, GUI_OUTPUT)
        matched, mean = session_anchors(GUI_OUTPUT, BORROW_ANCHOR.get(scan, study), 30.0)
        est = estimate(frame, 30.0, matched, mean)
        est = est[est["structure"] == region]
        val = dict(zip(est["metabolite"], est["conc_mM_est"].astype(float)))
    out, defined_sd = {}, []
    for m in ROW1 + ROW2:
        if m == "Gly+MYO" or m not in val:
            continue
        v, c = val[m], crlb.get(m, UNDEFINED)
        if math.isfinite(v) and v > 0 and c < UNDEFINED:
            out[m] = (v, v * c / 100.0, False)
            if m not in SUMS:
                defined_sd.append(out[m][1])
        else:
            out[m] = (v if math.isfinite(v) else 0.0, math.nan, True)
    fill = sum(defined_sd) / len(defined_sd) if defined_sd else math.nan
    for m, (v, sd, imp) in out.items():
        if imp:
            out[m] = (v, fill, True)
    if "Gly" in out and "MYO" in out:
        (g, sg, ig), (y, sy, iy) = out["Gly"], out["MYO"]
        out["Gly+MYO"] = (g + y, math.hypot(sg, sy), ig and iy)
    return out


def panel(ax, mets, series, ylabel):
    """series: list of (volunteer, session 0/1, {met: (v, sd, imputed)}, flag)."""
    n = len(series)
    for i, m in enumerate(mets):
        if m in SUMS:
            ax.axvspan(i - 0.46, i + 0.46, color="#e7f1ff", zorder=0)
        for j, (vol, ses, vals, flag) in enumerate(series):
            if m not in vals:
                continue
            v, sd, imp = vals[m]
            x = i + (j - (n - 1) / 2) * (0.86 / n)
            c = COLOR[vol]
            eb = ax.errorbar(x, v, yerr=sd, fmt="none", ecolor=c, elinewidth=1.0, capsize=1.5,
                             alpha=0.9, zorder=2)
            if imp:
                eb[2][0].set_linestyle((0, (2, 1.5)))
            ax.plot(x, v, marker="o" if ses == 0 else "s", ms=3.8, zorder=3,
                    color=c, markerfacecolor=c if ses == 0 else "white",
                    markeredgewidth=1.0)
            if flag and ses == 0 and i == 0:
                pass
    ax.axhline(0, color="#adb5bd", lw=0.8, zorder=1)
    ax.set_xticks(range(len(mets)))
    ax.set_xticklabels(mets, fontsize=8.5)
    ax.set_xlim(-0.6, len(mets) - 0.4)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#dee2e6", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def legend(fig, vols, note):
    h = [plt.Line2D([], [], marker="o", ls="", color=COLOR[v], ms=5) for v in vols]
    labels = list(vols)
    h += [plt.Line2D([], [], marker="o", ls="", color="#495057", ms=5),
          plt.Line2D([], [], marker="s", ls="", color="#495057", markerfacecolor="white", ms=5),
          plt.Line2D([0, 1], [0, 0], color="#495057", ls=(0, (2, 1.5)))]
    labels += ["session 1", "session 2", "SD imputed (undefined fit)"]
    fig.legend(h, labels, ncol=len(labels), fontsize=8.5, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 0.965))
    fig.text(0.01, 0.004, note, fontsize=7.5, color="#5c6773", wrap=True, va="bottom")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def cortical() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for region in ("acc", "wm75"):
        series, rows = [], []
        for vol, scans in CORTICAL.items():
            for ses, scan in enumerate(scans):
                vals = values(scan, region, sub=False)
                series.append((vol, ses, vals, scan in BORROW_ANCHOR))
                rows += [dict(volunteer=vol, session=ses + 1, scan=scan, region=region,
                              metabolite=m, conc_mM=round(v, 3), reported_sd_mM=round(sd, 3),
                              sd_imputed=imp, anchor_borrowed=scan in BORROW_ANCHOR)
                         for m, (v, sd, imp) in vals.items()]
        fig, axes = plt.subplots(2, 1, figsize=(15, 8.4))
        for ax, mets in zip(axes, (ROW1, ROW2)):
            panel(ax, mets, series, "estimated concentration (mM)")
        fig.suptitle(f"Test-retest, cortical MRSI {REGION_NAME[region]} — V2–V8, two sessions "
                     "each, default recon; estimates in mM with LCModel's reported SD",
                     fontsize=11, y=0.995)
        legend(fig, list(CORTICAL), (
            "mM from each session's SVS tCr anchor carried to the region's GM/WM mix, then "
            "each metabolite's T2 (SpectroSurfer conc_mM_est). V2 session 1 (testcsi27) has no "
            "cortical SVS and uses V2's session-2 anchor. Undefined fits (%SD 999) take the "
            "mean SD of the fit's other metabolites (dashed). Gly+MYO: sum, SD in quadrature "
            "(an upper bound). Blue: sums."))
        fig.tight_layout(rect=(0, 0.035, 1, 0.94))
        stem = OUT / f"retest_cortical_{region}"
        fig.savefig(f"{stem}.png", dpi=170)
        plt.close(fig)
        write_csv(Path(f"{stem}.csv"), rows)
        print(f"wrote {stem}.png and .csv")


def subcortical() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for region in SUB_REGIONS:
        rows = []
        fig, axes = plt.subplots(4, 1, figsize=(15, 15))
        for k, hemi in enumerate(("R", "L")):
            series = []
            for vol, pairs in SUBCORTICAL.items():
                for ses, scan in enumerate(pairs[hemi]):
                    vals = values(scan, region, sub=True)
                    series.append((vol, ses, vals, False))
                    rows += [dict(volunteer=vol, hemisphere=hemi, session=ses + 1, scan=scan,
                                  region=region, metabolite=m, ratio_tCr=round(v, 4),
                                  reported_sd=round(sd, 4), sd_imputed=imp)
                             for m, (v, sd, imp) in vals.items()]
            for ax, mets in zip(axes[2 * k:2 * k + 2], (ROW1, ROW2)):
                panel(ax, mets, series, "ratio to tCr")
                ax.set_title(f"{'right' if hemi == 'R' else 'left'} {REGION_NAME[region]}",
                             fontsize=9.5, loc="left")
        fig.suptitle(f"Test-retest, subcortical MRSI {REGION_NAME[region]} — V3–V8, two "
                     "sessions each, right and left slabs, default recon; ratio to tCr with "
                     "LCModel's reported SD", fontsize=11, y=0.997)
        legend(fig, list(SUBCORTICAL), (
            "Ratios to Cre+PCr (no subcortical mM anchor). Undefined fits (%SD 999) take the "
            "mean SD of the fit's other metabolites (dashed). Gly+MYO: sum, SD in quadrature "
            "(an upper bound). Blue: sums. A missing point: the region is absent from that "
            "slab."))
        fig.tight_layout(rect=(0, 0.02, 1, 0.965))
        stem = OUT / f"retest_subcortical_{region}"
        fig.savefig(f"{stem}.png", dpi=150)
        plt.close(fig)
        write_csv(Path(f"{stem}.csv"), rows)
        print(f"wrote {stem}.png and .csv")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "cortical"
    {"cortical": cortical, "subcortical": subcortical}[which]()
