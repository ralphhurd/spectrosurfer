"""MRSI 3x3 regions against the single voxels they match, testcsi52 / 53 (RH, 2026-10-24).

Rebuilt from the UNGATED regional tables (every sub-voxel in a region counts;
``mrsi-recon --denom-crlb 999``; testcsi52_4's ``*nogate`` regions, fitted beside
its gated ones). One row per (scan, MRSI region, metabolite): the region's ratio to
tCr, %SD, FWHM, S/N, sub-voxels and quality flag; the matched single voxels' ratios,
%SD, FWHM, S/N and quality flags (space-separated, in voxel order); their mean over
the voxels with %SD < 50 (the 2026-10-13 rule) and FWHM < :data:`FAILED_FWHM` (a
grossly failed fit -- testcsi52 svs9, FWHM 0.215 ppm, Glu 5.5 x tCr at %SD 26 --
would otherwise enter it); and MRSI vs that mean in %.

Pairings (by box position on the MRSI grid; see ``scripts/regional_tables/svs_on_panel_e.py``):

* testcsi52_4  -- MC3x3nogate vs the centre voxels svs5/6/8; svs7nogate (UR3x3 one
  sub-voxel toward the centre: 89 % of the svs7 box in-plane) vs the top-right
  svs7/9;
* testcsi52_11 -- MC3x3 vs svs12, UR3x3 vs svs13 (the "6mmlower" voxels, in fact
  1.28 mm lower);
* testcsi53    -- MC3x3 vs svs7/8/12, UR3x3 vs svs9/11, ``all`` vs the 45 x 50 mm svs6.

    uv run python scripts/regional_tables/compare_3x3_svs.py

Writes ``GUI_output/testcsi5{2,3}_3x3_vs_svs.csv`` (subject-derived: never in git).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

GUI = Path.home() / "Desktop" / "GUI_output"
#: A single-voxel fit this broad is a failed fit, not a noisy one (every other
#: voxel here is <= 0.10 ppm).
FAILED_FWHM = 0.15
METS = ("NAA+NAAG", "GPC+Pch", "Glu", "Glu+Gln", "MYO", "Gly+MYO", "GABA")
PAIRS = {
    "testcsi52": [
        ("testcsi52_4", "MC3x3nogate", ("svs5", "svs6", "svs8"), "centre 13 mm"),
        ("testcsi52_4", "svs7nogate", ("svs7", "svs9"), "top-right 13 mm (UR3x3 shifted 1 col to the centre)"),
        ("testcsi52_11", "MC3x3", ("svs12",), "centre 13 mm, '6mmlower' (1.28 mm lower)"),
        ("testcsi52_11", "UR3x3", ("svs13",), "top-right 13 mm, '6mmlower' (1.28 mm lower)"),
    ],
    "testcsi53": [
        ("testcsi53", "MC3x3", ("svs7", "svs8", "svs12"), "centre 13 mm"),
        ("testcsi53", "UR3x3", ("svs9", "svs11"), "top-right 13 mm"),
        ("testcsi53", "all", ("svs6",), "whole 45 x 50 mm box"),
    ],
}


def fmt(v) -> str:
    return "" if pd.isna(v) else f"{float(v):g}"


def build(study: str) -> pd.DataFrame:
    svs = pd.read_csv(GUI / f"{study}_svs_results.csv").set_index(["structure", "metabolite"])
    rows = []
    for scan, region, voxels, desc in PAIRS[study]:
        t = pd.read_csv(GUI / f"{scan}_regional_results_all.csv")
        t = t[t.structure == region].set_index("metabolite")
        if t.empty:
            raise KeyError(f"{scan} has no region {region}")
        first = t.iloc[0]
        for m in METS:
            if m not in t.index:
                continue
            r = t.loc[m]
            sv = [svs.loc[(v, m)] if (v, m) in svs.index else None for v in voxels]
            ok = [float(s.ratio_af) for s in sv if s is not None and float(s.crlb_af) < 50
                  and float(s.fwhm_af) < FAILED_FWHM]
            mean = float(np.mean(ok)) if ok else np.nan
            rows.append(dict(
                scan=scan, mrsi_region=region, svs=" ".join(voxels), svs_desc=desc, metabolite=m,
                mrsi_ratio_tCr=r.ratio_af, mrsi_crlb=r.crlb_af, mrsi_fwhm=first.fwhm_af,
                mrsi_snr=first.snr_af, mrsi_n_voxels=int(first.n_voxels),
                mrsi_pass=first.quality_pass, mrsi_gate="off (all sub-voxels)",
                svs_ratio_tCr=" ".join(fmt(s.ratio_af) if s is not None else "" for s in sv),
                svs_crlb=" ".join(fmt(s.crlb_af) if s is not None else "" for s in sv),
                svs_fwhm=" ".join(fmt(s.fwhm_af) if s is not None else "" for s in sv),
                svs_snr=" ".join(fmt(s.snr_af) if s is not None else "" for s in sv),
                svs_pass=" ".join(str(s.quality_pass) if s is not None else "" for s in sv),
                svs_mean_ratio_crlb_lt50=round(mean, 3) if ok else np.nan,
                svs_n_in_mean=len(ok),
                mrsi_vs_svs_pct=(f"{100 * (r.ratio_af / mean - 1):+.0f}" if ok and mean else "")))
    return pd.DataFrame(rows)


def main() -> int:
    for study in PAIRS:
        frame = build(study)
        out = GUI / f"{study}_3x3_vs_svs.csv"
        frame.to_csv(out, index=False)
        print(f"wrote {out} ({len(frame)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
