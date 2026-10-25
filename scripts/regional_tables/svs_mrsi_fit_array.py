"""Matched SVS and MRSI fit pages side by side, testcsi52 / 53 (RH, 2026-10-24).

One page per location -- the centre voxel and the top-right (UR3x3) voxel: three
columns (testcsi52_4, testcsi52_11, testcsi53), the single-voxel LCModel fit on top
and the matched MRSI 3x3 region's fit (ungated, as ``compare_3x3_svs.py``) below,
each captioned with S/N, FWHM and the spectral-quality flag.

Where a location has several single voxels, the column shows the best usable one:
the highest S/N, then the narrower line, among those that are not failed fits
(testcsi52 svs9, FWHM 0.215; testcsi53 svs7, S/N 1).

    uv run python scripts/regional_tables/svs_mrsi_fit_array.py [--coil-excluded]

Writes ``~/Desktop/region_tables/svs_vs_mrsi_{centre,UR3x3}_fits.{pdf,png}``.

``--coil-excluded`` (RH, 2026-10-24): the testcsi52 panels come from the runs with
receive channels 1, 2, 5, 14, 17 and 18 left out (``~/Desktop/coil_exclusion_test``:
``svs_drop6`` for the single voxels, ``drop_1_2_5_14_17_18`` for the MRSI, ungated,
where testcsi52_4's regions are plain ``MC3x3`` / ``svs7``); testcsi53 keeps its
all-channel fits (no exclusion defined for it). Output ``*_fits_coilexcl``.
"""
from __future__ import annotations

from pathlib import Path

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

GUI = Path.home() / "Desktop" / "GUI_output"
OUT = Path.home() / "Desktop" / "region_tables"
TEST = Path.home() / "Desktop" / "coil_exclusion_test"
EXCLUDED = "1, 2, 5, 14, 17, 18"
#: location -> [(column title, study, svs voxel, MRSI scan, MRSI region)]
PAGES = {
    "centre": [("testcsi52_4", "testcsi52", "svs8", "testcsi52_4", "MC3x3nogate"),
               ("testcsi52_11 ('6mmlower')", "testcsi52", "svs12", "testcsi52_11", "MC3x3"),
               ("testcsi53 (16x16 AC-PC)", "testcsi53", "svs8", "testcsi53", "MC3x3")],
    "UR3x3": [("testcsi52_4", "testcsi52", "svs7", "testcsi52_4", "svs7nogate"),
              ("testcsi52_11 ('6mmlower')", "testcsi52", "svs13", "testcsi52_11", "UR3x3"),
              ("testcsi53 (16x16 AC-PC)", "testcsi53", "svs11", "testcsi53", "UR3x3")],
}
TITLE = {"centre": "Centre voxel: single-voxel fit (top) vs matched MRSI 3x3 region (bottom)",
         "UR3x3": "Top-right voxel: single-voxel fit (top) vs matched MRSI 3x3 region (bottom)"}


def page(png: Path):
    im = Image.open(png).convert("RGB")
    w, h = im.size
    return im.crop((int(0.04 * w), int(0.09 * h), w, h))


def stats(table: Path, structure: str, mrsi: bool) -> str:
    t = pd.read_csv(table)
    r = t[t.structure == structure].iloc[0]
    n = f", {int(r.n_voxels)} sub-voxels" if mrsi and "n_voxels" in t else ""
    flag = "passes" if str(r.quality_pass) == "True" else "fails"
    return f"S/N {r.snr_af:g}, FWHM {r.fwhm_af:.3f} ppm{n}; {flag} the quality gate"


def sources(study: str, scan: str, region: str, excluded: bool):
    """(svs root, MRSI root, MRSI region, column note) for one column."""
    if excluded and study == "testcsi52":
        return (TEST / "svs_drop6", TEST / "drop_1_2_5_14_17_18",
                region.replace("nogate", ""), f"channels {EXCLUDED} excluded")
    return GUI, GUI, region, ("all channels (no exclusion)" if excluded else "")


def build(location: str, excluded: bool = False) -> list[Path]:
    cols = PAGES[location]
    fig, axs = plt.subplots(2, 3, figsize=(16.5, 9.6))
    for j, (title, study, vox, scan, region) in enumerate(cols):
        sroot, mroot, region, note = sources(study, scan, region, excluded)
        if note:
            title = f"{title}\n{note}"
        for i, (png, table, struct, what) in enumerate((
                (sroot / f"{study}_svs" / f"{study}_{vox}.png", sroot / f"{study}_svs_results.csv", vox,
                 f"SVS {vox}"),
                (mroot / f"{scan}_regions" / f"{scan}_{region}.png",
                 mroot / f"{scan}_regional_results_all.csv", region, f"MRSI {region}"))):
            ax = axs[i, j]
            ax.imshow(page(png))
            ax.set_axis_off()
            ax.set_title(f"{what}\n{stats(table, struct, mrsi=i == 1)}", fontsize=9)
        axs[0, j].annotate(title, xy=(0.5, 1.17), xycoords="axes fraction", ha="center",
                           fontsize=12, fontweight="bold")
    fig.suptitle(TITLE[location] + (" — coil exclusion applied to testcsi52" if excluded else ""),
                 fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_coilexcl" if excluded else ""
    paths = [OUT / f"svs_vs_mrsi_{location}_fits{tag}.{ext}" for ext in ("pdf", "png")]
    for p in paths:
        fig.savefig(p, dpi=200)
    plt.close(fig)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--coil-excluded", action="store_true")
    a = ap.parse_args()
    for location in PAGES:
        print("wrote", *build(location, a.coil_excluded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
