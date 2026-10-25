"""Matched SVS and MRSI fit pages side by side, testcsi52 / 53 (RH, 2026-10-24).

One page per location -- the centre voxel and the top-right (UR3x3) voxel: three
columns (testcsi52_4, testcsi52_11, testcsi53), the single-voxel LCModel fit on top
and the matched MRSI 3x3 region's fit (ungated, as ``compare_3x3_svs.py``) below,
each captioned with S/N, FWHM and the spectral-quality flag.

Where a location has several single voxels, the column shows the best usable one:
the highest S/N, then the narrower line, among those that are not failed fits
(testcsi52 svs9, FWHM 0.215; testcsi53 svs7, S/N 1).

    uv run python scripts/regional_tables/svs_mrsi_fit_array.py

Writes ``~/Desktop/region_tables/svs_vs_mrsi_{centre,UR3x3}_fits.{pdf,png}``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

GUI = Path.home() / "Desktop" / "GUI_output"
OUT = Path.home() / "Desktop" / "region_tables"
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


def build(location: str) -> list[Path]:
    cols = PAGES[location]
    fig, axs = plt.subplots(2, 3, figsize=(16.5, 9.6))
    for j, (title, study, vox, scan, region) in enumerate(cols):
        for i, (png, table, struct, what) in enumerate((
                (GUI / f"{study}_svs" / f"{study}_{vox}.png", GUI / f"{study}_svs_results.csv", vox,
                 f"SVS {vox}"),
                (GUI / f"{scan}_regions" / f"{scan}_{region}.png",
                 GUI / f"{scan}_regional_results_all.csv", region, f"MRSI {region}"))):
            ax = axs[i, j]
            ax.imshow(page(png))
            ax.set_axis_off()
            ax.set_title(f"{what}\n{stats(table, struct, mrsi=i == 1)}", fontsize=9)
        axs[0, j].annotate(title, xy=(0.5, 1.17), xycoords="axes fraction", ha="center",
                           fontsize=12, fontweight="bold")
    fig.suptitle(TITLE[location], fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / f"svs_vs_mrsi_{location}_fits.{ext}" for ext in ("pdf", "png")]
    for p in paths:
        fig.savefig(p, dpi=200)
    plt.close(fig)
    return paths


def main() -> int:
    for location in PAGES:
        print("wrote", *build(location))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
