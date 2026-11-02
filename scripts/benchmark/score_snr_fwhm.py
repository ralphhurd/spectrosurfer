"""S/N and FWHM per voxel: LCModel (SpectroSurfer) vs Osprey-MRSI's definitions (RH, 2026-11-02).

Three numbers per voxel, on the same voxels of our NIfTI-MRS grids:

* **LCModel**: the per-voxel fit's ``.tab`` S/N (peak height above the baseline over
  2 x RMS of the residual) and FWHM (of the fitted lineshape, ppm -> Hz);
* **Osprey definition, our spectrum**: ``op_getSNR`` / ``op_getLW`` (NAA) on the
  spectrum as Osprey loads it;
* **Osprey definition, Osprey-processed**: the same after OspreyProcess (its nuisance
  removal, alignment and phasing).

The first two differ only in the definition; the last two only in the processing
(``osprey_qm.m``). Voxels are matched by the first FID point, as in
``score_sim_grids.py``.

    uv run --extra imaging python scripts/benchmark/score_snr_fwhm.py \\
        --grid sim_cortical_8=<nii>:<GUI_output>/sim_cortical_8_fits --qm-dir <dir> ...

Writes ``snr_fwhm_lcmodel_vs_osprey.{csv,png}`` and a summary table in --out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mrsi_pipeline.io.nifti_mrs import read_mrsi  # noqa: E402
from mrsi_pipeline.lcmodel.tab import parse_tab  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_sim_grids import _voxel_map  # noqa: E402


def grid_rows(label: str, nii: Path, fits: Path, qm_dir: Path) -> pd.DataFrame:
    box, _aff, info = read_mrsi(nii)
    c0, r0 = info["geometry"]["first_cell_col_row"]
    mhz = info.get("spectrometer_frequency_mhz") or 127.8
    stem = nii.name.replace(".nii.gz", "")
    qm = pd.read_csv(qm_dir / f"{stem}_osprey_qm.csv")
    vmap = _voxel_map(stem, qm, box, c0, r0)
    scan = fits.name[: -len("_fits")]
    rows = []
    for r in qm.itertuples():
        col, row = vmap[(r.x, r.y)]
        tab = fits / f"{scan}_c{col:02d}_r{row:02d}.tab"
        if not tab.is_file():
            continue
        t = parse_tab(tab)
        rows.append(dict(grid=label, col=col, row=row, lcmodel_snr=t.snr, lcmodel_fwhm_hz=t.fwhm_ppm * mhz,
                         osprey_def_snr=r.snr_raw, osprey_def_fwhm_hz=r.fwhm_raw_hz,
                         osprey_proc_snr=r.snr_proc, osprey_proc_fwhm_hz=r.fwhm_proc_hz))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grid", action="append", required=True, help="label=<box.nii.gz>:<fits dir> (repeatable)")
    ap.add_argument("--qm-dir", type=Path, required=True, help="osprey_qm.m output folder")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    parts = []
    for g in a.grid:
        label, _, rest = g.partition("=")
        nii, _, fits = rest.partition(":")
        parts.append(grid_rows(label, Path(nii).expanduser(), Path(fits).expanduser(), a.qm_dir.expanduser()))
    d = pd.concat(parts)
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out / "snr_fwhm_lcmodel_vs_osprey.csv", index=False, float_format="%.4g")

    def summ(g):
        out = {"n": len(g)}
        for q in ("snr", "fwhm_hz"):
            for k in ("lcmodel", "osprey_def", "osprey_proc"):
                out[f"{k}_{q}_median"] = g[f"{k}_{q}"].median()
            out[f"ratio_def/lcm_{q}"] = (g[f"osprey_def_{q}"] / g[f"lcmodel_{q}"]).median()
            out[f"ratio_proc/def_{q}"] = (g[f"osprey_proc_{q}"] / g[f"osprey_def_{q}"]).median()
            out[f"r_def_vs_lcm_{q}"] = g[[f"lcmodel_{q}", f"osprey_def_{q}"]].corr(method="spearman").iloc[0, 1]
        return pd.Series(out)
    s = d.groupby("grid", sort=False).apply(summ)
    s.to_csv(a.out / "snr_fwhm_summary.csv", float_format="%.3g")
    pd.set_option("display.width", 220)
    print(s.T.round(2).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    cols = {"osprey_def": ("#2b6cb0", "Osprey definition, our spectrum"),
            "osprey_proc": ("#dd6b20", "Osprey definition, Osprey-processed")}
    for ax, q, unit in ((axes[0], "snr", "S/N"), (axes[1], "fwhm_hz", "FWHM (Hz)")):
        for k, (c, lab) in cols.items():
            ax.scatter(d[f"lcmodel_{q}"], d[f"{k}_{q}"], s=8, color=c, alpha=0.6, label=lab, edgecolors="none")
        lim = np.nanpercentile(d[[f"lcmodel_{q}", "osprey_def_" + q, "osprey_proc_" + q]].to_numpy(), [0, 99.5])
        ax.plot(lim, lim, color="#343a40", lw=1)
        ax.plot(lim, 2 * lim, color="#868e96", lw=0.8, ls="--") if q == "snr" else None
        ax.set_xlabel(f"LCModel {unit}")
        ax.set_ylabel(f"Osprey {unit} (NAA)")
        ax.grid(color="#dee2e6", lw=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("S/N per voxel (solid: identity; dashed: 2x)", fontsize=9)
    axes[1].set_title("FWHM per voxel (solid: identity)", fontsize=9)
    fig.suptitle(f"{', '.join(d.grid.unique())}: {len(d)} voxels", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(a.out / "snr_fwhm_lcmodel_vs_osprey.png", dpi=150)
    print("wrote", a.out / "snr_fwhm_lcmodel_vs_osprey.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
