"""Panel C, but showing the RESIDUAL WATER: what each sub-voxel's water did.

Panel C plots 0.5-4.3 ppm, which is LCModel's window and deliberately excludes
water. That hides the thing that drives everything else: whether a voxel's
residual water came back positive, inverted, or sitting on its null.

⚠️ Drawn from the recon **without ECC**. ECC rotates each voxel's water to zero
phase by construction, so a post-ECC picture shows every voxel's water upright
whatever it really did -- the diagnostic would erase its own evidence.

    uv run --extra imaging python scripts/residual_water_grid.py \
        <data-dir> --series N [--out FILE]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mrsi_pipeline.io.config import discover_pfile  # noqa: E402
from mrsi_pipeline.lcmodel.study import positions  # noqa: E402
from mrsi_pipeline.recon.recon import reconstruct  # noqa: E402

PPM_LO, PPM_HI = 0.5, 6.5      # wide enough to hold water at 4.7 with its wings
WATER = (4.3, 5.4)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--series", type=int)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    pfile = discover_pfile(a.data_dir, series=a.series)
    if pfile is None:
        raise SystemExit(f"no P-file in {a.data_dir}")
    r = reconstruct(pfile, ecc=None, ecc_zf=None)      # water phase intact
    fids = r.fids()
    n = fids.shape[-1]
    spec = np.fft.fftshift(np.fft.fft(fids, axis=-1), axes=-1)
    hz = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / r.layout.spectral_width))
    ppm = 4.7 - hz / r.hzppm
    keep = (ppm >= PPM_LO) & (ppm <= PPM_HI)
    wband = (ppm >= WATER[0]) & (ppm <= WATER[1])

    grid = r.physical_grid()
    pos = positions(grid)
    ncol = grid.col_max - grid.col_min + 1
    nrow = grid.row_max - grid.row_min + 1

    # One shared scale, set by the water itself: that is what we came to see.
    peak = np.percentile(np.abs(spec[:, wband]), 99)
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.5 * ncol, 1.25 * nrow),
                             sharex=True, layout="constrained")
    axes = np.atleast_2d(axes)
    for i, (col, row) in enumerate(pos):
        ax = axes[row - grid.row_min, col - grid.col_min]
        real = np.real(spec[i][keep])
        w = spec[i][wband].sum()
        amp = np.abs(w) / np.median(np.abs(spec[:, wband].sum(axis=1)))
        ax.plot(ppm[keep], real, lw=0.5, color="k")
        ax.axhline(0, color="0.75", lw=0.4)
        ax.axvspan(WATER[0], WATER[1], color="tab:blue", alpha=0.10)
        ax.set_ylim(-peak * 1.1, peak * 1.1)
        ax.invert_xaxis()
        ax.set_xticks([]) if row != grid.row_max else ax.set_xticks([4.7, 2.0])
        ax.set_yticks([])
        # Label with the water's own amplitude, relative to this grid's median.
        ax.set_title(f"{col},{row}  w={amp:.2f}", fontsize=6,
                     color=("tab:red" if amp < 0.25 else "k"))
    fig.suptitle(
        f"{a.data_dir.name}"
        + (f" series {a.series}" if a.series else "")
        + " — RESIDUAL WATER as acquired (no ECC), real part, shared scale."
        "  Blue band = 4.3-5.4 ppm.  w = water amplitude / grid median;"
        " red when below 0.25 (near the suppression null).", fontsize=9)
    out = a.out or Path.home()/f"Desktop/slides/residual_water_{a.data_dir.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
