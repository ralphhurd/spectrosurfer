"""Render the analysed sub-voxels as a spatial grid of spectra.

A QC display, not a quantitative one: every trace is scaled to its own maximum
so the eye compares **shape** — linewidth, baseline roll, lipid contamination,
phase errors — across the slice. Amplitude is deliberately discarded, which is
what makes it safe here and unsafe anywhere else. Note ``docs/recon-plan.md``
§2.5: normalisation in the MATLAB lives on the display path only and must never
touch the quantitative one, and the same rule applies to this module.

The layout matches the grid as labelled, so a spectrum's position on the page is
its position in the slice.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Default display window (ppm). Metabolites of interest sit inside this.
DEFAULT_PPM_RANGE = (4.3, 0.2)

#: Water reference frequency (ppm) — the carrier in this acquisition.
WATER_PPM = 4.7


def spectrum(fid: np.ndarray, zero_fill: int | None = None) -> np.ndarray:
    """Magnitude-mode spectrum of one FID, DC at the centre."""
    n = zero_fill or fid.shape[-1]
    return np.fft.fftshift(np.fft.fft(fid, n=n, axis=-1), axes=-1)


def ppm_axis(n: int, sw: float, hzppm: float, water_ppm: float = WATER_PPM) -> np.ndarray:
    """Chemical-shift axis for a centred spectrum of ``n`` points."""
    freqs = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / sw))
    return water_ppm - freqs / hzppm


def render_grid(
    fids: np.ndarray,
    n_cols: int,
    n_rows: int,
    out: str | Path,
    *,
    sw: float = 5000.0,
    hzppm: float = 127.765093,
    ppm_range: tuple[float, float] = DEFAULT_PPM_RANGE,
    real_part: bool = True,
    title: str = "",
    labels: list[str] | None = None,
    dpi: int = 130,
) -> Path:
    """Draw ``fids`` (raster order, columns fastest) as an ``n_cols x n_rows`` grid.

    Each panel is independently normalised. ``real_part`` plots the real
    spectrum, which shows phase errors; set it False for magnitude mode, which
    hides them.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(fids) != n_cols * n_rows:
        raise ValueError(
            f"{len(fids)} FIDs does not fill a {n_cols}x{n_rows} grid"
        )

    spectra = spectrum(np.asarray(fids))
    ppm = ppm_axis(spectra.shape[-1], sw, hzppm)
    hi, lo = max(ppm_range), min(ppm_range)
    band = (ppm <= hi) & (ppm >= lo)

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(1.5 * n_cols, 1.15 * n_rows),
        sharex=True, squeeze=False,
    )
    for index in range(len(fids)):
        row, col = divmod(index, n_cols)
        ax = axes[row][col]
        trace = spectra[index][band]
        trace = trace.real if real_part else np.abs(trace)
        peak = np.abs(trace).max()
        ax.plot(ppm[band], trace / (peak if peak else 1.0), lw=0.6, color="k")
        ax.set_xlim(hi, lo)  # ppm decreases left to right, as spectra are read
        ax.set_ylim(-0.45, 1.15)
        ax.set_yticks([])
        ax.tick_params(labelsize=5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        if labels:
            ax.set_title(labels[index], fontsize=5, pad=1)

    for ax in axes[-1]:
        ax.set_xlabel("ppm", fontsize=6)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97 if title else 1))

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out
