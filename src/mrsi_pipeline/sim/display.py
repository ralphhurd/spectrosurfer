"""A noise-normalised SNR x linewidth grid of the phantom, for visual QC.

Before arm 1 produces numbers, the simulated spectra have to *look* like the
data they stand for. This renders the phantom across the two axes arm 1 will
cross, in the same convention as the recon's panel C: each cell divided by **its
own** measured noise SD, so the y axis is in units of noise and one shared scale
compares SNR directly across the grid.

The noiseless ground truth is drawn under every cell, so what is visible is the
*departure from the input* rather than the spectrum alone — the same reading as
the input-versus-truth comparison, laid out over the conditions.

Rows are linewidth and columns are SNR. **They are not independent**: noise is
one k-space sigma per column, held across the row, so a broader line spreads the
same signal energy over more points and its peak falls. The measured S/N in each
cell's corner therefore drops along a row, which is what the scanner does. Arm 1
crosses them anyway, because only a crossing separates the two mechanisms; the
physically reachable locus is one diagonal through this grid.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..recon.ecc import ECCSettings
from ..recon.fermi import (DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                           sage_parameters)
from ..recon.spectra import DEFAULT_PPM_RANGE, PPM_TICKS
from .lineshape import VOIGT_TARGETS_PPM
from .phantom import DEFAULT_TAPER_PPM, LOCALISATION_PPM, build_phantom, _phase_encode_noise
from .truth import GroundTruth

#: Water level for the rendered phantom, as a multiple of the tallest metabolite
#: peak. Mid-window (8-60x) and matching testcsi53's measured 11-26x.
DISPLAY_WATER_RATIO = 16.0

#: k-space noise sigma per column, as a fraction of the clean k-space maximum.
#: Chosen so the narrowest row lands near S/N 30 / 15 / 8 / 4 / 2 — RH's stated
#: 2-15 range plus one high anchor to read the low-SNR rows against. S/N is
#: inversely proportional to sigma, so these rescale trivially.
DEFAULT_SIGMAS = (9e-4, 1.8e-3, 3.4e-3, 6.8e-3, 1.4e-2)


def _noise_sd(spectrum: np.ndarray, ppm: np.ndarray) -> float:
    """Noise SD from a signal-free stretch, the way LCModel's S/N does it."""
    tail = spectrum[(ppm > -2.0) & (ppm < -0.5)]
    return float(tail.std()) if tail.size > 8 else float(spectrum.std())


def phantom_grid(
    truth: GroundTruth,
    *,
    points: int,
    dwell: float,
    hzppm: float,
    basis=None,
    linewidths: tuple[float, ...] = VOIGT_TARGETS_PPM,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    matrix: tuple[int, int] = (16, 16),
    fov_mm: tuple[float, float] = (160.0, 160.0),
    box_mm: tuple[float, float] = (45.0, 50.0),
    fermi: bool = True,
    ecc: bool = True,
    seed: int = 0,
    taper_ppm: float = DEFAULT_TAPER_PPM,
) -> dict:
    """Reconstruct one phantom per (linewidth, sigma) and return display data.

    ``sigmas`` are fractions of the clean k-space maximum, so one column is one
    noise level and the S/N that results is a measured consequence.
    """
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                                 matrix[0])
    common = dict(matrix=matrix, fov_mm=fov_mm, box_mm=box_mm, points=points,
                  taper_ppm=taper_ppm,
                  dwell=dwell, hzppm=hzppm, metabolite_ppm=LOCALISATION_PPM,
                  basis=basis)
    freqs = np.fft.fftshift(np.fft.fftfreq(points, dwell))
    ppm = 4.7 - freqs / hzppm
    centre = matrix[0]  # centre of the 2x zero-filled grid

    cells: dict[tuple[int, int], dict] = {}
    truths: dict[int, np.ndarray] = {}
    for row, width in enumerate(linewidths):
        dry = build_phantom(truth, target_ppm=width, water_amplitude=0.0,
                            **common)
        per_unit = 1e6 / build_phantom(
            truth, target_ppm=width, water_amplitude=1e6,
            **common).meta["water_ratio"]
        wet = build_phantom(truth, target_ppm=width,
                            water_amplitude=DISPLAY_WATER_RATIO * per_unit,
                            **common)
        reference = np.abs(dry.kspace).max()

        recon_kw = dict(fermi=fermi, fermi_cutoff=cutoff, fermi_kt=kt)
        if ecc:
            recon_kw["ecc_zf"] = ECCSettings(extrapolation="linear")
        clean = wet.reconstruct(2 * matrix[0], **recon_kw)[centre, centre]
        truths[row] = np.fft.fftshift(np.fft.fft(clean)).real

        for col, fraction in enumerate(sigmas):
            noisy = replace(wet, kspace=wet.kspace + _phase_encode_noise(
                wet.kspace.shape, reference * fraction, seed + col))
            fid = noisy.reconstruct(2 * matrix[0], **recon_kw)[centre, centre]
            spectrum = np.fft.fftshift(np.fft.fft(fid)).real
            sd = _noise_sd(spectrum, ppm)
            cells[(row, col)] = {"spectrum": spectrum / sd, "noise_sd": sd}
    return {"ppm": ppm, "cells": cells, "truths": truths,
            "linewidths": linewidths, "sigmas": sigmas}


def render_phantom_grid(data: dict, path: str | Path, *, title: str = "",
                        ppm_range: tuple[float, float] = DEFAULT_PPM_RANGE
                        ) -> Path:
    """Draw the grid: rows = linewidth, columns = noise level."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ppm = data["ppm"]
    hi, lo = max(ppm_range), min(ppm_range)
    window = (ppm <= hi) & (ppm >= lo)
    rows, cols = len(data["linewidths"]), len(data["sigmas"])

    fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 1.5 * rows),
                             squeeze=False, sharex=True)
    # One y scale **per column**. Noise is fixed down a column, so that is the
    # comparison carrying the physics: the line broadens and its peak falls,
    # which is the SNR-vs-linewidth coupling itself. A single scale for the whole
    # figure would be defensible but leaves the low-SNR columns too small to
    # inspect, and the across-column comparison is already in the printed S/N.
    tops = {col: max(data["cells"][(r, col)]["spectrum"][window].max()
                     for r in range(rows)) for col in range(cols)}
    for (row, col), cell in data["cells"].items():
        ax = axes[row][col]
        scale = cell["noise_sd"]
        reference = data["truths"][row][window] / scale
        ax.plot(ppm[window], reference, lw=0.9, color="tab:red", alpha=0.75,
                zorder=3)
        ax.plot(ppm[window], cell["spectrum"][window], lw=0.6, color="0.15",
                zorder=2)
        ax.set_xlim(hi, lo)
        ax.set_ylim(-0.15 * tops[col], 1.08 * tops[col])
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        peak = cell["spectrum"][window].max()
        ax.text(0.97, 0.84, f"S/N {peak:.0f}", transform=ax.transAxes,
                ha="right", fontsize=7, color="tab:blue")
        if col == 0:
            ax.set_ylabel(f"{data['linewidths'][row]:.02f} ppm", fontsize=7)
        if row == 0:
            # Columns are labelled by the S/N of the *narrowest* row, since
            # that is the column's nominal condition; S/N falls down the column
            # because the same signal energy spreads over a wider line.
            top_row = data["cells"][(0, col)]["spectrum"][window].max()
            ax.set_title(f"S/N ~{top_row:.0f}", fontsize=8)
        if row == rows - 1:
            ax.set_xticks(PPM_TICKS)
            ax.set_xticklabels([str(t) for t in PPM_TICKS], fontsize=6)
            ax.set_xlabel("ppm", fontsize=7)

    fig.suptitle(
        (title or "Phantom: linewidth x noise, noise-normalised")
        + "   —   red = noiseless input, black = simulated"
        + "   ·   y in units of that cell's noise, scaled per column",
        fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = Path(path)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
