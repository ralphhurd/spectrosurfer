"""Panel C: the analysed sub-voxel spectra as one PNG, on a shared scale.

Figure 2 has panels A (prescription), B (HOS phase) and D (voxel grid over T1).
This is C — the spectral array — and it is the qualitative check none of the
numbers give you: whether the water suppression held across the slab, where the
lipid bleed reaches, which corner of the grid is worth fitting at all. A CRLB
table says a voxel failed; only the spectrum says why.

**Noise-normalised.** Each sub-voxel is divided by *its own* measured noise SD,
so the y axis is in units of noise and a shared scale compares SNR across the
grid directly. That is the point of the panel: with a common arbitrary scale the
centre voxels simply look bigger because they hold more signal, which tells you
nothing you did not already know from the geometry.

Note what this deliberately hides. Noise is **not** uniform across a reconned
grid — Fermi apodisation and post-zerofill ECC both reshape it, which is the
whole subject of :mod:`~mrsi_pipeline.recon.neff` — and dividing each voxel by
its own SD erases that structure. The SD map goes in the caption line for
exactly that reason.

The spectrum shown is the **real part after the recon's own phasing**, i.e. what
LCModel is handed in the ``.RAW`` files, not a re-phased-for-display version. A
panel that looked better than the data LCModel sees would be worse than useless.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..grid.reconcile import GridSpec
from .prewhiten import ppm_axis

#: Display window (ppm). Matches the control file's PPMST/PPMEND, so the panel
#: shows the range that was actually fitted.
DEFAULT_PPM_RANGE = (4.3, 0.1)

#: Ticks worth labelling in a 30 mm wide axis. NAA (2.0), Cre (3.0) and Cho
#: (3.2) are what the eye looks for.
PPM_TICKS = (4, 3, 2, 1)


class MatplotlibMissing(RuntimeError):
    """matplotlib is not installed, so the panel cannot be drawn."""


def spectral_grid(
    fids: np.ndarray,
    *,
    sw: float,
    hzppm: float,
    noise_sd: np.ndarray | None = None,
    ppm_range: tuple[float, float] = DEFAULT_PPM_RANGE,
) -> tuple[np.ndarray, np.ndarray]:
    """Spectra over the display window → ``(ppm, spectra)``.

    ``noise_sd`` is the per-sub-voxel **time-domain** noise SD, as measured by
    :func:`~mrsi_pipeline.recon.neff.spatial_noise`. It is converted to the
    spectral domain here: with numpy's unnormalised FFT, white noise of SD σ per
    point becomes σ·√N per spectral point. Getting that factor wrong would not
    change the picture — it is one constant across the whole grid — but it would
    make the axis label a lie.
    """
    fids = np.asarray(fids)
    if fids.ndim != 2:
        raise ValueError(f"expected (n_voxels, n_points); got {fids.shape}")

    n_points = fids.shape[1]
    spectra = np.fft.fftshift(np.fft.fft(fids, axis=-1), axes=-1)
    ppm = ppm_axis(n_points, sw, hzppm)

    if noise_sd is not None:
        sd = np.asarray(noise_sd, dtype=float)
        if sd.shape != (len(fids),):
            raise ValueError(f"expected {len(fids)} noise SDs; got {sd.shape}")
        # A voxel with no measured noise cannot be put in units of its noise.
        # It becomes NaN — drawn as a blank panel, and excluded from the shared
        # limits — rather than an infinity that would flatten every other panel.
        sd = np.where(sd > 0, sd, np.nan) * np.sqrt(n_points)
        with np.errstate(invalid="ignore", divide="ignore"):
            spectra = spectra / sd[:, None]

    hi, lo = max(ppm_range), min(ppm_range)
    mask = (ppm >= lo) & (ppm <= hi)
    if not mask.any():
        raise ValueError(f"{ppm_range} ppm is outside the sampled range")
    return ppm[mask], spectra[:, mask].real


def render_spectral_grid(
    fids: np.ndarray,
    grid: GridSpec,
    out: str | Path,
    *,
    sw: float,
    hzppm: float,
    noise_sd: np.ndarray | None = None,
    title: str = "",
    ppm_range: tuple[float, float] = DEFAULT_PPM_RANGE,
    dpi: int = 150,
) -> Path:
    """Draw one panel per sub-voxel, laid out as the grid sits. Returns the path.

    ``fids`` must be in the raster order :meth:`ReconResult.fids` returns —
    columns the inner loop — so panel (col, row) really is that sub-voxel. A
    transposed panel here would be read as an anatomical finding.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # keep a run that has done the expensive part
        raise MatplotlibMissing(
            "matplotlib not installed — install the imaging extra "
            "(uv sync --extra imaging). The fits themselves are unaffected."
        ) from exc

    fids = np.asarray(fids)
    if len(fids) != grid.n_subvoxels:
        raise ValueError(
            f"{len(fids)} FIDs but the grid holds {grid.n_subvoxels} "
            f"({grid.n_cols}x{grid.n_rows}); refusing to guess the pairing"
        )

    ppm, spectra = spectral_grid(fids, sw=sw, hzppm=hzppm, noise_sd=noise_sd,
                                 ppm_range=ppm_range)
    finite = spectra[np.isfinite(spectra).all(axis=1)]
    lo, hi = (float(np.min(finite)), float(np.max(finite))) if len(finite) else (-1.0, 1.0)
    pad = 0.05 * (hi - lo or 1.0)

    fig, axes = plt.subplots(
        grid.n_rows, grid.n_cols, squeeze=False,
        figsize=(1.55 * grid.n_cols, 1.15 * grid.n_rows),
    )
    for index, (col, row) in enumerate(_positions(grid)):
        ax = axes[row - grid.row_min][col - grid.col_min]
        ax.plot(ppm, spectra[index], color="black", linewidth=0.5)
        ax.set_title(f"{col},{row}", fontsize=6, pad=3)
        ax.set_xlim(max(ppm), min(ppm))  # ppm runs right to left, as spectra do
        ax.set_ylim(lo - pad, hi + pad)
        # No y axis: the scale is shared and stated in the caption, and 81 sets
        # of tick labels would leave no room for the spectra.
        ax.set_yticks([])
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.set_xticks(PPM_TICKS)
        if row == grid.row_max:
            ax.set_xticklabels([str(t) for t in PPM_TICKS], fontsize=5)
            ax.set_xlabel("ppm", fontsize=5, labelpad=1)
        else:
            ax.set_xticklabels([])
        ax.tick_params(axis="x", length=2, width=0.4, pad=1)
        ax.spines["bottom"].set_linewidth(0.4)

    scale = "noise-normalised" if noise_sd is not None else "arbitrary units"
    fig.suptitle(f"{title} — {scale}, shared scale".strip(" —"), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def _positions(grid: GridSpec) -> list[tuple[int, int]]:
    """Raster order — columns the inner loop, matching ``ReconResult.fids``."""
    return [
        (col, row)
        for row in range(grid.row_min, grid.row_max + 1)
        for col in range(grid.col_min, grid.col_max + 1)
    ]
