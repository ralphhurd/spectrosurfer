"""16-color phase/field-map LUT (±219 Hz), matching ImageJ's ``16_colors`` LUT.

These are the exact 16 band colors from the ImageJ ``16_colors.lut`` used to
render the proposal's Figure 2B (black→blues→cyan→green→yellow→orange→red→pink
→white, low→high). Override ``PHASE_LUT_COLORS`` for a different site LUT.
"""

from __future__ import annotations

import numpy as np

#: 16 discrete colors (ImageJ 16_colors band values), most-negative → most-positive Hz.
PHASE_LUT_COLORS = [
    "#000000", "#0101ab", "#0101e0", "#006eff",
    "#01abfe", "#01e0fe", "#01fe01", "#beff00",
    "#ffff00", "#ffe000", "#ff8d00", "#fa5e00",
    "#f50000", "#f50087", "#deb4de", "#ffffff",
]

DEFAULT_RANGE_HZ = 219.0


def phase_cmap_norm(vmin: float = -DEFAULT_RANGE_HZ, vmax: float = DEFAULT_RANGE_HZ,
                    n_colors: int | None = None):
    """Return a discrete ``(ListedColormap, BoundaryNorm)`` for phase in Hz."""
    from matplotlib.colors import BoundaryNorm, ListedColormap

    colors = PHASE_LUT_COLORS if n_colors is None else PHASE_LUT_COLORS[:n_colors]
    cmap = ListedColormap(colors).with_extremes(bad=(0, 0, 0, 0))  # NaN -> transparent
    bounds = np.linspace(vmin, vmax, len(colors) + 1)
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm


def map_hz_to_index(values, vmin: float = -DEFAULT_RANGE_HZ, vmax: float = DEFAULT_RANGE_HZ,
                    n_colors: int = 16) -> np.ndarray:
    """Bin Hz values into ``0..n_colors-1`` LUT indices (clamped to the range)."""
    v = np.asarray(values, float)
    frac = (v - vmin) / (vmax - vmin)
    idx = np.floor(frac * n_colors).astype(int)
    return np.clip(idx, 0, n_colors - 1)
