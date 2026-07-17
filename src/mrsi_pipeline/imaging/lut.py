"""16-color phase/field-map LUT (±219 Hz), matching the 'images' renderer.

The palette is a 16-step diverging rainbow (black→purple→blue→cyan→green→yellow
→orange→red→pink→white, low→high) approximating the proposal's Figure 2B color
bar. Override ``PHASE_LUT_COLORS`` with exact RGBs if the site LUT is available.
"""

from __future__ import annotations

import numpy as np

#: 16 discrete colors, most-negative → most-positive Hz.
PHASE_LUT_COLORS = [
    "#000000", "#3b0a6b", "#2a2a8c", "#1f4fbf",
    "#1f8fd0", "#26c0c0", "#2fd07a", "#7ad63a",
    "#c9e02a", "#f0d000", "#f0a000", "#e86010",
    "#d62020", "#e05aa0", "#f5a8d8", "#ffffff",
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
