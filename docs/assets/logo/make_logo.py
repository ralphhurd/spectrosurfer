"""Render the SpectroSurfer logo (SVG + PNG) and a square icon.

No subject data (CLAUDE.md hard rule):
  * the brain is the public MNI152 ICBM 2009c template (TemplateFlow
    tpl-MNI152NLin2009cAsym, 1 mm), segmented with FastSurfer; one axial slice
    through the ACC is stored as mni152_slice.npz (licence: MNI_LICENSE.txt).
    Colours: ACC bright teal, superior frontal teal, other cortex purple, basal
    ganglia mauve; then the MRSI PRESS box and 15x11 sub-voxel grid over the ACC;
  * the spectrum is a sum of Lorentzian lines at real metabolite shifts (NAA,
    tCr, tCho, mI, Glx, MM), drawn LCModel-style: red fit over noisy data, the
    smooth baseline in grey, dashed ppm grid.
Text is converted to outlines (Roboto, Apache-2.0), so the SVG renders the same
everywhere. Deterministic (fixed seed).

    python docs/assets/logo/make_logo.py      # writes spectrosurfer_logo.{svg,png}, spectrosurfer_icon.{svg,png}
    python docs/assets/logo/make_logo.py --extract <fastsurfer_subject_dir> [z]   # re-cut the slice
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
plt.rcParams["svg.fonttype"] = "path"          # text as outlines
FONT = "/Library/Fonts/Roboto-Bold.ttf"
INK = "#1d2330"
RED = "#d7191c"
TEAL = "#1fa37f"
PURPLE = "#6a5aa3"
BROWN = "#8a4a32"
YELLOW = "#f2c500"
CYAN = "#39d0e0"
BLUE = "#2a78d6"
RNG = np.random.default_rng(7)


# --- synthetic spectrum -----------------------------------------------------------

LINES = [  # (ppm, height, FWHM ppm) -- in-vivo-like widths at 3 T
    (3.92, 0.26, 0.045), (3.76, 0.24, 0.060), (3.62, 0.24, 0.040), (3.53, 0.40, 0.040),
    (3.35, 0.09, 0.040), (3.21, 0.60, 0.034), (3.03, 0.66, 0.034), (2.91, 0.07, 0.05),
    (2.68, 0.07, 0.05), (2.50, 0.08, 0.05), (2.35, 0.20, 0.045), (2.25, 0.11, 0.045),
    (2.13, 0.22, 0.050), (2.05, 0.22, 0.035), (2.01, 1.00, 0.030), (1.42, 0.05, 0.06),
    (1.31, 0.06, 0.06), (0.92, 0.15, 0.10),
]


def spectrum(ppm):
    fit = np.zeros_like(ppm)
    for c, h, w in LINES:
        fit += h / (1 + ((ppm - c) / (w / 2)) ** 2)
    base = (0.05 + 0.07 * np.exp(-((ppm - 3.85) / 0.35) ** 2)
            + 0.06 * np.exp(-((ppm - 2.25) / 0.45) ** 2)) * np.clip((ppm - 0.2) / 0.6, 0, 1)
    fit += base
    data = fit + RNG.normal(0, 0.012, ppm.shape)
    return data, fit, base


def draw_spectrum(ax):
    ppm = np.linspace(4.2, 0.2, 1600)
    data, fit, base = spectrum(ppm)
    for i, x in enumerate(np.arange(4.2, 0.19, -0.2)):
        ax.axvline(x, color="#9aa0a6", lw=0.5, ls="-" if i % 2 == 0 else (0, (3, 3)), zorder=0)
    ax.plot(ppm, base, color="#7a7f86", lw=0.9, zorder=1)
    ax.plot(ppm, data, color="#222", lw=0.5, zorder=2)
    ax.plot(ppm, fit, color=RED, lw=2.4, zorder=3, solid_capstyle="round")
    ax.set_xlim(4.2, 0.2)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("white")
    for s in ax.spines.values():
        s.set_color("#3a3f47"); s.set_linewidth(1.2)


# --- synthetic brain --------------------------------------------------------------

SLICE = HERE / "mni152_slice.npz"
ACC_IDS = (1002, 2002, 1026, 2026)
SUPFRONT_IDS = (1028, 2028)
BASAL_IDS = (11, 50, 12, 51, 13, 52)


def extract_slice(seg_dir: Path, z: int = 103) -> None:
    """One-off: save the axial slice of the FastSurfer-segmented MNI152 template.

    ``seg_dir`` holds ``mri/orig.mgz`` and ``mri/aparc.DKTatlas+aseg.deep.mgz``
    from segmenting tpl-MNI152NLin2009cAsym_res-01_T1w (TemplateFlow). Only this
    2D slice is kept in the repo (licence: MNI_LICENSE.txt).
    """
    import nibabel as nib
    L = nib.as_closest_canonical(nib.load(seg_dir / "mri" / "aparc.DKTatlas+aseg.deep.mgz"))
    T = nib.as_closest_canonical(nib.load(seg_dir / "mri" / "orig.mgz"))
    lab = np.asarray(L.dataobj).astype(np.int16)[:, :, z]
    t1 = np.asarray(T.dataobj).astype(np.float32)[:, :, z]
    np.savez_compressed(SLICE, t1=t1.astype(np.float16), labels=lab, z=z)


def draw_brain(ax, grid=True, cells=(15, 11), lw=0.7, cell_mm=5.0, grid_color=CYAN):
    """The MNI152 template slice (radiological: R on the left), segmentation traced
    to smooth vector outlines, with the MRSI PRESS box and sub-voxel grid over the ACC."""
    from scipy.ndimage import gaussian_filter, zoom
    d = np.load(SLICE)
    t1 = d["t1"].astype(np.float32).T[:, ::-1]          # rows = A-P (up = anterior), cols = R->L
    lab = d["labels"].astype(np.int32).T[:, ::-1]
    ny_, nx_ = lab.shape
    acc = np.isin(lab, ACC_IDS)
    yy, xx = np.nonzero(acc)
    cy, cx = yy.mean(), xx.mean()
    # base T1 (smooth raster), window to the brain
    wm = t1[np.isin(lab, (2, 41))]                       # window on white matter: light grey, not white
    ax.imshow(t1, cmap="gray", origin="lower", interpolation="bicubic",
              vmin=0.0, vmax=1.18 * np.median(wm), extent=(0, nx_, 0, ny_))
    # overlay classes, upsampled and smoothed so the traced outlines are clean
    classes = [(lab >= 1000) & ~acc & ~np.isin(lab, SUPFRONT_IDS),   # 1 other cortex
               np.isin(lab, SUPFRONT_IDS),                           # 2 superior frontal
               acc,                                                  # 3 ACC
               np.isin(lab, BASAL_IDS)]                              # 4 caudate/putamen/pallidum
    f = 4
    soft = np.stack([np.zeros((ny_ * f, nx_ * f))] +
                    [gaussian_filter(zoom(c.astype(float), f, order=0), 2.2) for c in classes])
    cls = soft.argmax(0) * (soft.max(0) > 0.5)
    X = (np.arange(nx_ * f) + 0.5) / f
    Y = (np.arange(ny_ * f) + 0.5) / f
    colours = ["none", PURPLE, TEAL, "#2fd3a6", "#b598cc"]
    for k in range(1, 5):
        ax.contourf(X, Y, (cls == k).astype(float), levels=[0.5, 1.5], colors=[colours[k]],
                    alpha=0.80, antialiased=True)
    if grid:                                            # 15x11 grid of 5 mm cells over the ACC
        w, h = cell_mm * cells[0], cell_mm * cells[1]
        x0, y0 = cx - w / 2, cy - h / 2 + 10
        for xi in np.linspace(x0, x0 + w, cells[0] + 1)[1:-1]:
            ax.plot([xi, xi], [y0, y0 + h], color=grid_color, lw=lw, alpha=0.9)
        for yi in np.linspace(y0, y0 + h, cells[1] + 1)[1:-1]:
            ax.plot([x0, x0 + w], [yi, yi], color=grid_color, lw=lw, alpha=0.9)
        ax.add_patch(Rectangle((x0 - 1.5, y0 - 1.5), w + 3, h + 3, fill=False, ec=YELLOW, lw=2.4,
                               joinstyle="round"))
    ax.set_xlim(cx - 64, cx + 64); ax.set_ylim(cy - 44, cy + 66); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#3a3f47"); sp.set_linewidth(1.2)


# --- compositions -----------------------------------------------------------------

def logo():
    font_manager.fontManager.addfont(FONT)
    fam = font_manager.FontProperties(fname=FONT).get_name()
    fig = plt.figure(figsize=(8, 4.8))
    fig.patch.set_alpha(0)
    bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off")
    bg.add_patch(FancyBboxPatch((0.012, 0.02), 0.976, 0.96, boxstyle="round,pad=0,rounding_size=0.035",
                                fc="#f5f6f8", ec="#c9ced6", lw=1.6, transform=bg.transAxes))
    fig.text(0.045, 0.635, "Spectro", fontfamily=fam, fontsize=72, color=INK, va="baseline")
    fig.text(0.955, 0.100, "Surfer", fontfamily=fam, fontsize=72, color=INK, va="baseline", ha="right")
    draw_spectrum(fig.add_axes([0.600, 0.475, 0.355, 0.450]))
    draw_brain(fig.add_axes([0.055, 0.060, 0.340, 0.465]))
    for ext in ("svg", "png"):
        fig.savefig(HERE / f"spectrosurfer_logo.{ext}", dpi=200, transparent=True)
    plt.close(fig)


def icon():
    """Square app icon: the template slice (grid over the ACC) in a rounded square,
    with a red spectrum trace riding across the lower half."""
    fig = plt.figure(figsize=(4, 4))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    draw_brain(ax, cells=(9, 11), lw=1.6, cell_mm=5.0, grid_color=BLUE)   # 9x11 grid, 5 mm cells
    x0, x1 = ax.get_xlim(); y0, _ = ax.get_ylim()
    cxm, span = (x0 + x1) / 2, 110.0                     # a little tighter than the logo view
    x0, x1 = cxm - span / 2, cxm + span / 2
    top = ax.images[0].get_extent()[3]                   # keep the square inside the image
    y1 = min(top, y0 + 8 + span)
    y0 = y1 - span
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ppm = np.linspace(4.2, 0.2, 800)
    _, fit, _ = spectrum(ppm)
    xs = np.interp(ppm, [0.2, 4.2], [x1 - 0.07 * span, x0 + 0.07 * span])
    ys = y0 + 0.06 * span + 0.42 * span * fit
    ax.plot(xs, ys, color="white", lw=8.0, solid_capstyle="round", solid_joinstyle="round")
    ax.plot(xs, ys, color=RED, lw=4.2, solid_capstyle="round", solid_joinstyle="round")
    clip = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.14",
                          transform=ax.transAxes, fc="none", ec="none")
    ax.add_patch(clip)
    for art in ax.get_children():
        if hasattr(art, "set_clip_path") and art is not clip:
            art.set_clip_path(clip)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.patch.set_alpha(0)
    for ext in ("svg", "png"):
        fig.savefig(HERE / f"spectrosurfer_icon.{ext}", dpi=256, transparent=True)
    plt.close(fig)


def export_assets() -> list[Path]:
    """Downscaled icon copies the software ships (GUI window/dock icon, web favicon)."""
    from PIL import Image
    src = Image.open(HERE / "spectrosurfer_icon.png").convert("RGBA")
    pkg = HERE.parents[2] / "src" / "mrsi_pipeline"
    out = []
    for dest, size in ((pkg / "assets" / "spectrosurfer_icon.png", 256),
                       (pkg / "assets" / "spectrosurfer_icon_64.png", 64),
                       (pkg / "web" / "static" / "spectrosurfer_icon_64.png", 64),
                       (pkg / "web" / "static" / "apple-touch-icon.png", 180)):
        dest.parent.mkdir(parents=True, exist_ok=True)
        src.resize((size, size), Image.LANCZOS).save(dest, optimize=True)
        out.append(dest)
    ico = pkg / "web" / "static" / "favicon.ico"
    src.save(ico, sizes=[(16, 16), (32, 32), (48, 48)])
    out.append(ico)
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--extract":     # one-off, from the segmented template
        extract_slice(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 103)
    logo()
    icon()
    print("wrote", sorted(p.name for p in HERE.glob("spectrosurfer_*")))
    print("exported", [str(p.relative_to(HERE.parents[2])) for p in export_assets()])
