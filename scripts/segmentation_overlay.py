"""Overlay a FreeSurfer segmentation on the T1, in the MRSI plane, with the box.

The question this answers is not "is the segmentation good in general" but **does
it match the anatomy where we sample it** — so the slice shown is the *prescribed
MRSI plane*, not an axial, and the yellow outline is the PRESS box the analysed
grid sits inside. On an oblique prescription those are different pictures, and
only the first one tells you whether the tissue fractions mean anything.

    uv run --extra imaging python scripts/segmentation_overlay.py \\
        --data-dir ~/Desktop/mrsi_data/testcsi_test \\
        --labels ~/Desktop/fastsurfer_work/out/testcsi53/mri/aparc.DKTatlas+aseg.deep.mgz \\
        --out ~/Desktop/testcsi53_segcheck.png

Colours are FreeSurfer's own LUT, so a structure looks the way it does in
`freeview` and can be checked by eye against the standard atlas.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

#: FreeSurfer's LUT, as shipped with FastSurfer. Any copy will do.
DEFAULT_LUT = Path.home() / "Desktop/FastSurfer/FastSurferCNN/config/FreeSurferColorLUT.txt"


def read_lut(path: Path) -> dict[int, tuple[float, float, float]]:
    """``label id -> (r, g, b)`` in 0-1, from a FreeSurferColorLUT.txt."""
    out: dict[int, tuple[float, float, float]] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        out[int(parts[0])] = tuple(int(parts[i]) / 255.0 for i in (2, 3, 4))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lut", type=Path, default=DEFAULT_LUT)
    ap.add_argument("--fov", type=float, default=200.0, help="Field of view (mm).")
    ap.add_argument("--px", type=int, default=600)
    ap.add_argument("--alpha", type=float, default=0.45)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mrsi_pipeline.io.config import discover_pfile
    from mrsi_pipeline.imaging.dicom import load_dicom_series
    from mrsi_pipeline.imaging.discover import detect_exam, discover_exam_inputs
    from mrsi_pipeline.imaging.grid import press_polygon, subvoxel_polygons, draw_polygons
    from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
    from mrsi_pipeline.imaging.reslice import sample_plane
    from mrsi_pipeline.segmentation.project import load_label_volume

    exam = detect_exam(a.data_dir)
    found = discover_exam_inputs(a.data_dir, exam) if exam else None
    t1_dir = found.t1 if found else None
    if t1_dir is None:
        raise SystemExit(f"error: no T1 series found under {a.data_dir}")
    pfile = discover_pfile(a.data_dir)
    geom = read_mrsi_geometry(pfile)
    t1 = load_dicom_series(t1_dir)
    labels = load_label_volume(a.labels)
    lut = read_lut(a.lut)

    # The prescribed MRSI plane -- the whole point of the check. The vertical is
    # -col_dir, matching the panels: that is what puts anterior/superior at the
    # top. Sampling +col_dir renders the overlay upside down.
    plane = sample_plane(t1, geom.center, geom.row_dir, -geom.col_dir,
                         a.fov, a.fov, a.px, a.px)
    # Labels on the SAME plane, nearest neighbour: interpolating a label map
    # would invent ids that are not in the atlas.
    seg = sample_plane(labels, geom.center, geom.row_dir, -geom.col_dir,
                       a.fov, a.fov, a.px, a.px, order=0)

    ids = seg.image.astype(int)
    rgb = np.zeros(ids.shape + (3,))
    for lab in np.unique(ids):
        if lab <= 0:
            continue
        rgb[ids == lab] = lut.get(lab, (1.0, 0.0, 1.0))
    alpha = np.where(ids > 0, a.alpha, 0.0)[..., None]

    g = t1.data[np.isfinite(t1.data) & (t1.data > 0)]
    lo, hi = np.percentile(g, [1, 99])
    grey = np.clip((plane.image - lo) / (hi - lo), 0, 1)[..., None]
    blend = grey * (1 - alpha) + rgb * alpha

    box = np.vstack([press_polygon(geom, plane)] * 1)
    box = np.vstack([box, box[:1]])

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), layout="constrained")
    for ax, zoom in zip(axes, (False, True)):
        ax.imshow(blend, origin="lower", extent=plane.extent)
        ax.plot(box[:, 0], box[:, 1], color="yellow", lw=2.0)
        if zoom:
            draw_polygons(ax, subvoxel_polygons(geom, plane), lw=0.4, alpha=0.55)
            pad = 12.0
            ax.set_xlim(box[:, 0].min() - pad, box[:, 0].max() + pad)
            ax.set_ylim(box[:, 1].min() - pad, box[:, 1].max() + pad)
            ax.set_title("PRESS box, with the analysed sub-voxel grid", fontsize=10)
        else:
            ax.set_title(f"{a.data_dir.name} — segmentation on the MRSI plane", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
