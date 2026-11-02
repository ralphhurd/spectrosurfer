"""Check an MRSI NIfTI-MRS export against the pipeline's own region fractions (2026-11-01).

For a scan exported with ``mrsi-recon --nifti-mrs``, samples a label volume (a sim's
ground-truth ``labels.nii.gz``, or a FastSurfer segmentation in the same RAS space)
over each PRESS-box voxel's footprint *through the NIfTI affine*, and correlates the
region fraction with the pipeline's ``<scan>_percentages_<region>.txt`` (mask_value
raster, columns fastest). A correct affine gives r ~ 1; a flipped or transposed one
does not. Also checks three sub-voxel FIDs against the fit's ``.RAW`` files.

    uv run --extra imaging python scripts/benchmark/check_nifti_orientation.py \\
        --nifti <dir>/sim_cortical_8_mrsi_box.nii.gz --scan sim_cortical_8 \\
        --labels ~/Desktop/MRS_data/mrsi_sims/truth/sim_cortical/labels.nii.gz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from mrs_core.lcmodel.raw import read_raw

from mrsi_pipeline.io.nifti_mrs import read_mrsi
from mrsi_pipeline.segmentation.project import ACC

REGIONS = {"acc": ACC}


def footprint_fraction(affine, i, j, labels, inv, codes, n_in=7, n_through=9) -> float:
    u, w = np.linspace(-0.45, 0.45, n_in), np.linspace(-0.45, 0.45, n_through)
    off = np.array([[a, b, c] for a in u for b in u for c in w]) + [i, j, 0]
    ijk = np.rint(np.c_[off, np.ones(len(off))] @ affine.T @ inv.T)[:, :3].astype(int)
    ok = np.all((ijk >= 0) & (ijk < labels.shape), 1)
    v = np.zeros(len(off), int)
    v[ok] = labels[tuple(ijk[ok].T)]
    return float(np.isin(v, list(codes)).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nifti", type=Path, required=True, help="a *_mrsi_box.nii.gz export")
    ap.add_argument("--scan", required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--region", default="acc", choices=tuple(REGIONS))
    ap.add_argument("--gui", type=Path, default=Path("~/Desktop/GUI_output").expanduser())
    a = ap.parse_args()
    box, aff, info = read_mrsi(a.nifti)
    c0, r0 = info["geometry"]["first_cell_col_row"]
    lab = nib.load(str(a.labels.expanduser()))
    L, inv = np.asarray(lab.dataobj), np.linalg.inv(lab.affine)
    pct_file = a.gui / f"{a.scan}_percentages_{a.region}.txt"
    pct = {int(m): float(f) for m, f in (ln.split() for ln in pct_file.read_text().splitlines()[1:]
                                        if ln.strip())}
    nr, nc = box.shape[:2]
    ours, mine, flip_c, flip_r = [], [], [], []
    for j in range(nr):
        for i in range(nc):
            ours.append(pct.get(j * nc + i + 1, 0.0))
            mine.append(footprint_fraction(aff, i, j, L, inv, REGIONS[a.region]))
            flip_c.append(footprint_fraction(aff, nc - 1 - i, j, L, inv, REGIONS[a.region]))
            flip_r.append(footprint_fraction(aff, i, nr - 1 - j, L, inv, REGIONS[a.region]))
    r = lambda x: float(np.corrcoef(ours, x)[0, 1])  # noqa: E731
    print(f"{a.region} fraction per voxel, r with the pipeline: NIfTI affine {r(mine):.3f}; "
          f"columns flipped {r(flip_c):.3f}; rows flipped {r(flip_r):.3f}")
    fits = a.gui / f"{a.scan}_fits"
    for col, row in ((c0, r0), (c0 + nc // 2, r0 + nr // 2), (c0 + nc - 1, r0 + nr - 1)):
        p = fits / f"{a.scan}_c{col:02d}_r{row:02d}.RAW"
        if p.exists():
            fid = read_raw(p)[0]
            print(f"c{col} r{row}: max |NIfTI - fit .RAW| / max = "
                  f"{np.abs(box[row - r0, col - c0] - fid).max() / np.abs(fid).max():.1e}")
    return 0 if r(mine) > 0.9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
