"""The manual-ROI example (section 5.4): a demonstration ROI on testcsi35, fitted.

testcsi35 is a healthy volunteer, so the ROI marks no lesion: it is two nested balls
in the series 8 PRESS box (``lesion`` 9 mm, ``edema`` 14 mm radius around a point
10 mm along the grid's row direction from the box center), drawn on the T1 exactly
as the Draw ROI window saves one. Then series 8 is fitted into a separate output root,
``WORK/roi_out``, the way the browser builds a Scratch fit (``web.jobs.fit_steps``,
with the permitted outputs as the read-only baseline, so the common segmentation is
reused), which projects the ROIs and fits each as its own region.

Writes only under ``WORK/roi_out``. Run after make_roots.py.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from _common import ROOT_DATA, ROOT_OUT, WORK
from mrsi_pipeline.imaging.dicom import Volume
from mrsi_pipeline.imaging.discover import discover_exam_inputs
from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
from mrsi_pipeline.io.sources import resolve_data_dir, staged_mrsi_pfiles
from mrsi_pipeline.segmentation import manual_roi as M
from mrsi_pipeline.web.jobs import fit_steps

STUDY, SCAN = "testcsi35", "testcsi35_8"
ROI_OUT = WORK / "roi_out"

if ROI_OUT.exists():
    shutil.rmtree(ROI_OUT)          # only ever our own example root
ROI_OUT.mkdir(parents=True)

manifest = json.loads((ROOT_OUT / f"{SCAN}_recon_manifest.json").read_text())
pfile_name = Path(manifest["pfile"]).name
_s, staged, _ = resolve_data_dir(ROOT_DATA / STUDY)
found = [(i, p) for i, p in staged_mrsi_pfiles(staged) if p.name == pfile_name]
if len(found) != 1:
    raise SystemExit(f"series 8 not found by P-file {pfile_name}: {found}")
ident, pfile = found[0]

# The ROI, in the T1's own grid (as the editor stores it).
from mrsi_pipeline.imaging.dicom import load_dicom_series  # noqa: E402

from _common import PERMITTED  # noqa: E402

ex = discover_exam_inputs(staged, PERMITTED[STUDY])
t1 = load_dicom_series(ex.t1)
g = read_mrsi_geometry(pfile, None)
idx = np.indices(t1.data.shape).reshape(3, -1).T
pts = idx @ t1.affine[:3, :3].T + t1.affine[:3, 3]
r = np.linalg.norm(pts - (g.press_center + 10 * g.row_dir), axis=1)
mask = np.zeros(t1.data.shape, np.uint8)
mask.reshape(-1)[r <= 14] = 2
mask.reshape(-1)[r <= 9] = 1
M.write_roi(ROI_OUT, STUDY, Volume(data=mask, affine=t1.affine),
            names={1: "lesion", 2: "edema"})
print(M.read_roi(ROI_OUT, STUDY).describe())

steps = fit_steps(STUDY, ROOT_DATA / STUDY, ROI_OUT, [ident], do_svs=False,
                  baseline_root=ROOT_OUT)
bindir = Path(sys.executable).parent
for st in steps:
    print(f"== {st.label}: {st.program} {' '.join(st.argv)}", flush=True)
    subprocess.run([str(bindir / st.program), *st.argv], check=True)
regions = sorted(p.name for p in ROI_OUT.glob(f"{SCAN}_regions/{SCAN}_roi_*.pdf"))
print("ROI fits:", regions)
if len(regions) != 2:
    raise SystemExit("expected the lesion and edema fits")
