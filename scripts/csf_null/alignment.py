"""How well ECC lines sub-voxels up: spread of LCModel's per-voxel data shift and
fitted zero-order phase, by train.

A CSF-contaminated residual-water reference aligns each sub-voxel to the wrong
frequency, so the regional sum broadens even when single-voxel linewidth does
not. A tighter shift spread with the CSF-null train is that effect removed.

    uv run --extra imaging python alignment.py troy_9_18
"""
import re

import numpy as np
from scipy import stats

from _common import variants_from_argv, fractions_of, manifest, mask_value, out_dir, scan_id, session_from_argv

name, s = session_from_argv()
ECC = variants_from_argv()


def shifts(run, ecc):
    """mask_value -> (data shift Hz, zero-order phase deg) from each sub-voxel's .tab."""
    sid = scan_id(name, run)
    hz = manifest(name, run, ecc)["acquisition"]["center_frequency_mhz"]
    raw = {}
    for tab in (out_dir(name, ecc) / f"{sid}_fits").glob(f"{sid}_c*_r*.tab"):
        cr = re.search(r"_c(\d+)_r(\d+)\.tab$", tab.name)
        txt = tab.read_text(errors="ignore")
        sh, ph = re.search(r"Data shift =\s*(-?[\d.]+)", txt), re.search(r"Ph:\s*(-?[\d.]+)\s*deg", txt)
        if cr and sh and ph:
            raw[(int(cr.group(1)), int(cr.group(2)))] = (float(sh.group(1)) * hz, float(ph.group(1)))
    cols, rows = {c for c, _ in raw}, {r for _, r in raw}
    return {mask_value(c, r, cols, rows): v for (c, r), v in raw.items()}


csf, wm, acc = (fractions_of(name, t) for t in ("csf", "wm", "acc"))
groups = {"all": lambda i: True, "wm75": lambda i: wm[i] >= 0.75, "CSF > 0.2": lambda i: csf[i] > 0.2}
if acc is not None and (acc > 0.1).any():
    groups["acc > 0.1"] = lambda i: acc[i] > 0.1
print(f"{name}: {s.note}")
for ecc in ECC:
    print(f"--- ECC {ecc}: data-shift SD (Hz), r(shift, CSF), fitted phase SD (deg)")
    for run in ("default", "null"):
        sh = shifts(run, ecc)
        for label, sel in groups.items():
            ks = [k for k in sh if sel(k - 1)]
            if len(ks) < 3:          # e.g. acc on an axial slab that misses it
                print(f"  {run:8s} {label:10s} n={len(ks)}")
                continue
            v = np.array([sh[k][0] for k in ks]); c = csf[np.array(ks) - 1]
            ph = np.array([sh[k][1] for k in ks])
            r = stats.pearsonr(c, v)[0] if len(v) > 3 and c.std() > 0 else float("nan")
            print(f"  {run:8s} {label:10s} n={len(v):3d}  shift SD {v.std(ddof=1):.2f}"
                  f"  r {r:+.2f}  phase SD {ph.std(ddof=1):.1f}")
