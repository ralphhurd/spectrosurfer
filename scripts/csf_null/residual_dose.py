"""How much each train actually suppressed: residual water, CSF-null over default.

Per sub-voxel ratio of the pre-ECC residual-water amplitude (IU), by CSF type,
and a decomposition water = a·(gm + wm) + b·csf per train, whose ratios give
the tissue and CSF residual each train kept. NAA is printed as a gain check:
IU are only comparable at the same receiver gain.

    uv run --extra imaging python residual_dose.py troy_9_18
"""
import numpy as np
from scipy import stats

from _common import csf_split, fractions_of, session_from_argv, subvoxel_fits, usable
from mrsi_pipeline.residual_water import measure_mrsi_residual_water

name, s = session_from_argv()
res = {run: measure_mrsi_residual_water(s.data / f"{getattr(s, run)}.7") for run in ("default", "null")}
wa, wb = (res[r].water_iu.ravel() for r in ("default", "null"))   # mask_value (row-major) order
naa_a, naa_b = (res[r].naa_iu.ravel() for r in ("default", "null"))
csf = fractions_of(name, "csf")
tissue = fractions_of(name, "gm") + fractions_of(name, "wm")
vent, sulc = csf_split(name, s)
assert len(csf) == len(wa)

ratio = wb / wa
print(f"{name}: {s.note}; {len(wa)} sub-voxels")
gain = np.median(naa_b[csf < 0.05] / naa_a[csf < 0.05])
print(f"  NAA CSF-null/default in parenchyma (gain check): {gain:.3f}")
for label, sel in (("CSF < 0.05 (parenchyma)", csf < 0.05), ("CSF > 0.2", csf > 0.2),
                   ("CSF > 0.5", csf > 0.5), ("ventricular > 0.3", vent > 0.3),
                   ("sulcal > 0.2, vent < 0.02", (sulc > 0.2) & (vent < 0.02))):
    if sel.sum() >= 3:
        q1, q3 = np.percentile(ratio[sel], [25, 75])
        print(f"  residual ratio {label:26s} n={sel.sum():3d}  median {np.median(ratio[sel]):.3f}"
              f"  IQR {q1:.3f}-{q3:.3f}")

X = np.column_stack([tissue, csf])
(a0, b0), *_ = np.linalg.lstsq(X, wa, rcond=None)
(a1, b1), *_ = np.linalg.lstsq(X, wb, rcond=None)
print(f"  CSF share of the residual (b/a): default {b0 / a0:+.2f} -> CSF-null {b1 / a1:+.2f}")
print(f"  kept vs default: tissue x{a1 / a0:.2f} (/{gain:.2f} gain = x{a1 / a0 / gain:.2f}),"
      f" CSF x{b1 / b0:.2f} (x{b1 / b0 / gain:.2f})")

# Does a sub-voxel's linewidth change track its own residual change, beyond CSF fraction?
for ecc in ("on", "off"):
    fa, fb = subvoxel_fits(name, "default", ecc), subvoxel_fits(name, "null", ecc)
    ks = np.array([k for k in fa if k in fb and usable(fa[k]) and usable(fb[k])])
    dfw = np.array([fb[k]["fwhm_hz"] - fa[k]["fwhm_hz"] for k in ks])
    lr, c = np.log(ratio[ks - 1]), csf[ks - 1]
    resid = lambda y: y - np.polyval(np.polyfit(c, y, 1), c)
    print(f"  ECC {ecc}: FWHM change vs log residual ratio, spearman {stats.spearmanr(lr, dfw)[0]:+.2f};"
          f" partial r given CSF {stats.pearsonr(resid(lr), resid(dfw))[0]:+.2f}")
