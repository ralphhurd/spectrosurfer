"""Paired LCModel linewidth, CSF-null minus default, with ECC on and off.

Per sub-voxel by CSF type, the ECC on-minus-off interaction, the slope against
CSF fraction, and the regional fits. SE uses N_eff = N / f² (zero-filled
sub-voxels are correlated); the naive SE is printed alongside.

    uv run --extra imaging python linewidth.py troy_9_18
"""
import csv

import numpy as np
from scipy import stats

from _common import variants_from_argv, F2, csf_split, fractions_of, out_dir, scan_id, session_from_argv, \
    subvoxel_fits, usable

name, s = session_from_argv()
ECC = variants_from_argv()
fits = {(run, ecc): subvoxel_fits(name, run, ecc) for run in ("default", "null") for ecc in ECC}
csf, wm, acc = (fractions_of(name, t) for t in ("csf", "wm", "acc"))
vent, sulc = csf_split(name, s)
n = len(csf)
acc = acc if acc is not None else np.zeros(n)
GROUPS = {
    "all": np.ones(n, bool),
    "CSF > 0.2": csf > 0.2,
    "CSF < 0.05": csf < 0.05,
    "ventricular CSF > 0.05": vent > 0.05,
    "sulcal CSF > 0.2 (vent < 0.02)": (sulc > 0.2) & (vent < 0.02),
    "wm75 (wm >= 0.75)": wm >= 0.75,
    "acc > 0.1": acc > 0.1,
}


def delta(ecc, sel):
    a, b = fits[("default", ecc)], fits[("null", ecc)]
    ks = [k for k in a if k in b and usable(a[k]) and usable(b[k]) and sel[k - 1]]
    return ks, np.array([b[k]["fwhm_hz"] - a[k]["fwhm_hz"] for k in ks]), \
        np.array([a[k]["fwhm_hz"] for k in ks])


print(f"{name}: {s.note}; {n} sub-voxels")
for ecc in ECC:
    print(f"--- ECC {ecc}: per sub-voxel FWHM change (Hz)")
    for label, sel in GROUPS.items():
        ks, d, base = delta(ecc, sel)
        if len(d) < 3:
            print(f"  {label:32s} n={len(d)}")
            continue
        sd = d.std(ddof=1)
        se, se_eff = sd / np.sqrt(len(d)), sd / np.sqrt(len(d) / F2)
        p = 2 * stats.t.sf(abs(d.mean() / se_eff), max(len(d) / F2 - 1, 1))
        print(f"  {label:32s} n={len(d):3d}  {d.mean():+.2f}  SE {se:.2f} naive / {se_eff:.2f} N/f²"
              f"  p(N/f²) {p:.2g}  default {base.mean():.1f} Hz")

# Interactions: does a variant change the CSF-null effect? on - off is the ECC
# mechanism test; kirchner - on asks whether CSF-null water helps Kirchner more.
for a_, b_ in (("on", "off"), ("kirchner", "on"), ("ecc64", "on"), ("ecc64", "kirchner")):
    if a_ not in ECC or b_ not in ECC:
        continue
    print(f"--- interaction: {a_} minus {b_}, of the CSF-null - default change (Hz, N/f² SE)")
    for label, sel in GROUPS.items():
        x = dict(zip(*delta(a_, sel)[:2])); y = dict(zip(*delta(b_, sel)[:2]))
        dd = np.array([x[k] - y[k] for k in x if k in y])
        if len(dd) > 2:
            print(f"  {label:32s} n={len(dd):3d}  {dd.mean():+.2f} ± "
                  f"{dd.std(ddof=1) / np.sqrt(len(dd) / F2):.2f}")

for ecc in ECC:
    ks, d, _ = delta(ecc, GROUPS["all"])
    fit = stats.linregress(csf[np.array(ks) - 1], d)
    print(f"ECC {ecc}: change vs CSF fraction, slope {fit.slope:+.2f} Hz per unit CSF (r {fit.rvalue:+.2f})")

print("--- regional NAA fits: FWHM ppm, default -> CSF-null")
for ecc in ECC:
    reg = {}
    for run in ("default", "null"):
        path = out_dir(name, ecc) / f"{scan_id(name, run)}_regional_results.csv"
        reg[run] = {r["structure"]: r for r in csv.DictReader(open(path)) if r["metabolite"] == "NAA"}
    cells = [f"{k} {reg['default'][k]['fwhm_af']} -> {reg['null'][k]['fwhm_af']}"
             for k in reg["default"] if k in reg["null"]]
    print(f"  ECC {ecc}: " + "   ".join(cells))
