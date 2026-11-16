"""Binary-mask (MIDAS-style) vs tissue-weighted regional sums on the sim grids (RH, 2026-11-16).

Prior art (Goryawala, Sheriff, Maudsley, NMR Biomed 2016) sums the spectra of an atlas
region before fitting: a binary mask (region >= 50 %), voxels with CSF > 20 % dropped,
equal weights; tissue spectra from voxels > 80 % GM or WM. SpectroSurfer weights every
sub-voxel by its region (volume) fraction. Same sub-voxel spectra, same phase alignment
(``regional.align_phase``), same Cre+PCr gate, same LCModel CONTROL -- only the weights
differ (a third arm, ``weighted50``, takes the binary rule's voxels but weights them by
their region fraction) -- on the six sim_cortical grids (series 8-13), whose truth is pure GM / WM:

* purity: the target tissue's share of the summed metabolite signal (GM for a cortical
  region, WM for wm75), from the sub-voxel GM / WM fractions;
* accuracy: fitted ratio to tCr minus the PURE target-tissue truth;
* precision: LCModel S/N and %SD of the summed spectrum.

    uv run --extra imaging python scripts/benchmark/binary_vs_weighted_regions.py

Writes ``binary_vs_weighted_regions.csv`` and the figure into
``~/Desktop/ideal_ref/sim_cortical_nifti/binary_vs_weighted/``.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from mrs_core.lcmodel.raw import read_raw, write_raw
from mrsi_pipeline.analysis.gates import region_min
from mrsi_pipeline.io.config import Gates
from mrsi_pipeline.lcmodel.regional import align_phase
from mrsi_pipeline.lcmodel.tab import parse_tab

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ideal_ref"))
import ideal_reference as ir  # noqa: E402

GUI = Path("~/Desktop/GUI_output").expanduser()
TRUTH = Path("~/Desktop/MRS_data/mrsi_sims/truth/sim_cortical").expanduser()
OUT = Path("~/Desktop/ideal_ref/sim_cortical_nifti/binary_vs_weighted").expanduser()
BASIS = Path("~/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22.basis").expanduser()
SERIES = (8, 9, 10, 11, 12, 13)
REGIONS = ("acc", "cmidfront", "rmidfront", "supfront", "pcc", "wm75")
#: shown -> basis parts (truth and fit)
SHOW = {"tNAA": ("NAA", "NAAG"), "tCho": ("GPC", "Pch"), "Glu": ("Glu",), "Gln": ("Gln",),
        "Glx": ("Glu", "Gln"), "mI": ("MYO",), "Gly+mI": ("Gly", "MYO"), "GABA": ("GABA",),
        "GSH": ("GSH",)}
TCR = ("Cre", "PCr")


def _fractions(scan: str, token: str) -> pd.Series:
    lines = (GUI / f"{scan}_percentages_{token}.txt").read_text().splitlines()[1:]
    return pd.Series({int(a): float(b) for a, b in (x.split() for x in lines if x.strip())})


def _voxels(scan: str) -> dict[int, Path]:
    """mask_value -> the sub-voxel's .RAW, from the cell indices in the file names."""
    files = sorted((GUI / f"{scan}_fits").glob(f"{scan}_c*_r*.RAW"))
    cr = [tuple(int(v) for v in re.search(r"_c(\d+)_r(\d+)\.RAW$", f.name).groups()) for f in files]
    c0, r0 = min(c for c, _ in cr), min(r for _, r in cr)
    nc = max(c for c, _ in cr) - c0 + 1
    return {(r - r0) * nc + (c - c0) + 1: f for (c, r), f in zip(cr, files)}


def _denom_sd(scan: str) -> dict[int, float]:
    """mask_value -> Cre+PCr %SD of each sub-voxel's own fit (the pipeline's gate)."""
    out = {}
    for mv, raw in _voxels(scan).items():
        tab = raw.with_suffix(".tab")
        if tab.is_file():
            d = parse_tab(tab).by_metabolite()
            out[mv] = d["Cre+PCr"].pct_sd if "Cre+PCr" in d else 999.0
    return out


def weights(scan: str, region: str, rule: str, gate: dict[int, float]) -> dict[int, float]:
    gm, wm, csf = (_fractions(scan, t) for t in ("gm", "wm", "csf"))
    target = wm if region == "wm75" else _fractions(scan, region)
    w = {}
    for mv, f in target.items():
        if gate.get(mv, 999.0) >= 10:            # Cre+PCr %SD gate, as the pipeline
            continue
        if rule == "weighted":                    # the pipeline's own floor (gates.region_min)
            if f > region_min(region, Gates()):
                w[mv] = f
        else:                                     # binary (Goryawala 2016) or its voxels, weighted
            if csf.get(mv, 0.0) > 0.20:
                continue
            if (region == "wm75" and f > 0.80) or (region != "wm75" and f >= 0.50):
                w[mv] = 1.0 if rule == "binary" else f
    return w


def summed_fid(scan: str, w: dict[int, float], sw: float, hzppm: float) -> np.ndarray:
    vox = _voxels(scan)
    mvs = sorted(w)
    stack = np.array([read_raw(vox[m])[0] for m in mvs])
    ww = np.array([w[m] for m in mvs])
    stack, _ = align_phase(stack, ww, sw=sw, hzppm=hzppm)
    return (stack * ww[:, None]).sum(axis=0) / ww.sum()


def purity(scan: str, region: str, w: dict[int, float], man: dict) -> float:
    gm, wm = _fractions(scan, "gm"), _fractions(scan, "wm")
    tcr_g = sum(man["gm_mM"][p] for p in TCR); tcr_w = sum(man["wm_mM"][p] for p in TCR)
    g = sum(w[m] * gm.get(m, 0) * tcr_g for m in w); k = sum(w[m] * wm.get(m, 0) * tcr_w for m in w)
    share = g / (g + k) if g + k else np.nan
    return 1 - share if region == "wm75" else share


def truth_ratio(man: dict, tissue: str, parts) -> float:
    t = man[f"{tissue}_mM"]
    return sum(t.get(p, 0.0) for p in parts) / sum(t[p] for p in TCR)


def fit(scan: str, region: str, rule: str, fid: np.ndarray) -> dict:
    src = GUI / f"{scan}_regions" / f"{scan}_{region}"
    stem = OUT / "fits" / f"{scan}_{region}_{rule}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    hdr = read_raw(f"{src}.RAW")[1]
    write_raw(f"{stem}.RAW", fid, stem.name, volume=hdr.volume, tramp=hdr.tramp)
    # the sim fits were made on svid3: point FILBAS at the same basis on this machine
    ctl = re.sub(r"FILBAS='[^']*'", f"FILBAS='{BASIS}'", Path(f"{src}.CONTROL").read_text())
    tab = ir.run(ir.edit(ctl, stem, stem.name, truth=False), stem, pdf=False)
    d = tab.by_metabolite()
    tcr = sum(d[p].concentration for p in TCR if p in d)
    row = dict(snr=tab.snr, fwhm=tab.fwhm_ppm)
    for name, parts in SHOW.items():
        row[name] = sum(d[p].concentration for p in parts if p in d) / tcr if tcr else np.nan
    for m in ("NAA+NAAG", "Glu", "MYO", "Gln", "GSH"):
        row[f"sd_{m}"] = d[m].pct_sd if m in d else np.nan
    return row


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, meta = [], {}
    for s in SERIES:
        scan = f"sim_cortical_{s}"
        man = json.loads((TRUTH / f"{scan}_session_manifest.json").read_text())
        gate = _denom_sd(scan)
        ctl = next(iter(sorted((GUI / f"{scan}_regions").glob("*.CONTROL")))).read_text()
        sw = 1.0 / float(re.search(r"DELTAT\s*=\s*([0-9.Ee+-]+)", ctl).group(1))
        hz = float(re.search(r"HZPPPM\s*=\s*([0-9.Ee+-]+)", ctl).group(1))
        for region in REGIONS:
            if not (GUI / f"{scan}_regions" / f"{scan}_{region}.RAW").is_file():
                continue
            for rule in ("weighted", "weighted50", "binary"):
                w = weights(scan, region, rule, gate)
                if len(w) == 0:
                    continue
                meta[(s, region, rule)] = dict(n_voxels=len(w), sum_weights=sum(w.values()),
                                               purity=purity(scan, region, w, man))
                jobs.append((scan, s, region, rule, w, sw, hz, man))

    def run(j):
        scan, s, region, rule, w, sw, hz, man = j
        r = fit(scan, region, rule, summed_fid(scan, w, sw, hz))
        tissue = "wm" if region == "wm75" else "gm"
        r.update(series=s, region=region, rule=rule, **meta[(s, region, rule)])
        for name, parts in SHOW.items():
            r[f"err_{name}"] = r[name] - truth_ratio(man, tissue, parts)
        return r

    with ThreadPoolExecutor(10) as ex:
        res = pd.DataFrame(list(ex.map(run, jobs)))
    res.to_csv(OUT / "binary_vs_weighted_regions.csv", index=False, float_format="%.4f")
    print(res.groupby("rule")[["n_voxels", "purity", "snr"] + [f"err_{m}" for m in SHOW]].median().round(3).T)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
