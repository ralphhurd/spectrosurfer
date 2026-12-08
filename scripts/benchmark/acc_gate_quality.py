"""ACC MRSI regional fit re-summed at a different tissue% gate (V3-V8 test-retest sessions).

The pipeline's regional sum (``lcmodel.regional.combine_regions``): sub-voxels with ACC
fraction > gate and Cre+PCr %SD < 10, weighted by ACC fraction, phase-aligned
(``align_phase``), summed, and fitted with the scan's own acc CONTROL. Uses the
sub-voxel FIDs already in ``<scan>_fits``; writes only under OUT. Gate 0.1 (the default)
is rebuilt the same way as a check against GUI_output.

    uv run python scripts/benchmark/acc_gate_quality.py 0.1 0.3
"""
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from mrs_core.lcmodel.raw import read_raw, write_raw
from mrsi_pipeline.lcmodel.regional import align_phase

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ideal_ref"))
import ideal_reference as ir  # noqa: E402
from acc_mrsi_svs_repeatability import METS, PAIRS, TCR, repeatability  # noqa: E402

GUI = Path.home() / "Desktop" / "GUI_output"
OUT = Path.home() / "Desktop" / "ideal_ref" / "testretest_acc_mrsi_vs_svs" / "gate"


def _frac(scan: str, token: str) -> pd.Series:
    return pd.read_csv(GUI / f"{scan}_percentages_{token}.txt", sep=r"\s+").set_index("mask_value")["tissue%"]


def one(scan: str, gate: float) -> dict:
    g = pd.read_csv(GUI / f"{scan}_voxel_gates.csv")
    g = g[g.structure == "acc"].set_index("mask_value")
    acc, gm, csf = _frac(scan, "acc"), _frac(scan, "gm"), _frac(scan, "csf")
    keep = [mv for mv, f in acc.items() if f > gate and g.loc[mv, "sd_Cre+PCr"] < 10]
    w = acc.loc[keep].to_numpy()
    raws = [GUI / f"{scan}_fits" / f"{scan}_c{g.loc[mv, 'col']:02d}_r{g.loc[mv, 'row']:02d}.RAW" for mv in keep]
    stack = np.array([read_raw(p)[0] for p in raws])
    ctl = (GUI / f"{scan}_regions" / f"{scan}_acc.CONTROL").read_text()
    sw = 1.0 / float(re.search(r"DELTAT\s*=\s*([0-9.Ee+-]+)", ctl).group(1))
    hz = float(re.search(r"HZPPPM\s*=\s*([0-9.Ee+-]+)", ctl).group(1))
    stack, _ = align_phase(stack, w, sw=sw, hzppm=hz)
    fid = (stack * w[:, None]).sum(axis=0) / w.sum()

    stem = OUT / f"gate{gate:g}" / f"{scan}_acc"
    stem.parent.mkdir(parents=True, exist_ok=True)
    hdr = read_raw(GUI / f"{scan}_regions" / f"{scan}_acc.RAW")[1]
    write_raw(f"{stem}.RAW", fid, stem.name, volume=hdr.volume, tramp=hdr.tramp)
    title = f"{scan} acc gate {gate:g} n={len(keep)} eff={w.sum():.2f}"
    tab = ir.run(ir.edit(ctl, stem, title, truth=False), stem, pdf=False)
    d = tab.by_metabolite()
    row = dict(scan=scan, gate=gate, n_voxels=len(keep), effective_voxels=w.sum(),
               snr=tab.snr, fwhm_ppm=tab.fwhm_ppm,
               purity=float((w * w).sum() / w.sum()),
               gm=float((w * gm.loc[keep]).sum() / w.sum()),
               csf=float((w * csf.loc[keep]).sum() / w.sum()))
    for name, parts in METS.items():
        row[name] = sum(d[p].concentration for p in parts) / d[TCR].concentration
    return row


def main() -> None:
    gates = [float(x) for x in sys.argv[1:]] or [0.1, 0.3]
    scans = [(vol, k, scan) for vol, ss in PAIRS.items() for k, (scan, _) in enumerate(ss, 1)]
    jobs = [(v, k, s, gt) for gt in gates for v, k, s in scans]
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda j: dict(volunteer=j[0], session=j[1], **one(j[2], j[3])), jobs))
    df = pd.DataFrame(rows)
    df["fwhm_hz"] = df.fwhm_ppm * 127.74
    df.to_csv(OUT / "gate_sessions.csv", index=False)
    print(df.groupby("gate")[["snr", "fwhm_ppm", "fwhm_hz", "purity", "gm", "csf", "n_voxels",
                              "effective_voxels"]].agg(["mean", "std"]).round(3).T.to_string())


def gate_repeatability() -> pd.DataFrame:
    """gate/gate_repeatability.csv: MRSI at each gate, SVS (sessions.csv), and their mean."""
    g = pd.read_csv(OUT / "gate_sessions.csv")
    s = pd.read_csv(OUT.parent / "sessions.csv")
    svs = s[s.modality == "SVS"]
    piv = lambda d, col: d.pivot(index="volunteer", columns="session", values=col).sort_index().to_numpy()
    rows = []
    for gate, d in g.groupby("gate"):
        for name in METS:
            a, b = piv(d, name), piv(svs, name)
            r = np.corrcoef(a[:, 1] - a[:, 0], b[:, 1] - b[:, 0])[0, 1]
            for mod, x in (("MRSI", a), ("SVS", b), ("MRSI+SVS", (a + b) / 2)):
                q = repeatability(x)
                rows.append(dict(gate=gate, metabolite=name, modality=mod, sw=q["sw"],
                                 wcv=q["wcv_pct"], icc=q["icc"], r_diffs=r))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gate_repeatability.csv", index=False)
    return out


if __name__ == "__main__":
    main()
    gate_repeatability()
