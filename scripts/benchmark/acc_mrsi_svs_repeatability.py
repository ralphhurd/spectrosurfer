"""ACC MRSI vs ACC SVS in the V3-V8 test-retest pairs: spectral quality and repeatability.

Each of the 12 sessions (6 volunteers x 2) has an ACC MRSI (cortical 14x14 protocol) and an
"SV ACC sLASER 30" voxel. Reads the committed GUI_output fits; fits nothing.

1. Quality: LCModel S/N, FWHM, ACC purity, mean +- SD over sessions.
   - MRSI: the acc regional fit (the summed spectrum). Purity = ACC share of the summed
     signal's volume, sum(w * f_acc) / sum(w) over the included sub-voxels (w = f_acc).
   - SVS: the voxel's ACC volume fraction (``<svs>_composition.csv``).
2. Repeatability of metabolite / tCr (each modality's own tCr, so the two are independent;
   MRSI mM are anchored to the SVS tCr and would not be). Per metabolite and modality:
   within-subject SD sw = sqrt(sum d^2 / 2n), wCV = sw / mean, between-subject SD and
   ICC(1,1) from the one-way ANOVA. "MRSI+SVS" = the per-session mean of the two ratios
   (equal weight); "IVW" = inverse-variance weighted by each fit's CRLB SD.

Writes to ~/Desktop/ideal_ref/testretest_acc_mrsi_vs_svs/ (not git).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from mrsi_pipeline.lcmodel.basis_names import read_tab

GUI = Path.home() / "Desktop" / "GUI_output"
OUT = Path.home() / "Desktop" / "ideal_ref" / "testretest_acc_mrsi_vs_svs"
HZ_PER_PPM = 127.74  # 3 T

# volunteer: ((mrsi scan, acc svs), (mrsi scan, acc svs)) — docs: volunteer grouping
PAIRS = {
    "V3": (("testcsi25_14", "svs19"), ("testcsi30_8", "svs14")),
    "V4": (("testcsi26_8", "svs13"), ("testcsi35_8", "svs15")),
    "V5": (("testcsi28_8", "svs17"), ("testcsi39_8", "svs16")),
    "V6": (("testcsi29_12", "svs17"), ("testcsi36_8", "svs15")),
    "V7": (("testcsi31_8", "svs13"), ("testcsi40_14", "svs21")),
    "V8": (("testcsi32_13", "svs18"), ("testcsi37_11", "svs18")),
}
METS = {"tNAA": ["NAA+NAAG"], "tCho": ["GPC+Pch"], "Gly+MYO": ["Gly+MYO"], "Glu": ["Glu"],
        "Glx": ["Glu+Gln"], "Gln": ["Gln"], "GSH": ["GSH"]}
TCR = "Cre+PCr"


def _comp(path: Path) -> dict[str, float]:
    d = {}
    for line in path.read_text().splitlines()[1:]:
        k, _, v = line.partition(",")
        try:
            d[k] = float(v)
        except ValueError:
            pass
    return d


def _fit_row(tab_path: Path) -> dict:
    t = read_tab(tab_path)
    d = t.by_metabolite()
    tcr = d[TCR].concentration
    row = dict(snr=t.snr, fwhm_ppm=t.fwhm_ppm, tcr_sd_pct=d[TCR].pct_sd)
    for name, parts in METS.items():
        c = sum(d[p].concentration for p in parts)
        row[name] = c / tcr
        # SD of the ratio from both CRLBs (independent errors assumed)
        sd = np.hypot(*(d[p].pct_sd for p in parts)) if len(parts) > 1 else d[parts[0]].pct_sd
        row[f"{name}_sd"] = c / tcr * np.hypot(sd, d[TCR].pct_sd) / 100
    return row


def sessions() -> pd.DataFrame:
    rows = []
    for vol, sess in PAIRS.items():
        for k, (scan, svs) in enumerate(sess, 1):
            study = scan.rsplit("_", 1)[0]
            # MRSI acc regional fit
            reg = GUI / f"{scan}_regions"
            w = pd.read_csv(reg / f"{scan}_acc_weights.csv")
            w = w[w.included]
            pct = pd.read_csv(GUI / f"{scan}_percentages_acc.txt", sep=r"\s+").set_index("mask_value")["tissue%"]
            f = pct.reindex(w.mask_value).to_numpy()
            gm = pd.read_csv(GUI / f"{scan}_percentages_gm.txt", sep=r"\s+").set_index("mask_value")["tissue%"]
            csf = pd.read_csv(GUI / f"{scan}_percentages_csf.txt", sep=r"\s+").set_index("mask_value")["tissue%"]
            ww = w.weight.to_numpy()
            r = _fit_row(reg / f"{scan}_acc.tab")
            r.update(volunteer=vol, session=k, modality="MRSI", scan=scan,
                     purity=float((ww * f).sum() / ww.sum()),
                     gm=float((ww * gm.reindex(w.mask_value).to_numpy()).sum() / ww.sum()),
                     csf=float((ww * csf.reindex(w.mask_value).to_numpy()).sum() / ww.sum()),
                     n_voxels=len(w))
            rows.append(r)
            # ACC SVS
            c = _comp(GUI / f"{study}_{svs}_composition.csv")
            r = _fit_row(GUI / f"{study}_svs" / f"{study}_{svs}.tab")
            res = pd.read_csv(GUI / f"{study}_svs_results.csv")
            tcr_mm = res[(res.structure == svs) & (res.metabolite == TCR)].conc_mM_af.iloc[0]
            r.update(volunteer=vol, session=k, modality="SVS", scan=f"{study}_{svs}",
                     purity=c["acc"], gm=c["gm"], csf=c["csf"], n_voxels=1, tCr_mM=tcr_mm)
            rows.append(r)
    return pd.DataFrame(rows)


def repeatability(x: np.ndarray) -> dict:
    """x: (n_subjects, 2)."""
    n = len(x)
    d = x[:, 1] - x[:, 0]
    msw = (d ** 2).sum() / (2 * n)
    m = x.mean(axis=1)
    msb = 2 * ((m - m.mean()) ** 2).sum() / (n - 1)
    sw = np.sqrt(msw)
    return dict(mean=x.mean(), sw=sw, wcv_pct=100 * sw / x.mean(),
                sb=np.sqrt(max(0.0, (msb - msw) / 2)), icc=(msb - msw) / (msb + msw))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = sessions()
    s["fwhm_hz"] = s.fwhm_ppm * HZ_PER_PPM
    s.to_csv(OUT / "sessions.csv", index=False)

    q = s.groupby("modality")[["snr", "fwhm_ppm", "fwhm_hz", "purity", "gm", "csf", "n_voxels"]].agg(["mean", "std"])
    q.to_csv(OUT / "quality.csv")
    print(q.round(3).T.to_string())

    piv = lambda col, mod: (s[s.modality == mod].pivot(index="volunteer", columns="session", values=col)
                            .sort_index().to_numpy())
    rows = []
    for name in METS:
        a, b = piv(name, "MRSI"), piv(name, "SVS")
        va, vb = piv(f"{name}_sd", "MRSI") ** 2, piv(f"{name}_sd", "SVS") ** 2
        ivw = (a / va + b / vb) / (1 / va + 1 / vb)
        da, db = a[:, 1] - a[:, 0], b[:, 1] - b[:, 0]
        for mod, x in (("MRSI", a), ("SVS", b), ("MRSI+SVS", (a + b) / 2), ("IVW", ivw)):
            rows.append(dict(metabolite=name, modality=mod, **repeatability(x),
                             r_diffs=np.corrcoef(da, db)[0, 1]))
    x = piv("tCr_mM", "SVS")
    rows.append(dict(metabolite="tCr mM", modality="SVS", **repeatability(x)))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "repeatability.csv", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
