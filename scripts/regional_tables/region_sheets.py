"""Region-specific spreadsheets of the LCModel fits across the testcsi studies (RH, 2026-10-23).

One workbook per region, e.g. ``put_lcmodel_fits.xlsx``, with three sheets:

* **MRSI** -- one row per MRSI acquisition that has a regional fit of the region
  (``<scan>_regional_results_all.csv``, structure == region): the fit's S/N and
  FWHM, the region's tissue mix and size, the quality gate, then every
  metabolite's ratio to tCr and %SD side by side (Core first). Cortical scans
  also carry ``conc_mM_est``; subcortical MRSI is not anchored, so ratios only.
* **SVS** -- one row per single voxel whose tissue composition holds at least
  ``--svs-min`` of the region (``<scan>_svs<N>_composition.csv``): the voxel's
  description, the region fraction and its tissue mix, S/N and FWHM, then every
  metabolite's ratio, water-referenced mM (``conc_mM_af``) and %SD.
* **notes** -- what was selected and how.

The rejected studies are left out, as for every spectral analysis: testcsi23,
38, 48 and 50 (inverted water reference) and testcsi49 (MRSI FOV 240 mm). Rows that failed the spectral-quality gate
are kept, shaded amber, with ``quality_pass`` False. Output holds subject data:
it goes to ``--out`` (default ``~/Desktop/region_tables``), never into git.

    uv run python scripts/regional_tables/region_sheets.py --region put
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import pandas as pd

from mrsi_pipeline.io.config import CORE_METABOLITES

GUI = Path.home() / "Desktop" / "GUI_output"
#: testcsi49 added 2026-10-27 (RH): MRSI FOV 240 mm, not 140 / 160 for its 14x14 / 16x16 arrays.
REJECTED = {"testcsi23", "testcsi38", "testcsi48", "testcsi49", "testcsi50"}
SCAN_RE = re.compile(r"^(testcsi\d+)(?:_(.+))?$")
AMBER = "FFF3CD"


def subject_series(scan: str) -> tuple[str, str]:
    m = SCAN_RE.match(scan)
    return (m.group(1), m.group(2) or "") if m else (scan, "")


def metabolite_order(names) -> list[str]:
    names = list(dict.fromkeys(names))
    core = [m for m in CORE_METABOLITES if m in names]
    return core + [m for m in names if m not in core]


def mrsi_sheet(region: str) -> pd.DataFrame:
    rows = []
    for path in sorted(GUI.glob("testcsi*_regional_results_all.csv")):
        scan = path.name[: -len("_regional_results_all.csv")]
        subject, series = subject_series(scan)
        if subject in REJECTED:
            continue
        t = pd.read_csv(path)
        t = t[t.structure == region]
        if t.empty:
            continue
        first = t.iloc[0]
        row = {"scan": scan, "subject": subject, "series": series,
               "quality_class": first.get("quality_class"), "quality_pass": first.get("quality_pass"),
               "quality_note": first.get("quality_note"),
               "snr": first.get("snr_af"), "fwhm_ppm": first.get("fwhm_af"),
               "n_voxels": first.get("n_voxels"), "effective_voxels": first.get("effective_voxels"),
               "gm_frac": first.get("gm_frac"), "wm_frac": first.get("wm_frac"),
               "csf_frac": first.get("csf_frac")}
        anchored = "conc_mM_est" in t and t["conc_mM_est"].notna().any()
        for r in t.itertuples():
            row[f"{r.metabolite}"] = r.ratio_af
            row[f"{r.metabolite} %SD"] = r.crlb_af
            if anchored:
                row[f"{r.metabolite} mM est"] = getattr(r, "conc_mM_est")
        row["_mets"] = list(t.metabolite)
        rows.append(row)
    return _ordered(rows, ("", " %SD", " mM est"))


def svs_sheet(region: str, min_frac: float) -> pd.DataFrame:
    rows = []
    for comp in sorted(GUI.glob("testcsi*_svs*_composition.csv")):
        m = re.match(r"^(testcsi\d+(?:_\d+)?)_svs(\w+?)_composition\.csv$", comp.name)
        if not m:
            continue
        scan, ident = m.group(1), m.group(2)
        subject, _ = subject_series(scan)
        if subject in REJECTED:
            continue
        frac = {r[0]: r[1] for r in csv.reader(comp.open()) if len(r) >= 2}
        try:
            f_region = float(frac.get(region, 0) or 0)
        except ValueError:
            continue
        if f_region < min_frac:
            continue
        res_path = GUI / f"{scan}_svs_results.csv"
        if not res_path.is_file():
            continue
        res = pd.read_csv(res_path)
        res = res[res.structure == f"svs{ident}"]
        if res.empty:
            continue
        desc = ""
        vox = GUI / f"{scan}_svs_voxels.csv"
        if vox.is_file():
            v = pd.read_csv(vox)
            hit = v[v.structure == f"svs{ident}"]
            desc = hit.iloc[0].series_desc if len(hit) else ""
        first = res.iloc[0]
        num = lambda k: float(frac[k]) if frac.get(k) not in (None, "") else None  # noqa: E731
        row = {"scan": scan, "subject": subject, "voxel": f"svs{ident}", "description": desc,
               f"{region}_frac": f_region,
               "gm_frac": num("gm"), "wm_frac": num("wm"), "csf_frac": num("csf"),
               "box_mm": frac.get("box_mm"), "volume_ml": num("volume_ml"),
               "quality_class": first.get("quality_class"), "quality_pass": first.get("quality_pass"),
               "quality_note": first.get("quality_note"),
               "snr": first.get("snr_af"), "fwhm_ppm": first.get("fwhm_af")}
        for r in res.itertuples():
            row[f"{r.metabolite}"] = r.ratio_af
            row[f"{r.metabolite} mM"] = r.conc_mM_af
            row[f"{r.metabolite} %SD"] = r.crlb_af
        row["_mets"] = list(res.metabolite)
        rows.append(row)
    return _ordered(rows, ("", " mM", " %SD"))


def _ordered(rows: list[dict], suffixes: tuple[str, ...]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    mets = metabolite_order(m for r in rows for m in r["_mets"])
    meta = [k for k in rows[0] if k != "_mets" and not any(
        k == f"{m}{s}" for m in mets for s in suffixes)]
    cols = meta + [f"{m}{s}" for m in mets for s in suffixes if any(f"{m}{s}" in r for r in rows)]
    return pd.DataFrame([{k: r.get(k) for k in cols} for r in rows], columns=cols)


def write(region: str, mrsi: pd.DataFrame, svs: pd.DataFrame, out: Path, min_frac: float) -> Path:
    from openpyxl.styles import Font, PatternFill

    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{region}_lcmodel_fits.xlsx"
    notes = pd.DataFrame({"note": [
        f"Region: {region}. Source: {GUI} (read only).",
        f"MRSI: {len(mrsi)} acquisitions with a regional '{region}' fit "
        "(<scan>_regional_results_all.csv); value = ratio to tCr (ratio_af), %SD = LCModel "
        "CRLB; 'mM est' only where the scan is SVS-anchored (cortical).",
        f"SVS: {len(svs)} single voxels with >= {min_frac:.0%} {region} by their composition "
        "file; value = ratio to tCr, mM = water-referenced, T2-corrected (conc_mM_af).",
        "snr / fwhm_ppm: the LCModel fit's S/N and FWHM for that region or voxel.",
        "Excluded: testcsi23, 38, 48, 50 (rejected: inverted water reference) and testcsi49 (MRSI FOV 240 mm).",
        "Amber rows failed the spectral-quality gate (quality_pass False); values kept.",
        "MRSI recon defaults: HSVD off and per-coil ECC off (smooth ZF-ECC, Fermi 75/40, zero-fill 32). "
        "Scans fit before those defaults changed were refit on 30 Oct 2026.",
        "%SD 999 is LCModel's 'undefined fit' sentinel, not a real CRLB.",
        "Gly+MYO: LCModel's reported sum, with its own %SD from the fit covariance. Fits "
        "made before 17 Oct 2026 were re-run on their own spectra on 23 Oct 2026 to add it "
        "(scripts/regional_tables/add_gly_myo.py); every other value was unchanged. SVS "
        "Gly+MYO mM = Gly mM + MYO mM, each T2-corrected.",
    ]})
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, frame in (("MRSI", mrsi), ("SVS", svs), ("notes", notes)):
            frame.to_excel(xw, index=False, sheet_name=name)
            ws = xw.sheets[name]
            for c in ws[1]:
                c.font = Font(bold=True)
            if name == "notes":
                ws.column_dimensions["A"].width = 120
                continue
            ws.freeze_panes = "B2"
            if "quality_pass" in frame:
                qcol = list(frame.columns).index("quality_pass")
                fill = PatternFill(start_color=AMBER, end_color=AMBER, fill_type="solid")
                for i, ok in enumerate(frame["quality_pass"].tolist(), start=2):
                    if str(ok) == "False":
                        for c in ws[i]:
                            c.fill = fill
                _ = qcol
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--region", required=True, help="structure token, e.g. put, caud, thal, acc")
    ap.add_argument("--svs-min", type=float, default=0.10,
                    help="minimum fraction of the region in a single voxel (default 0.10)")
    ap.add_argument("--out", type=Path, default=Path.home() / "Desktop" / "region_tables")
    a = ap.parse_args()
    mrsi, svs = mrsi_sheet(a.region), svs_sheet(a.region, a.svs_min)
    path = write(a.region, mrsi, svs, a.out.expanduser(), a.svs_min)
    print(f"wrote {path}: MRSI {len(mrsi)} rows x {mrsi.shape[1]} cols, "
          f"SVS {len(svs)} rows x {svs.shape[1]} cols")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
