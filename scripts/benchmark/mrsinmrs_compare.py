"""MRSinMRS side by side: MRSpecLAB's table vs SpectroSurfer's checklist (RH, 2026-11-30).

MRSpecLAB fills its MRSinMRS table from the raw-data header (its ``inout/read_header``:
``DataReaders().ge_7`` via spec2nii's GE reader, then ``Table.table_clean`` /
``populate``); run that first with MRSpecLAB's Python (``--mrspeclab-table``, a CSV of its
``Header, SubHeader, MRSinMRS, Values``). Its processing pipeline writes no table for GE
(``load_file`` sets no vendor for a P-file -- it cannot load one), so this stand-alone
reader is its whole GE route.

Ours: ``reporting.mrsinmrs.build`` for the study, the column of the given MRSI scan.
The 58 MRSpecLAB rows are grouped onto the 22 checklist items (Lin et al. 2021).

    uv run --extra report python scripts/benchmark/mrsinmrs_compare.py --study testcsi35 --scan testcsi35_8 \
        --data-root <staged raw> --mrspeclab-table <csv> --out <csv>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

#: checklist item -> MRSpecLAB table rows (its inout/MRSinMRS.csv order)
ROWS = {"1a": [0], "1b": [1], "1c": [2, 3], "1d": [4, 5, 6, 7, 8], "1e": [9], "2a": [10], "2b": [11],
        "2c": [12, 13, 14, 15], "2d": [16, 17, 18], "2e": [24, 25], "2f": [19, 20, 21, 22, 23, 26, 27, 28],
        "2g": [29], "2h": [30, 31, 32], "2i": [33, 34, 35], "3a": [36], "3b": list(range(37, 45)),
        "3c": [45, 46, 47], "3d": [48, 49], "4a": [50, 51], "4b": [52], "4c": [53, 54, 55, 56], "4d": [57]}
#: what MRSpecLAB's value means where it is not what the item asks (checked by hand, testcsi35_8)
NOTES = {
    "1a": "centre frequency in 0.1 Hz units (rhr_rh_ps_mps_freq), not tesla: its Hz->T conversion runs only "
          "when the header has a 'Nucleus' key, which a GE header does not",
    "1c": "header revision (rhr_rh_rdbm_rev), not the scanner software; no model",
    "2a": "series description, as Python bytes (b'...'); no sequence name",
    "2c": "PRESS box edges; no voxel size or volume",
    "2d": "TR in s, TE in ms, no units",
    "2e": "rhr_rh_navs; for MRSI the acquisitions are the phase encodes",
    "2f": "spectral width and points only; no MRSI FOV, matrix or sampling",
}


def ours(study, scan, out_root, data_root):
    from mrsi_pipeline.reporting.mrsinmrs import ROWS as ITEMS, build
    col = build(study, out_root, data_root).column(f"mrsi:{scan}")
    if col is None:
        raise SystemExit(f"no MRSI column for {scan}")
    return {r[1]: (r[0], r[2], *col.values.get(r[1], ("", ""))) for r in ITEMS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--study", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--out-root", type=Path, default=Path("~/Desktop/GUI_output").expanduser())
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--mrspeclab-table", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    theirs = pd.read_csv(a.mrspeclab_table, index_col=0)
    mine = ours(a.study, a.scan, a.out_root, a.data_root)
    rows = []
    for item, idx in ROWS.items():
        section, label, text, source = mine[item]
        vals = []
        for i in idx:
            v = theirs.loc[i, "Values"]
            if isinstance(v, float) and pd.isna(v) or str(v).strip() == "":
                continue
            sub = theirs.loc[i, "MRSinMRS"]
            vals.append(f"{str(sub).strip()}: {v}" if len(idx) > 1 else str(v))
        rows.append(dict(item=item, section=section, label=label,
                         mrspeclab="; ".join(vals), mrspeclab_rows_filled=f"{len(vals)}/{len(idx)}",
                         mrspeclab_note=NOTES.get(item, "") if vals else "",
                         spectrosurfer=text, spectrosurfer_source=source))
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    n_t = (df.mrspeclab != "").sum()
    n_o = (~df.spectrosurfer.isin(["", "not recorded"])).sum()
    print(f"items with a value: MRSpecLAB {n_t}/{len(df)}, SpectroSurfer {n_o}/{len(df)} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
