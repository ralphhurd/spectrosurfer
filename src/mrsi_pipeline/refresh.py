"""``mrsi-refresh`` — rebuild MRSI regional result tables from fits already on disk.

No reconstruction, no refit, no raw data: every fitted scan's regional LCModel
``.tab`` files (``<scan>_regions/<scan>_<region>.tab``) hold every metabolite, and
the existing ``<scan>_regional_results.csv`` holds each region's sub-voxel counts,
tissue composition and acquisition class. From those this writes, per scan:

* ``<scan>_regional_results.csv`` — the reporting (Core) metabolites, as before;
* ``<scan>_regional_results_all.csv`` — every metabolite (what the browser's
  Core / Alternate / All selector reads);
* in both, the no-MM GABA columns when ``mrsi-recon --gaba-fit nomm`` fitted
  them (``<scan>_regions/*_nomm.tab``; :mod:`mrsi_pipeline.lcmodel.gaba_nomm`);
* in both, ``conc_mM_est`` from the session's SVS tCr (cortical scans; see
  :mod:`mrsi_pipeline.quant.anchor`), and the R2*/QSM/SWI columns when
  ``mrsi-megre`` has measured the scan (:mod:`mrsi_pipeline.imaging.inbox`);

both with the spectral-quality gate as flags only. It exists because the gate
used to BLANK a failing region's values (until 2026-09-29): refreshing restores
them and adds the ``_all`` table to studies fitted before it existed.

Passing rows come out identical to the old file; flagged rows get their values
back. A region whose ``.tab`` is missing keeps its old rows untouched.

    uv run mrsi-refresh --output-root ~/Desktop/GUI_output
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .analysis.gates import apply_spectrum_gate
from .io.config import Gates
from .lcmodel.basis_names import read_tab as parse_tab
from .reporting.writer import decimals_for

#: Per-region columns carried over from the existing table (not in the .tab).
_REGION_COLUMNS = ("n_voxels", "effective_voxels", "gm_frac", "wm_frac", "csf_frac")
_QUALITY = ("quality_class", "quality_pass", "quality_note")


def _gate_from(label: str | None) -> tuple[Gates, str | None]:
    """The gate and acquisition class that produced a ``quality_class`` label.

    ``cortical`` / ``subcortical`` -> auto with that class; ``"<c> (forced)"`` ->
    forced; ``unclassified->subcortical`` -> auto, no class; no label -> off.
    """
    if not label or label != label:          # missing / NaN: the gate was off
        return Gates(quality_gate="off"), None
    label = str(label)
    if label.endswith("(forced)"):
        return Gates(quality_gate=label.split()[0]), None
    if label.startswith("unclassified"):
        return Gates(), None
    return Gates(), label


def refresh_scan(out_root: Path, scan_id: str) -> dict:
    """Rebuild one scan's regional tables. Returns a small report."""
    core_path = out_root / f"{scan_id}_regional_results.csv"
    old = pd.read_csv(core_path)
    regions_dir = out_root / f"{scan_id}_regions"
    labels = old["quality_class"] if "quality_class" in old.columns else pd.Series(dtype=object)
    gates, acq_class = _gate_from(labels.iloc[0] if len(labels) else None)
    core_names = list(dict.fromkeys(old["metabolite"]))
    # A metabolite that joined the Core set after this scan was fitted (Gly+MYO,
    # 2026-10-17) enters the core table once its fits carry it, in Core order.
    from .io.config import CORE_METABOLITES
    for i, m in enumerate(CORE_METABOLITES):
        if m in core_names:
            continue
        prev = CORE_METABOLITES[i - 1] if i else None
        core_names.insert(core_names.index(prev) + 1 if prev in core_names else len(core_names), m)

    core_rows, all_rows, kept, missing = [], [], [], []
    for region in dict.fromkeys(old["structure"]):
        meta_row = old[old["structure"] == region].iloc[0]
        meta = {c: meta_row[c] for c in _REGION_COLUMNS if c in old.columns}
        tab_path = regions_dir / f"{scan_id}_{region}.tab"
        if not tab_path.exists():
            missing.append(region)
            kept.append(old[old["structure"] == region])
            continue
        tab = parse_tab(tab_path)
        table = tab.by_metabolite()

        def row(m, entry):
            return {"structure": region, "metabolite": m, "ratio_af": entry.ratio,
                    "crlb_af": entry.pct_sd, "fwhm_af": tab.fwhm_ppm, "snr_af": tab.snr,
                    **meta}
        core_rows += [row(m, table[m]) for m in core_names if m in table]
        all_rows += [row(m, table[m]) for m in tab.metabolites if m in table]

    def finish(rows):
        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        frame = frame.assign(effective_voxels=frame["effective_voxels"].round(
            decimals_for("effective_voxels")))
        frame, _ = apply_spectrum_gate(frame, gates, acq_class)
        return frame

    core = finish(core_rows)
    if kept:        # regions without a .tab keep their old rows (and old columns)
        core = pd.concat([core, *[k.reindex(columns=core.columns) for k in kept]],
                         ignore_index=True) if not core.empty else pd.concat(kept)
    allm = finish(all_rows)
    core.to_csv(core_path, index=False)
    if not allm.empty:
        allm.to_csv(out_root / f"{scan_id}_regional_results_all.csv", index=False)
    # No-MM GABA columns (``mrsi-recon --gaba-fit nomm``), from their .tab files,
    # before the anchor so gaba_nomm_mM_est is rebuilt with conc_mM_est.
    from .lcmodel.gaba_nomm import merge_scan as merge_gaba_nomm
    merge_gaba_nomm(out_root, scan_id)
    from .quant.anchor import anchor_scan
    anchor_note = anchor_scan(out_root, scan_id)
    from .imaging.inbox import merge_scan
    merge_scan(out_root, scan_id)          # R2*/QSM/SWI columns, from the saved sub-voxels
    flagged = int((~core["quality_pass"].astype(bool)).sum()) if "quality_pass" in core else 0
    return {"scan": scan_id, "regions": core["structure"].nunique(),
            "all_metabolites": allm["metabolite"].nunique() if not allm.empty else 0,
            "flagged_rows": flagged, "missing_tab": missing, "anchor": anchor_note}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mrsi-refresh", description=__doc__.split("\n\n")[0])
    p.add_argument("--output-root", type=Path, default=Path.home() / "Desktop" / "GUI_output",
                   help="Output tree to refresh (default ~/Desktop/GUI_output).")
    p.add_argument("--scan", action="append", default=None,
                   help="Only this scan id (repeatable), e.g. testcsi35_8.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_root = args.output_root.expanduser()
    scans = args.scan or sorted(p.name[: -len("_regional_results.csv")]
                                for p in out_root.glob("*_regional_results.csv"))
    for scan in scans:
        r = refresh_scan(out_root, scan)
        extra = f"; no .tab for {', '.join(r['missing_tab'])}" if r["missing_tab"] else ""
        print(f"{r['scan']}: {r['regions']} regions, {r['all_metabolites']} metabolites "
              f"in _all, {r['flagged_rows']} flagged core rows{extra}")
        print(f"  {r['anchor']}")
    print(f"refreshed {len(scans)} scans in {out_root}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
