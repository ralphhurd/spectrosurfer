"""``mrsi-mrsinmrs`` — write a study's MRSinMRS checklist as a Word table.

    mrsi-mrsinmrs --study testcsi35
    mrsi-mrsinmrs --write-site-template ~/.config/spectrosurfer/mrsinmrs_site.yaml

One column per acquisition type (reporting/mrsinmrs.py). Items no file records come
from a site profile: --site-profile, else <out-root>/<study>_mrsinmrs_site.yaml, else
~/.config/spectrosurfer/mrsinmrs_site.yaml.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mrsi-mrsinmrs", description=__doc__.split("\n")[0])
    p.add_argument("--study", help="study id, e.g. testcsi35 (its outputs are <study>*_... in --out-root)")
    p.add_argument("--out-root", type=Path, default=Path("~/Desktop/GUI_output"))
    p.add_argument("--data-root", type=Path, default=Path("~/Desktop/MRS_data"),
                   help="raw data, searched for a folder named after the study (header items)")
    p.add_argument("--site-profile", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None,
                   help="output .docx (default <out-root>/<study>_MRSinMRS_<YYYYMMDD>.docx)")
    p.add_argument("--use-selection", action="store_true",
                   help="use the browser builder's saved choices (<out-root>/<study>_mrsinmrs_selection.json): "
                        "columns, the single voxels per SVS column, figures, composition table, methods")
    p.add_argument("--write-site-template", type=Path, metavar="PATH",
                   help="write the commented site-profile template to PATH and stop")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    from ..reporting.mrsinmrs import SITE_TEMPLATE, build
    if a.write_site_template:
        dest = a.write_site_template.expanduser()
        if dest.exists():
            print(f"error: {dest} exists; not overwritten", file=sys.stderr)
            return 2
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(SITE_TEMPLATE)
        print(f"wrote {dest} -- edit the CHECK values", file=sys.stderr)
        return 0
    if not a.study:
        print("error: --study is required", file=sys.stderr)
        return 2
    try:
        from .. reporting.mrsinmrs_docx import write_docx
    except ImportError:
        print("error: needs the 'report' extra: uv sync --extra report", file=sys.stderr)
        return 2
    try:
        sel_voxels = None
        if a.use_selection:
            from ..reporting.mrsinmrs import load_selection
            sel_voxels = load_selection(a.out_root, a.study).get("svs_voxels")
        check = build(a.study, a.out_root, a.data_root, a.site_profile, voxels=sel_voxels)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    from ..reporting import mrsinmrs as mm
    out = a.out or mm.next_docx_path(a.out_root, a.study)
    if a.use_selection:
        sel = mm.load_selection(a.out_root, a.study)
        cand = mm.figure_candidates(check, a.out_root)
        keys = [k for k in sel.get("columns") or [] if check.column(k) is not None] or [c.key for c in check.columns]
        figures = {k: {i: [f for f in cand[k][i] if f["id"] in (sel.get("figures") or {}).get(k, {}).get(i, [])]
                       for i in cand[k]} for k in keys}
        chosen = {v for c in check.columns if c.kind == "SVS" and c.key in keys for v in c.scans}
        comp_vox = [v for v in sel.get("composition") or [] if v in chosen]
        comp = mm.svs_composition_table(a.out_root, a.study, comp_vox) if comp_vox else None
        write_docx(check, out, columns=keys, figures=figures, composition=comp,
                   methods=mm.methods_text(check, keys) if sel.get("methods") else None)
    else:
        keys = [c.key for c in check.columns]
        write_docx(check, out)
    used = [c for c in check.columns if c.key in keys]
    unrec = sum(1 for c in used for (_t, s) in c.values.values() if s == "not recorded")
    print(f"wrote {out}: {len(used)} columns ({', '.join(c.name for c in used)}); "
          f"{unrec} items not recorded", file=sys.stderr)
    for n in check.notes:
        print(f"# {n}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
