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
from datetime import date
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
        check = build(a.study, a.out_root, a.data_root, a.site_profile)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = (a.out or a.out_root.expanduser() / f"{a.study}_MRSinMRS_{date.today():%Y%m%d}.docx")
    write_docx(check, out)
    unrec = sum(1 for c in check.columns for (_t, s) in c.values.values() if s == "not recorded")
    print(f"wrote {out}: {len(check.columns)} columns ({', '.join(c.name for c in check.columns)}); "
          f"{unrec} items not recorded", file=sys.stderr)
    for n in check.notes:
        print(f"# {n}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
