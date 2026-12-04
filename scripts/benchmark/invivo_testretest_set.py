"""A test-retest pair of measured regional spectra as a benchmark "set" (RH, 2026-12-04).

The fitter harnesses (``mrspeclab_run.py six-ways``, ``osprey_six_ways_components.m``,
``abfit_six_ways.R`` + ``abfit_curves.R``, ``export_six_ways.py``) read a set folder: a
``benchmark_manifest.json`` and, per condition, ``noiseless.RAW`` with its draws. This
writes one condition per session, the measured spectrum standing in for the "noiseless"
one (and a single "draw", ``r000``, identical to it, which the harnesses require), so all
four fitters see the same summed regional spectrum SpectroSurfer fitted. There is no
truth: the figure (``testretest_decomposition_figure.py``) compares test with retest.

The SpectroSurfer fit is redone here with the session's own regional control, unchanged
except that it writes the .COORD (the component curves).

    uv run --extra imaging python scripts/benchmark/invivo_testretest_set.py \\
        --pair testcsi26_8 testcsi35_8 --region acc
    # -> ~/Desktop/ideal_ref/testretest_<region>_<a>_<b>/
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ideal_ref"))
import ideal_reference as ir  # noqa: E402

GUI = Path("~/Desktop/GUI_output").expanduser()
IDEAL = Path("~/Desktop/ideal_ref").expanduser()


def session_tag(scan: str) -> str:
    """testcsi26_8 -> 26 (the condition name may hold one underscore only)."""
    m = re.match(r"testcsi(\d+)", scan)
    return m.group(1) if m else re.sub(r"\W", "", scan)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", nargs=2, required=True, metavar=("TEST", "RETEST"))
    ap.add_argument("--region", default="acc")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pin-degppm", type=float, metavar="DEG_PER_PPM",
                    help="also write <out>_degppm<value>: the same spectra refitted by LCModel with the "
                         "first-order phase fixed at one protocol-wide value (zero-order left free). The "
                         "first-order phase is set by acquisition timing, the same every session; left free "
                         "it trades with the spline. Use one value for every session (the cohort mean), "
                         "never one taken from the pair itself, which would borrow the retest for the test")
    a = ap.parse_args()
    out = (a.out or IDEAL / f"testretest_{a.region}_{a.pair[0]}_{a.pair[1]}").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    conds = []
    for role, scan in zip(("test", "retest"), a.pair):
        src = GUI / f"{scan}_regions" / f"{scan}_{a.region}"
        if not Path(f"{src}.RAW").is_file():
            raise SystemExit(f"no {a.region} regional spectrum for {scan}: {src}.RAW")
        tmpl = Path(f"{src}.CONTROL").read_text()
        orig = ir.parse_tab(f"{src}.tab")
        fw = f"fwhm{orig.fwhm_ppm:.3f}"
        bg = f"{a.region}{session_tag(scan)}"
        cond = f"{bg}_{fw}"
        d = out / bg / fw
        d.mkdir(parents=True, exist_ok=True)
        tabs = {}
        for stem in ("noiseless", "r000"):
            shutil.copyfile(f"{src}.RAW", d / f"{stem}.RAW")
            tabs[stem] = ir.run(ir.edit(tmpl, d / stem, f"{scan} {a.region} ({role})", truth=False),
                                d / stem, pdf=False)
        # the refit must reproduce the pipeline's own fit (only LCOORD/FILCOO were added)
        for c in orig.concentrations:
            new = tabs["noiseless"].by_metabolite()[c.metabolite].concentration
            if abs(new - c.concentration) > 1e-3 * max(abs(c.concentration), 1e-6):
                raise SystemExit(f"{scan} {c.metabolite}: refit {new} != pipeline {c.concentration}")
        conds.append(dict(
            condition=cond, background=f"{scan} {a.region} ({role}), measured", role=role, scan=scan,
            target_fwhm_ppm=None, lcmodel_fwhm_ppm=orig.fwhm_ppm, mean_lcmodel_snr=orig.snr,
            n_draws=1, noise_sigma_per_point=None,
            noise_seeds="none: the measured spectrum (r000 = the same spectrum, for the harnesses)",
            folder=f"{bg}/{fw}", noiseless_fid="noiseless.RAW (the measured regional sum)",
            draw_fids="r000.RAW (identical)", lcmodel_control=f"r000.CONTROL (the {scan} {a.region} "
            "regional control, + .COORD)", n_points=4096))
        print(f"{role}: {scan} -> {cond}  FWHM {orig.fwhm_ppm} S/N {orig.snr}")
    man = dict(
        description=(f"Test-retest {a.region.upper()} regional spectra {a.pair[0]} / {a.pair[1]} "
                     "(same volunteer), exported for the four-fitter separation benchmark. "
                     "No truth; each condition is one measured spectrum."),
        truth_coord=None, truth_ratio_to_tcr=None, truth_tcr_mM=None,
        basis="slaser_30ms_37c_no_mm_pol_Oct_22.basis (LCModel .basis)",
        acquisition=dict(sequence="slaser_cni", te_ms=30, tr_ms=2000, n_points=4096,
                         dwell_s=0.0002, format="LCModel .RAW (complex FID)"),
        conditions=conds)
    (out / "benchmark_manifest.json").write_text(json.dumps(man, indent=1))
    print(out)
    if a.pin_degppm is not None:
        pin_degppm(out, conds, a.pin_degppm)
    return 0


def phase(tab: Path) -> tuple[float, float]:
    """LCModel's fitted zero- and first-order phase (deg, deg/ppm) from the .tab."""
    m = re.search(r"Ph:\s*(-?[\d.]+)\s*deg\s+(-?[\d.]+)\s*deg/ppm", tab.read_text())
    return float(m.group(1)), float(m.group(2))


def pin_degppm(out: Path, conds: list[dict], degppm: float) -> Path:
    """Refit both sessions with DEGPPM fixed at ``degppm`` (DEGZER free), into ``<out>_degppm<v>``."""
    pin = f" DEGPPM= {degppm}\n SDDEGP= 0.001\n $END"
    dst = out.with_name(f"{out.name}_degppm{degppm:g}")
    for c in conds:
        d, o = out / c["folder"], dst / c["folder"]
        o.mkdir(parents=True, exist_ok=True)
        for stem in ("noiseless", "r000"):
            shutil.copyfile(d / f"{stem}.RAW", o / f"{stem}.RAW")
            t = (d / f"{stem}.CONTROL").read_text().replace(str(d), str(o))
            t = re.sub(r"^\s*(DEGZER|SDDEGZ|DEGPPM|SDDEGP)\s*=.*\n", "", t, flags=re.M | re.I)
            t = re.sub(r"^\s*\$END\s*$", pin, t, flags=re.M)
            ir.run(t, o / stem, pdf=False)
    shutil.copyfile(out / "benchmark_manifest.json", dst / "benchmark_manifest.json")
    print(f"first-order phase fixed at {degppm} deg/ppm (sessions {[phase(out / c['folder'] / 'noiseless.tab') for c in conds]}) -> {dst}")
    return dst

if __name__ == "__main__":
    raise SystemExit(main())
