"""``mrsi-truth``: build the §3.11 ground truth from a study's 9x9 sum.

One command, so the truth a whole bias study rests on is reproducible rather
than the output of a scratch script::

    mrsi-truth --data-dir ~/Desktop/mrsi_data/testcsi_test --out-dir ~/Desktop/truth

Recon settings default to the shipped ones (Fermi 75/40, post-zerofill ECC), so
the truth is built under the conditions the study treats as best. They are
recorded in the manifest beside it, because a truth built under other settings
is a different truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mrsi-truth",
        description="Fit the summed analysed grid and store it as ground truth.",
    )
    p.add_argument("--data-dir", required=True, type=Path,
                   help="Study directory holding the P-file.")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--scan-id", help="Auto-detected when omitted.")
    p.add_argument("--basis", type=Path)
    p.add_argument("--lcmodel", type=Path)
    p.add_argument("--no-fermi", dest="fermi", action="store_false")
    p.add_argument("--no-ecc-zf", dest="ecc_zf", action="store_false",
                   help="Build the truth without post-zerofill ECC.")
    return p


def main(argv: list[str] | None = None) -> int:
    from ..io.config import detect_scan_id, discover_pfile
    from ..lcmodel.control import LCModelControl
    from ..lcmodel.raw import write_raw
    from ..lcmodel.runner import run_control
    from ..lcmodel.tab import parse_tab
    from ..recon.cli import _default_basis, _fermi_kwargs
    from ..recon.ecc import ECCSettings
    from ..recon.recon import reconstruct
    from .coord import read_coord
    from .truth import truth_from_coord

    args = build_parser().parse_args(argv)
    args.fermi_diameter = args.fermi_transition = None  # _fermi_kwargs reads these
    data_dir = args.data_dir.expanduser()
    pfile = discover_pfile(data_dir)
    if not pfile:
        print(f"error: no P-file in {data_dir}", file=sys.stderr)
        return 1
    scan_id = args.scan_id or detect_scan_id(data_dir) or "scan"
    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    from ..recon.fermi import DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT, sage_parameters
    from ..recon.pfile_data import read_layout

    matrix = read_layout(pfile).matrix[0]
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT, matrix)
    result = reconstruct(
        pfile, fermi=args.fermi, fermi_cutoff=cutoff, fermi_kt=kt,
        ecc_zf=ECCSettings(extrapolation="linear") if args.ecc_zf else None,
    )
    # The plain sum of the analysed grid: RH's "9x9 array sum". Unweighted, so
    # every sub-voxel contributes equally and the truth is not shaped by a
    # segmentation that the phantom will not reproduce.
    fid = result.fids().sum(axis=0)
    print(f"# summed {len(result.fids())} sub-voxels of the analysed grid",
          file=sys.stderr)

    basis = args.basis or _default_basis()
    raw = write_raw(out / f"{scan_id}_sum.RAW", fid.astype(np.complex128),
                    f"{scan_id} sum")
    control = LCModelControl(
        basis=basis, raw=raw, title=f"{scan_id} sum n={len(result.fids())}",
        tab=out / f"{scan_id}_sum.tab", csv=out / f"{scan_id}_sum.csv",
        coord=out / f"{scan_id}_sum.COORD", ps=out / f"{scan_id}_sum.PS",
        hzpppm=result.hzppm, deltat=1.0 / result.layout.spectral_width,
        nunfil=result.layout.points,
    )
    control.write(out / f"{scan_id}_sum.CONTROL")
    run_control(control, binary=args.lcmodel)

    tab = parse_tab(control.tab)
    coord = read_coord(control.coord)
    truth = truth_from_coord(coord)

    closure = float(np.abs(coord.metabolite_signal() + coord.composite()
                           - coord.fit).max() / np.abs(coord.fit).max())
    residual = float(np.sqrt((coord.residual() ** 2).mean())
                     / np.abs(coord.fit).max())
    print(f"# fit: FWHM {tab.fwhm_ppm:.3f} ppm, S/N {tab.snr:.0f}, "
          f"{tab.n_knots} spline knots, alphaS {tab.alpha_s:.1e}", file=sys.stderr)
    print(f"# decomposition closes to {closure:.1e} of peak; "
          f"data-fit residual {residual:.3f} rms", file=sys.stderr)

    manifest = {
        "scan_id": scan_id,
        "pfile": str(pfile),
        "n_subvoxels": int(len(result.fids())),
        "recon": {"fermi": bool(args.fermi),
                  "fermi_diameter_pct": DEFAULT_DIAMETER_PCT,
                  "fermi_transition_pct": DEFAULT_TRANSITION_PCT,
                  "ecc_zf": bool(args.ecc_zf)},
        "acquisition": {"hzppm": round(result.hzppm, 6),
                        "spectral_width_hz": result.layout.spectral_width,
                        "points": result.layout.points},
        # The baseline parameterisation this truth was fitted under. A truth
        # from a different knot count is a different truth (~7% on this data).
        "fit": {"fwhm_ppm": tab.fwhm_ppm, "snr": tab.snr,
                "n_knots": tab.n_knots, "alpha_b": tab.alpha_b,
                "alpha_s": tab.alpha_s,
                "decomposition_closure": closure,
                "residual_rms_fraction": residual},
        "ppm_range": [float(coord.ppm[0]), float(coord.ppm[-1])],
        "amplitudes": {k: float(v) for k, v in truth.amplitudes.items()},
        "non_metabolite_components": coord.non_metabolites,
    }
    (out / f"{scan_id}_truth.json").write_text(json.dumps(manifest, indent=2))
    np.savez_compressed(
        out / f"{scan_id}_truth.npz",
        ppm=truth.ppm, composite=truth.composite,
        **{f"unit_{k}": v for k, v in truth.unit_curves.items()},
    )
    print(f"wrote {out / f'{scan_id}_truth.json'}", file=sys.stderr)
    print(f"wrote {out / f'{scan_id}_truth.npz'}", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
