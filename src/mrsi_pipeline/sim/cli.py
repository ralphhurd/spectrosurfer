"""``mrsi-bias``: run the §3.11 arms as commands rather than as scratch scripts.

Every arm was developed against a truth built by ``mrsi-truth``, so that comes
first::

    mrsi-truth --data-dir ~/Desktop/mrsi_data/testcsi_test --out-dir ~/Desktop/truth
    mrsi-bias grid  --truth ~/Desktop/truth/testcsi53_sum.COORD --out-dir ~/bias
    mrsi-bias arm1  --truth ... --out-dir ~/bias
    mrsi-bias arm2  --truth ... --out-dir ~/bias
    mrsi-bias arm3  --truth ... --out-dir ~/bias --data-dir <study>

``arm3`` needs the study as well, because its independent variable is the
measured field map.

**Defaults reproduce the runs the results in §3.11 come from.** Where an arm's
conclusion depends on a setting the flag exists and the default is the one that
was used, so a re-run reproduces rather than re-explores.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DESCRIPTION = "Run an arm of the §3.11 bias study."


from .phantom import DEFAULT_TAPER_PPM


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mrsi-bias", description=DESCRIPTION)
    subs = parser.add_subparsers(dest="arm", required=True)

    def common(sub, *, replicates: int) -> None:
        sub.add_argument("--truth", required=True, type=Path,
                         help="A .COORD from mrsi-truth.")
        sub.add_argument("--out-dir", required=True, type=Path)
        sub.add_argument("--basis", type=Path)
        sub.add_argument("--lcmodel", type=Path)
        sub.add_argument("--workers", type=int, default=10)
        sub.add_argument("--replicates", type=int, default=replicates,
                         help="Fits per cell. Never run this at 0: a noiseless "
                              "fit lets the spline overfit and invents a "
                              "residual that vanishes at realistic SNR.")
        sub.add_argument("--points", type=int, default=4096)
        sub.add_argument("--spectral-width", type=float, default=5000.0)
        sub.add_argument("--hzppm", type=float, default=127.798625,
                         help="This acquisition's field, not the basis'. ppm is "
                              "the link between the two.")
        sub.add_argument("--taper-ppm", type=float, default=DEFAULT_TAPER_PPM,
                         help="Raised-cosine roll-off at the .COORD's band "
                              "edges, where the baseline is still 11-15%% of "
                              "peak. 0.0 reproduces every run before "
                              "2026-08-08; the default is now 0.06. Pass it "
                              "explicitly whenever two runs must be compared.")
        sub.add_argument("--composite-from", type=Path, metavar="COORD",
                         help="Keep --truth's metabolites but take the non-"
                              "metabolite composite (spline + MM + lipid) from "
                              "this .COORD, at its own size relative to its "
                              "metabolites: one metabolite set against several "
                              "real backgrounds.")
        sub.add_argument("--analytic-composite", action="store_true",
                         help="Replace the .COORD's truncated spline+MM+Lip "
                              "background with a full-band Gaussian-sum fit of "
                              "it. Removes the band-edge step at its source "
                              "instead of tapering round it. NOT comparable to "
                              "runs made without it.")

    grid = subs.add_parser("grid", help="Noise-normalised linewidth x SNR panel "
                                        "for visual QC. Run before believing "
                                        "any arm.")
    common(grid, replicates=1)

    arm1 = subs.add_parser("arm1", help="SNR x linewidth, crossed, two "
                                        "estimators.")
    common(arm1, replicates=8)
    arm1.add_argument("--b0-sd-hz", type=float, default=0.0,
                      help="Per-voxel B0 dispersion. 0 reproduces the published "
                           "arm-1 run; 3.55 (from ECC's own linear term) is "
                           "needed for any ECC comparison to mean anything.")
    arm1.add_argument("--eddy-scale", type=float, default=0.0,
                      help="Eddy-current transient, 1.0 = as measured. Without "
                           "it ECC has nothing to gain and only its cost to pay.")

    arm2 = subs.add_parser("arm2", help="Metabolite titration: slope, curvature, "
                                        "crosstalk (Glu by default; --metabolite GABA).")
    common(arm2, replicates=8)
    arm2.add_argument("--metabolite", default="Glu")
    arm2.add_argument("--scales", type=float, nargs="+", default=None,
                      help="Titration multipliers on the metabolite's reference "
                           "amplitude. Default: the physiological Glu spread "
                           "(0.6-1.5); for GABA a 0.0-3.0 ladder (~0-0.4/tCr at "
                           "this truth), whose near-zero rungs probe detectability.")
    arm2.add_argument("--linewidths", type=float, nargs="+", default=None,
                      help="Voigt input linewidths (ppm). Default (0.03, 0.05). "
                           "With --basis these are reachable down to ~0.02 ppm "
                           "independent of the truth's own linewidth floor.")
    arm2.add_argument("--avg-subvoxels", action="store_true",
                      help="Also fit each of the 25 sub-voxels individually and "
                           "average their ratios (a true within-acquisition "
                           "avg_of_fits, the 'avg25' estimator). 25x the fits, so "
                           "it is off by default -- use it on a targeted low-S/N "
                           "condition to compare against sum5x5 (fit-of-average).")
    arm2.add_argument("--sigmas", type=float, nargs="+", default=None,
                      help="Per-encode noise SDs (relative). Default spans "
                           "single-voxel S/N ~41/22/11/4/2.")

    gates = subs.add_parser("gates", help="Gate selection bias on a uniform "
                                          "phantom: gated minus ungated is the "
                                          "gate's own contribution.")
    common(gates, replicates=8)
    gates.add_argument("--metabolite", default="Glu")
    gates.add_argument("--n-voxels", type=int, default=20)

    csf = subs.add_parser("csf", help="Single-voxel two-compartment sweep: does "
                                     "CSF break the fit, or does displaced "
                                     "water? The real data cannot separate "
                                     "them; this holds one fixed at a time.")
    common(csf, replicates=1)
    csf.add_argument("--fractions", type=float, nargs="+", default=None,
                     help="CSF volume fractions (default 0, 0.12, 0.25, 0.36 — "
                          "0.12 is svs9's measured value and 0.36 is UR3x3's, "
                          "the MRSI region that fits despite MORE CSF).")
    csf.add_argument("--displacements", type=float, nargs="+", default=None,
                     help="Signed water/metabolite offsets in mm (default 0, "
                          "+/-0.56, +/-1.0, 2.0). 0.56 mm is the measured value "
                          "for a 13 mm box at 8 kHz.")
    csf.add_argument("--voxel-mm", type=float, default=13.0)
    csf.add_argument("--target-snr", type=float, default=7.0,
                     help="Calibrated on the clean voxel; 7 matches the real "
                          "single-voxel acquisitions.")
    csf.add_argument("--seeds", type=int, default=2)

    pair = subs.add_parser("pair", help="A matched no-ECC / +ECC pair of LCModel "
                                       "plots from ONE phantom and ONE noise "
                                       "realisation, for putting beside real ones.")
    common(pair, replicates=1)
    pair.add_argument("--linewidth", type=float, default=0.060,
                      help="Simulated Voigt target in ppm — NOT what LCModel "
                           "reports. It under-reports ~18%%, so 0.060 comes back "
                           "as 0.048, which is testcsi53's reported value.")
    pair.add_argument("--sigma", type=float, default=4.2e-3,
                      help="k-space noise as a fraction of the clean maximum.")
    pair.add_argument("--target-snr", type=float,
                      help="Calibrate --sigma to this LCModel S/N on the no-ECC "
                           "condition. Use it to match a real panel.")
    pair.add_argument("--seed", type=int, default=7)
    pair.add_argument("--label", default="testcsi53 truth",
                      help="Stamped into the title after 'SIMULATED phantom,'.")
    pair.add_argument("--scale", metavar="NAME=FACTOR", nargs="*",
                      help="Multiply an input concentration, e.g. Glu=0.8. "
                           "Empty by default and normally should stay so: to "
                           "match a real panel, build its truth under the SAME "
                           "recon condition (mrsi-truth --no-ecc-zf for a "
                           "no-ECC panel) rather than scaling the input.")

    arm3 = subs.add_parser("arm3", help="Bias vs local shim quality over the "
                                        "nine 3x3 blocks.")
    common(arm3, replicates=6)
    arm3.add_argument("--data-dir", required=True, type=Path,
                      help="The study, for its field map.")
    arm3.add_argument("--exam", help="Exam number, e.g. 32599. Auto-detected "
                                     "when omitted. Not the scan id.")

    cal = subs.add_parser("calibration", help="Monte Carlo %%SD calibration: is "
                          "LCModel's reported SD honest after each processing arm "
                          "(no ECC, nominal-grid ECC, post-ZF ECC brick/smooth, "
                          "apodisation, truncation)?")
    common(cal, replicates=200)
    cal.add_argument("--linewidth", type=float, default=0.05,
                     help="Voigt input linewidth, ppm (default 0.05, the in-vivo median).")
    cal.add_argument("--target-snr", type=float, default=8.0,
                     help="Centre-voxel LCModel S/N the noise is calibrated to "
                          "(default 8, the study's typical sub-voxel).")
    cal.add_argument("--sigma", type=float,
                     help="Relative k-space noise SD; skips the S/N calibration. "
                          "Pass the value a previous run reported to repeat it.")
    cal.add_argument("--voxels", type=int, choices=(3, 5, 7, 9), default=3,
                     help="Per-voxel fits over the centre NxN (default 3). The "
                          "summed 3x3/5x5/7x7 are always fitted. 7 is ~4x the cost.")
    cal.add_argument("--eddy-scale", type=float, default=1.0,
                     help="Eddy transient, x the measured spread (default 1).")
    cal.add_argument("--b0-sd-hz", type=float, default=2.21,
                     help="Between-sub-voxel B0 SD, Hz (default 2.21, testcsi53).")
    cal.add_argument("--arms", nargs="+",
                     help="Subset of arms to run (default all).")
    cal.add_argument("--keep-fits", action="store_true",
                     help="Keep every LCModel .RAW/.CONTROL/.tab (large).")
    cal.add_argument("--summarise-only", action="store_true",
                     help="Rescore an existing calibration_fits.csv in --out-dir.")
    cal.add_argument("--intravoxel-field", action="store_true",
                     help="Build the phantom on a 4x grid with a continuous B0 field "
                          "(same between-voxel SD), so field variation INSIDE a "
                          "voxel exists. Needed for kirchner_true and for any test "
                          "of what an overdiscrete correction can do.")
    cal.add_argument("--kinds", nargs="+",
                     help="Recon kinds for --noise-structure (default none zf_brick "
                          "zf_smooth; add kirchner_nob0 kirchner_water kirchner_true).")
    cal.add_argument("--multicoil", type=Path, metavar="TEMPLATE",
                     help="Build the phantom per channel from this study's (or "
                          "P-file's) array: its sensitivities, from the residual "
                          "water, and its measured noise covariance. Runs the real "
                          "coil stage (per-coil ECC, prewhitening); default arms "
                          "become the mc_* set. Implies --intravoxel-field.")
    cal.add_argument("--no-hsvd", dest="hsvd", action="store_false",
                     help="Skip the HSVD water removal before fitting (the residual "
                          "water stays in), to isolate its effect. Pass --sigma from "
                          "the HSVD run so the noise is the same.")
    cal.add_argument("--coil-freq-sd-hz", type=float, default=0.0, metavar="HZ",
                     help="Multi-coil: per-coil frequency disagreement beyond the "
                          "sensitivity weighting (half per channel, half smooth in "
                          "space). Real cortical scans: at most ~0.25 Hz "
                          "(multicoil.COIL_FREQ_SD_HZ). Default 0.")
    cal.add_argument("--csf-fraction", type=Path, metavar="PERCENTAGES",
                     help="A study's *_percentages_csf.txt: split the multi-coil "
                          "object into tissue and a CSF water pool (stage B of "
                          "docs/multicoil-study.md). Use with --voxels 9.")
    cal.add_argument("--suppression", choices=("default", "csf_null"), default="default",
                     help="Residual water per pool: the default VAPOR, or the "
                          "CSF-null train (troy 9/18 measured doses).")
    cal.add_argument("--csf-jitter", type=float, default=0.0, metavar="RAD",
                     help="SD of a per-phase-encode random phase on the CSF pool "
                          "(pulsation), new each draw.")
    cal.add_argument("--motion-map", type=Path, metavar="PERCENTAGES",
                     help="A *_percentages_<token>.txt (e.g. subcort) marking the "
                          "moving tissue compartment (Greitz 1992: deep GM and "
                          "brainstem move, the periphery does not). Multi-coil only.")
    cal.add_argument("--deep-jitter", type=float, default=0.0, metavar="RAD",
                     help="SD of the per-encode phase on the moving compartment. "
                          "Measured excess in thalamus/insula SVS: ~0.068 rad "
                          "(multicoil.DEEP_JITTER_RAD).")
    cal.add_argument("--global-jitter", type=float, default=0.0, metavar="RAD",
                     help="SD of a per-encode phase on everything (head motion or "
                          "global B0). Cortical SVS: ~0.073 rad "
                          "(multicoil.GLOBAL_JITTER_RAD).")
    cal.add_argument("--noise-structure", action="store_true",
                     help="Mechanism test instead: measure the noise each recon "
                          "leaves (sub-voxel correlation by FID window, summed "
                          "variance, spectral-point correlation). No LCModel. "
                          "Needs --sigma or runs the S/N calibration first.")
    return parser


def _load(args):
    from ..recon.cli import _default_basis
    from .basis import read_basis
    from .coord import read_coord
    from .truth import truth_from_coord

    truth = truth_from_coord(read_coord(args.truth.expanduser()))
    if getattr(args, "composite_from", None):
        from .truth import composite_from
        truth = composite_from(truth, truth_from_coord(read_coord(
            args.composite_from.expanduser())))
        print(f"# composite from {args.composite_from}", file=sys.stderr)
    if getattr(args, "analytic_composite", False):
        from .truth import analytic_composite
        truth = analytic_composite(truth, points=args.points,
                                   dwell=1.0 / args.spectral_width,
                                   hzppm=args.hzppm)
        print("# composite replaced by a full-band analytic fit", file=sys.stderr)
    basis_path = (args.basis or _default_basis()).expanduser()
    return truth, basis_path, read_basis(basis_path)


def _field_map(args):
    """The measured map, on the analysed sub-voxel grid."""
    from ..imaging.dicom import load_b0map
    from ..imaging.discover import detect_exam, discover_exam_inputs
    from ..imaging.pfile import read_mrsi_geometry
    from ..imaging.phase_stats import phase_stats

    data_dir = args.data_dir.expanduser()
    # The *exam number* (32599), not the scan id (testcsi53) — different things,
    # and detect_scan_id returns the wrong one for this lookup.
    exam = args.exam or detect_exam(data_dir)
    if not exam:
        raise SystemExit(
            f"error: could not detect an exam number in {data_dir}; pass --exam")
    inputs = discover_exam_inputs(data_dir, exam)
    if not inputs.phase:
        raise SystemExit(f"error: no phase map found under {data_dir}")
    geometry = read_mrsi_geometry(inputs.pfile)
    phase, magnitude = load_b0map(inputs.phase)
    table = phase_stats(geometry, phase, magnitude=magnitude)
    rows = table[table.level != "3x3"]
    # sd_hz from phase_stats is sampled over the *analysed* 5 mm cell; the
    # phantom broadens acquired 10 mm voxels, over which a gradient spreads
    # further. See acquired_field_stats — worth 1.21x on this study.
    from .arm3 import acquired_field_stats

    return rows.mean_hz.values, acquired_field_stats(geometry, phase, magnitude)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "replicates", 1) < 1:
        print("error: --replicates must be at least 1; a noiseless fit is not "
              "a null test, it is the spline overfitting", file=sys.stderr)
        return 2

    truth, basis_path, basis = _load(args)
    out = args.out_dir.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    shared = dict(taper_ppm=args.taper_ppm, points=args.points, dwell=1.0 / args.spectral_width,
                  hzppm=args.hzppm)

    if args.arm == "grid":
        from .display import phantom_grid, render_phantom_grid

        data = phantom_grid(truth, basis=basis, **shared)
        path = render_phantom_grid(data, out / "phantom_grid.png")
        print(f"wrote {path}", file=sys.stderr)
        return 0

    if args.arm == "arm1":
        from .arm1 import knot_branch_check, run_arm1, write_cells

        cells = run_arm1(truth, out / "fits", basis_path=basis_path,
                         basis=basis, replicates=args.replicates,
                         workers=args.workers, lcmodel=args.lcmodel,
                         b0_sd_hz=args.b0_sd_hz, eddy_scale=args.eddy_scale,
                         **shared)
        path = write_cells(cells, truth, out / "arm1_results.csv")
        for warning in knot_branch_check(cells):
            print(f"warning: {warning}", file=sys.stderr)

    elif args.arm == "arm2":
        from .arm2 import run_arm2, write_points

        overrides = {}
        if args.scales is not None:
            overrides["scales"] = tuple(args.scales)
        if args.linewidths is not None:
            overrides["linewidths"] = tuple(args.linewidths)
        if args.sigmas is not None:
            overrides["sigmas"] = tuple(args.sigmas)
        points = run_arm2(truth, out / "fits", basis_path=basis_path,
                          basis=basis, metabolite=args.metabolite,
                          replicates=args.replicates, workers=args.workers,
                          lcmodel=args.lcmodel, avg_subvoxels=args.avg_subvoxels,
                          **overrides, **shared)
        path = write_points(points, out / "arm2_results.csv", args.metabolite)

    elif args.arm == "csf":
        from .svs_csf import (DEFAULT_DISPLACEMENTS, DEFAULT_FRACTIONS,
                              run_csf, to_frame)

        def report(done, total, tag):
            print(f"# [{done}/{total}] {tag}", file=sys.stderr)

        cells = run_csf(
            truth, out, basis_path=basis_path,
            points=args.points, dwell=1.0 / args.spectral_width,
            hzppm=args.hzppm,
            fractions=tuple(args.fractions or DEFAULT_FRACTIONS),
            displacements=tuple(args.displacements or DEFAULT_DISPLACEMENTS),
            seeds=args.seeds, target_snr=args.target_snr,
            voxel_mm=args.voxel_mm, lcmodel=args.lcmodel, progress=report)
        frame = to_frame(cells, truth)
        path = out / "svs_csf_results.csv"
        frame.to_csv(path, index=False)

    elif args.arm == "pair":
        from .illustrate import DEFAULT_SCALE, illustrate_pair

        if args.scale is None:
            scale = DEFAULT_SCALE
        else:
            scale = {k: float(v) for k, _, v in
                     (s.partition("=") for s in args.scale)}
        results = illustrate_pair(
            truth, out, basis_path=basis_path, basis=basis,
            linewidth_ppm=args.linewidth, sigma=args.sigma,
            target_snr=args.target_snr, seed=args.seed, scan_label=args.label,
            scale=scale, lcmodel=args.lcmodel, **shared)
        # The truth line must carry the scaling, or it reports a composition the
        # phantom was never built from.
        scaled = truth.scaled_amplitudes(scale)
        denominator = scaled["Cre"] + scaled["PCr"]
        watch = ("Cre", "Glu", "NAA", "Glu+Gln")
        def _truth(name):
            if name == "Glu+Gln":
                return (scaled["Glu"] + scaled["Gln"]) / denominator
            return scaled.get(name, 0.0) / denominator
        print("      truth " + "  ".join(f"{m} {_truth(m):.3f}" for m in watch),
              file=sys.stderr)
        for r in results:
            print(f"{r.label:>11}: S/N {r.snr:>3.0f} FWHM {r.fwhm_ppm:.3f} "
                  f"knots {r.n_knots:>3} | "
                  + "  ".join(f"{m} {r.ratios.get(m, float('nan')):.3f}" for m in watch),
                  file=sys.stderr)
            print(f"wrote {r.pdf}", file=sys.stderr)
        return 0

    elif args.arm == "gates":
        from .arm1 import truth_ratios
        from .gates import run_gates, write_gate_table

        fits = run_gates(truth, out / "fits", basis_path=basis_path,
                         basis=basis, metabolite=args.metabolite,
                         replicates=args.replicates, n_voxels=args.n_voxels,
                         workers=args.workers, lcmodel=args.lcmodel, **shared)
        path = write_gate_table(fits, truth_ratios(truth)[args.metabolite],
                                out / "gate_selection.csv")

    elif args.arm == "calibration":
        return _calibration(args, truth, basis_path, basis, out)

    else:
        from .arm3 import run_arm3, write_blocks

        mean_hz, sd_hz = _field_map(args)
        results = run_arm3(truth, out / "fits", basis_path=basis_path,
                           basis=basis, mean_hz=mean_hz, sd_hz=sd_hz,
                           replicates=args.replicates, workers=args.workers,
                           lcmodel=args.lcmodel, **shared)
        path = write_blocks(results, truth, out / "arm3_results.csv")

    print(f"wrote {path}", file=sys.stderr)
    return 0


def _multicoil_kwargs(args, out) -> dict:
    """The template's array model (cached beside the output) and its header."""
    from ..imaging.pfile import read_mrsi_geometry
    from ..recon.pfile_data import read_layout
    from .multicoil import coil_model

    template = args.multicoil.expanduser()
    if template.is_dir():
        from ..io.config import discover_pfile
        found = discover_pfile(template)
        if not found:
            raise SystemExit(f"error: no P-file found under {template}")
        template = Path(found)
    layout = read_layout(template)
    if (layout.points, layout.spectral_width) != (args.points, args.spectral_width):
        raise SystemExit(f"error: the template has {layout.points} points at "
                         f"{layout.spectral_width:g} Hz; pass --points/--spectral-width "
                         f"to match")
    coils = coil_model(template, cache=out.parent / f"coil_model_{template.stem}.npz")
    print(f"# multi-coil: {coils.n_coils} channels from {template.name}", file=sys.stderr)
    return dict(coils=coils, layout=layout, geometry=read_mrsi_geometry(template))


def _calibration(args, truth, basis_path, basis, out) -> int:
    import time

    from . import calibration as cal

    truth_ratio = cal.scored_truth(truth)
    fits_csv = out / "calibration_fits.csv"
    if args.summarise_only:
        fits = cal.read_fits(fits_csv)
    else:
        arms = cal.MC_ARMS if args.multicoil else cal.DEFAULT_ARMS
        if args.arms:
            unknown = set(args.arms) - {a.name for a in cal.ARMS}
            if unknown:
                print(f"error: unknown arm(s) {sorted(unknown)}; known: "
                      f"{[a.name for a in cal.ARMS]}", file=sys.stderr)
                return 2
            arms = tuple(a for a in cal.ARMS if a.name in args.arms)
        started = time.time()
        dwell = 1.0 / args.spectral_width
        mc = _multicoil_kwargs(args, out) if args.multicoil else {}
        if mc and args.coil_freq_sd_hz:
            mc["coil_freq_sd_hz"] = args.coil_freq_sd_hz
        if args.csf_fraction:
            if not mc:
                print("error: --csf-fraction needs --multicoil", file=sys.stderr)
                return 2
            from .multicoil import csf_map
            mc.update(csf_fraction=csf_map(args.csf_fraction.expanduser()),
                      suppression=args.suppression, pool_jitter_rad=args.csf_jitter)
        if args.motion_map or args.global_jitter:
            if not mc:
                print("error: tissue motion needs --multicoil", file=sys.stderr)
                return 2
            from .multicoil import csf_map
            if args.motion_map:
                mc.update(motion_fraction=csf_map(args.motion_map.expanduser()),
                          deep_jitter_rad=args.deep_jitter)
            mc["global_jitter_rad"] = args.global_jitter
        setup = cal.build_setup(truth, basis=basis, points=args.points, dwell=dwell,
                                hzppm=args.hzppm, linewidth_ppm=args.linewidth,
                                eddy_scale=args.eddy_scale, b0_sd_hz=args.b0_sd_hz,
                                taper_ppm=args.taper_ppm,
                                intravoxel_field=args.intravoxel_field or bool(mc),
                                hsvd=args.hsvd, **mc)
        print(f"# phantom: {args.linewidth:g} ppm, water {setup.meta['water_ratio']:.1f}x, "
              f"eddy x{args.eddy_scale:g}, B0 SD {args.b0_sd_hz:g} Hz", file=sys.stderr)
        if args.noise_structure:
            sigma = args.sigma
            if sigma is None:
                sigma, _ = cal.choose_sigma(setup, basis_path=basis_path,
                                            work=out / "sigma_pilot", lcmodel=args.lcmodel,
                                            target_snr=args.target_snr,
                                            workers=min(args.workers, 4))
            default_kinds = (("mc_none", "mc_default", "mc_pcoff", "mc_ecc64")
                             if args.multicoil else ("none", "zf_brick", "zf_smooth"))
            rows = cal.noise_structure(setup, sigma=sigma, replicates=args.replicates,
                                       kinds=tuple(args.kinds or default_kinds),
                                       workers=min(args.workers, 8))
            path = cal.write_summary(rows, out / "noise_structure.csv")
            for r in rows:
                print(f"  {r['kind']:9s} {r['window_ms']:>9s} ms  adjacent r "
                      f"{r['adjacent_corr']:+.3f}  sum var gain {r['sum_variance_gain']:5.2f}"
                      f"  sum var rel {r['sum_variance_rel']:.3f}  spectral lag-1 "
                      f"{r['spectral_lag1']:+.3f}", file=sys.stderr)
            print(f"wrote {path}", file=sys.stderr)
            return 0
        pilot = out / "sigma_pilot"
        if args.sigma is None:
            sigma, snr = cal.choose_sigma(setup, basis_path=basis_path, work=pilot,
                                          lcmodel=args.lcmodel, target_snr=args.target_snr,
                                          workers=min(args.workers, 4))
        else:
            sigma, snr = args.sigma, float("nan")
        version = cal.lcmodel_version(pilot) if pilot.is_dir() else None
        print(f"# noise sigma {sigma:.4g} (relative) -> centre-voxel S/N {snr:.1f}",
              file=sys.stderr)

        def report(done, total):
            if done == 1 or done % max(total // 20, 1) == 0 or done == total:
                el = time.time() - started
                print(f"# [{done}/{total}] {el / 60:.1f} min", file=sys.stderr)

        fits = cal.run_calibration(setup, out, basis_path=basis_path, sigma=sigma,
                                   replicates=args.replicates, voxels=args.voxels,
                                   arms=arms, workers=args.workers, lcmodel=args.lcmodel,
                                   keep_fits=args.keep_fits, progress=report)
        cal.write_fits(fits, fits_csv)
        cal.write_manifest(out / "calibration_manifest.json", setup, sigma=sigma, snr=snr,
                           replicates=args.replicates, voxels=args.voxels, arms=arms,
                           basis_path=basis_path, lcmodel=args.lcmodel, started=started,
                           fits=fits, version=version,
                           extra=dict(truth=str(args.truth),
                                      composite_from=(str(args.composite_from)
                                                      if args.composite_from else None)))
        print(f"wrote {fits_csv}", file=sys.stderr)
    rows = cal.summarise(fits, truth_ratio, nominal_fwhm_ppm=args.linewidth)
    if not rows:
        print("# no summary: every metabolite has fewer than 3 usable draws",
              file=sys.stderr)
        return 0
    path = cal.write_summary(rows, out / "calibration_summary.csv")
    fig = cal.plot_summary(rows, out / "calibration_sum5x5.png")
    print(f"wrote {path}\nwrote {fig}", file=sys.stderr)
    for r in rows:
        if r["estimator"] == "sum5x5" and r["metabolite"] in ("NAA+NAAG", "Cre+PCr", "Glu",
                                                                "GPC+Pch", "MYO"):
            # Absolute SDs (concentration units) are the comparison across arms;
            # %SD divides by each arm's own, possibly biased, mean.
            print(f"  {r['arm']:13s} {r['metabolite']:9s} calibration {r['calibration']:.3f} "
                  f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  SD reported {r['reported_sd']:.3g}"
                  f" / true {r['empirical_sd']:.3g}  (mean {r['mean_conc']:.3g})  "
                  f"bias {r['bias_vs_truth_pct']:+.1f} %", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
