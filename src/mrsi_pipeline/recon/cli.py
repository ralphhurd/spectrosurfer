"""``mrsi-recon``: GE P-file to per-ROI results, without an external LCModel CSV.

Runs the whole chain in one command::

    P-file -> recon -> per-sub-voxel .RAW -> LCModel -> study CSV -> ROI results

The study CSV it writes is the same file the legacy path consumes, so a study
processed this way drops into the rest of the pipeline unchanged. What it adds is
provenance: every recon parameter is recorded, and the ROI results carry a
**measured** independent-sample count rather than one inferred from the zero-fill
ratio (see :mod:`mrsi_pipeline.recon.neff`).

The legacy path stays available — ``mrsi-pipeline`` still reads an existing CSV —
which is what makes the two comparable (``docs/recon-plan.md`` §3.9).

**On Col/Row labels.** They are cosmetic. ``mask_value`` — the key everything
joins on — is ``(row - row_min) * n_cols + (col - col_min) + 1``, so it depends
only on the raster *order*, not on where the labels start. Writing 12..20 or
13..21 gives byte-identical ROI results (verified). The output therefore uses the
acquisition's own isocenter, 16, and ``--label-center`` exists only to match some
other export's numbering. What must match the segmentation is the ordering, and
that is guarded by the grid-shape cross-check against the P-file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .fermi import DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT
from .water_removal import (
    DEFAULT_CUTOFF_HZ as WATER_DEFAULT_CUTOFF_HZ,
    DEFAULT_FIT as WATER_DEFAULT_FIT,
    DEFAULT_ORDER as WATER_DEFAULT_ORDER,
)
from ..cli.help_format import NoHyphenBreak


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        formatter_class=NoHyphenBreak,
        prog="mrsi-recon",
        description="Reconstruct and fit a study from its GE P-file.",
    )
    from .. import __version__
    p.add_argument("--version", action="version",
                   version=f"mrsi-recon {__version__}",
                   help="Print the pipeline version and exit. Output trees "
                        "record it too, in the recon manifest, because 0.9.0 "
                        "re-baselined every fitted number.")
    src = p.add_argument_group("inputs")
    src.add_argument("--data-dir", required=True, type=Path,
                     help="Study directory: the P-file and segmentation .txt files.")
    src.add_argument("--series", type=int,
                     help="Which MRSI series to reconstruct, when the study "
                          "holds more than one. They are NOT distinguishable "
                          "by filename, matrix or box, so the run prints what "
                          "it chose and what else was there. With several "
                          "series the scan id gains a _<series> suffix so the "
                          "outputs cannot overwrite each other.")
    src.add_argument("--pfile", type=Path,
                     help="GE P-file. Auto-discovered from --data-dir when omitted.")
    src.add_argument("--scan-id", help="Scan id prefix. Auto-detected when omitted.")
    src.add_argument("--out-dir", type=Path,
                     help="Output root (default: ~/Desktop/GUI_output).")

    rc = p.add_argument_group("recon")
    rc.add_argument("--spatial", choices=("fermi", "kirchner"), default="fermi",
                    help="Spatial path after coil combination. 'fermi' (default): "
                         "Fermi k-space filter, zero-fill, post-ZF ECC. 'kirchner': "
                         "overdiscrete B0-corrected reconstruction (Kirchner MRM "
                         "2017): zero-fill to a finer grid, align every fine "
                         "sub-voxel by its B0, combine with a Gaussian target SRF "
                         "(PSF matched to Fermi 75/40 by default), then brick-"
                         "reference ECC on the output. See docs/overdiscrete.md.")
    rc.add_argument("--od-factor", type=int, default=4, metavar="N",
                    help="Kirchner: fine grid = N x the acquired matrix (default 4).")
    rc.add_argument("--srf-fwhm-mm", type=float, default=None, metavar="MM",
                    help="Kirchner: target SRF FWHM in mm (default: match the "
                         "Fermi 75/40 PSF).")
    rc.add_argument("--b0-source", choices=("water", "map", "ecc"), default="water",
                    help="Kirchner: per-sub-voxel B0 from the residual water "
                         "(default; no extra scan) or the study's HOS field map "
                         "(sign and offset fitted against the water). 'ecc': "
                         "full brick ECC on every fine sub-voxel instead of a "
                         "frequency (the zero-fill-to-64-then-ECC comparison).")
    rc.add_argument("--od-ecc-reference", choices=("brick", "smooth", "poly", "poly_eddy"),
                    default="brick",
                    help="Kirchner: ECC reference for the output ECC and for "
                         "--b0-source ecc's fine-grid ECC (default brick, as every "
                         "earlier run). 'smooth' avoids the brick-wall low-pass's "
                         "phase discontinuity. Per-coil ECC follows --ecc-reference as before.")
    rc.add_argument("--zerofill", type=int, default=None, metavar="N",
                    help="Recon grid size, N x N (default 32 for every study). The "
                         "header's rhr_rh_user4 is recorded but not used: testcsi23 "
                         "asks for 64. Segment with the same value (mrsi-segment "
                         "--zerofill), or tissue fractions sit on another grid.")
    rc.add_argument("--no-fermi", dest="fermi", action="store_false",
                    help=f"Disable the k-space Fermi filter (on by default at "
                         f"{DEFAULT_DIAMETER_PCT:.0f}/{DEFAULT_TRANSITION_PCT:.0f}). "
                         f"It trades spatial resolution for SNR; see the module "
                         f"docs for the measured trade.")
    rc.add_argument("--fermi-diameter", type=float, default=DEFAULT_DIAMETER_PCT,
                    help=f"Fermi diameter as %% of the acquired matrix (SAGE "
                         f"convention; the 50%% point). Default "
                         f"{DEFAULT_DIAMETER_PCT:.0f}.")
    rc.add_argument("--fermi-transition", type=float,
                    default=DEFAULT_TRANSITION_PCT,
                    help=f"Fermi transition width as %% of the matrix, measured "
                         f"90%%->10%%. Default {DEFAULT_TRANSITION_PCT:.0f} — a "
                         f"sharp transition barely suppresses the sidelobes that "
                         f"cause distant bleed.")
    rc.add_argument("--fermi-legacy", action="store_true",
                    help="Reproduce the MATLAB's as-written filter, which divides "
                         "by kt outside the exponential. Byte-exact reproduction "
                         "of prior analyses only — it is a different filter from "
                         "the one the MATLAB's parameters describe (see "
                         "--fermi-matlab), so do not use it as a comparison arm.")
    rc.add_argument("--fermi-matlab", action="store_true",
                    help="Set the Fermi geometry from the MATLAB's own fixed "
                         "parameters (cutoff = matrix/4, kt = 2) applied in the "
                         "CORRECT form: diameter 50%%, transition 54.9%% at a 16 "
                         "matrix. This is the like-for-like comparison against "
                         "the legacy recon; --fermi-legacy reproduces its "
                         "arithmetic slip instead. Overrides --fermi-diameter "
                         "and --fermi-transition.")
    rc.add_argument("--ecc", action="store_true",
                    help="Water-referenced ECC on the acquired grid (physical).")
    # ⚠️ Both spellings share one dest so that scripts and the GUI, which pass
    # the positive flag, keep working now that it names the default.
    rc.add_argument("--ecc-per-coil", dest="ecc_per_coil", action="store_true",
                    default=False,
                    help="Apply ECC to each CHANNEL before combining them, "
                         "which is where SAGE does it. OFF by default since "
                         "2026-10-18 (it was on 2026-09 to 10-18): in the "
                         "multi-coil simulations it gave no true gain and with "
                         "ECC at 64 failed at S/N 16, and the synthetic study and "
                         "ground-truth tests were scored with it off. Pass it to "
                         "reproduce runs from that period. On testcsi50 s8 it "
                         "narrows the summed NAA from 43.9 to 29.3 Hz.")
    rc.add_argument("--ecc-per-coil-reference", default="auto",
                    choices=("auto", "brick", "taper", "smooth", "poly", "poly_eddy"),
                    help="Reference for the per-coil ECC stage. 'auto' (default): "
                         "taper when --ecc-reference is smooth/poly, else the same "
                         "as --ecc-reference, i.e. the behaviour before this option. "
                         "'poly_eddy': each coil's eddy terms fitted across space "
                         "(--ecc-poly-order), each coil keeping its own frequency "
                         "-- a single coil's water is too noisy for a per-voxel "
                         "model, and this borrows the field's spatial smoothness "
                         "instead (docs/multicoil-study.md, 2026-10-11).")
    rc.add_argument("--no-ecc-per-coil", dest="ecc_per_coil",
                    action="store_false",
                    help="Combine the channels first and correct afterwards -- "
                         "the default since 2026-10-18; accepted so scripts that "
                         "pass it keep working.")
    rc.add_argument("--no-ecc-zf", dest="ecc_zf", action="store_false",
                    help="Disable post-zerofill ECC (on by default). It removes an "
                         "interpolation beat and roughly doubles the "
                         "independent-sample count at no lineshape cost. Switch it "
                         "off to run the §3.11 bias study, which has not yet been "
                         "done.")
    rc.add_argument("--ecc-lipid-limit", type=float, metavar="RATIO",
                    help="Refuse a sub-voxel's own residual water as the ECC "
                         "phase reference when its lipid exceeds that water by "
                         "more than RATIO, and take the phase from a surface "
                         "fitted to the good voxels instead. Try 0.5: at 1.0 "
                         "the voxels that benefit most are never flagged. "
                         "Where the water is weak and the lipid is 2-3x "
                         "larger, what survives the +/-40 Hz filter at later t "
                         "is a BEAT at the water-lipid difference, and ECC "
                         "then stamps that ripple onto the metabolites. OFF by "
                         "default, and worth leaving off: measured on three "
                         "studies it helps ONE (testcsi30 s8, 123 -> 137 "
                         "passing sub-voxels), while testcsi50 s8 and "
                         "testcsi51 s6 gain nothing at the region level and "
                         "make more voxels worse than better. Watch the "
                         "flagged/unreachable counts the run prints, and check "
                         "the per-voxel fits.")
    rc.add_argument("--ecc-spatial-smooth", type=int, metavar="RADIUS",
                    default=0,
                    help="Average each sub-voxel's ECC phase over a "
                         "neighbourhood of RADIUS before applying it (1 = "
                         "3x3). Threshold-free alternative to "
                         "--ecc-lipid-limit: eddy currents are smooth in "
                         "space, so a voxel that cannot measure its own phase "
                         "is carried by its neighbours without anything having "
                         "to decide that it is bad. Still phase-only, so the "
                         "lineshape cannot be altered. OFF by default.")
    rc.add_argument("--ecc-extrapolation", default="linear",
                    choices=("linear", "hold", "none"),
                    help="Phase treatment past water decay. Default linear.")
    rc.add_argument("--ecc-poly-order", type=int, default=4, metavar="N",
                    help="Spatial polynomial degree for the 'poly' / 'poly_eddy' ECC "
                         "references (default 4).")
    rc.add_argument("--ecc-water-centred", action="store_true",
                    help="Centre every ECC stage's water low-pass on each voxel's own "
                         "water frequency (found within +-80 Hz) instead of the carrier, "
                         "as SAGE does. Off-resonance residual water (the ~4.3 ppm "
                         "out-of-band water, ~-50 Hz) is otherwise only partly inside "
                         "the +-40 Hz filter, so its phase -- and the correction -- is "
                         "wrong and the water stays broad. Off by default (RH, 2026-11-28).")
    rc.add_argument("--ecc-reference", default="smooth",
                    choices=("brick", "smooth", "poly", "poly_eddy"),
                    help="How ECC obtains the water phase. 'smooth' (default "
                         "since 2026-09-24): raised-cosine low-pass (no ringing, "
                         "no sidebands); the combined-signal stages (post-zero-"
                         "fill, acquired grid) use a smooth per-voxel phase model "
                         "(constant + linear + 1-100 ms exponentials), the per-coil "
                         "stage the raw tapered phase -- a single coil's water is "
                         "too noisy, and in CSF-nulled voxels too beat-ridden, for "
                         "the model. Tracks SAGE at least as well. 'brick': the "
                         "original brick-wall 40 Hz low-pass and raw phase, which "
                         "rings and puts ~1.5-2%% sidebands at +-40 Hz on water and "
                         "every metabolite; reproduces runs before 2026-09-24. "
                         "'poly': the smooth model's time-varying part fitted ACROSS "
                         "space with a 2-D polynomial (--ecc-poly-order), each voxel "
                         "keeping its own zero-order phase -- Coello et al. MRM "
                         "2020;84:11, from each sub-voxel's own residual water. "
                         "'poly_eddy': the same for the eddy terms only; each voxel "
                         "keeps its own frequency. Per-coil ECC uses taper for both.")
    rc.add_argument("--repair-water-phase", dest="phase_align",
                    action="store_true",
                    help="Flip the sub-voxels whose residual water came back "
                         "inverted, and drop those sitting on its null. OFF by "
                         "default: the uncorrected recon reproduces the SAGE "
                         "reference, whose own panel C shows the same "
                         "inversions in the same voxels, and matching that "
                         "reference is worth more than a tidier picture. Use "
                         "this to investigate a study whose water suppression "
                         "was not T1/B1-insensitive; expect its numbers to "
                         "differ from any SAGE comparison.")
    rc.add_argument("--remove-water", dest="remove_water",
                    action=argparse.BooleanOptionalAction, default=False,
                    help="Model the residual water by HSVD and subtract its full "
                         "complex lineshape (absorptive base + dispersive wing) "
                         "before fitting, with the joint amplitude fit "
                         "(--water-fit). OFF by default since 2026-10-13 (RH): "
                         "fitted on noisy data HSVD removes a broad negative tail "
                         "with the water (simulation), and on V2-V8 test-retest "
                         "turning it off improved GABA precision 13 %% with no "
                         "loss elsewhere and unchanged SVS agreement. "
                         "--remove-water reproduces the 2026-09-24 to 10-13 runs.")
    rc.add_argument("--water-fit", default=WATER_DEFAULT_FIT,
                    choices=("joint", "kept"),
                    help="How HSVD estimates the water amplitudes. 'joint' "
                         "(default): least squares over every component, then "
                         "keep those near water -- real signal near the water "
                         "keeps its own term. 'kept': the pre-2026-09-23 fit over "
                         "the water components only, which over-subtracts at "
                         "4.2-4.4 ppm; for reproducing old runs.")
    rc.add_argument("--water-cutoff-hz", type=float,
                    default=WATER_DEFAULT_CUTOFF_HZ, metavar="HZ",
                    help="HSVD keeps components within this of the carrier as "
                         f"water (default {WATER_DEFAULT_CUTOFF_HZ:g}; the nearest "
                         "metabolite is ~100 Hz away).")
    rc.add_argument("--water-order", type=int, default=WATER_DEFAULT_ORDER,
                    metavar="K", help="HSVD model order (default "
                    f"{WATER_DEFAULT_ORDER}).")
    rc.add_argument("--exclude-coils", type=int, nargs="+", default=None, metavar="N",
                    help="Leave these receive channels (0-based) out of the recon "
                         "entirely, e.g. channels carrying an out-of-band artefact "
                         "and little of the PRESS-box signal. Recorded in the manifest.")
    rc.add_argument("--null-early-component", nargs="?", type=float, const=5.0, default=None,
                    metavar="THRESHOLD",
                    help="Coil-space nulling of an early out-of-band artefact inside the "
                         "PRESS box (recon/coil_null.py): per acquired voxel, project out "
                         "the coil vector of the first --null-window-ms where it exceeds "
                         "THRESHOLD x noise (default 5). Recorded in the manifest.")
    rc.add_argument("--null-window-ms", type=float, default=10.0, metavar="MS",
                    help="Early window defining the artefact's coil vector (default 10 ms).")
    rc.add_argument("--prewhiten", action="store_true",
                    help="Roemer coil combination using the measured noise "
                         "covariance. Loses SNR when --fermi is on; see the module "
                         "docs before enabling.")

    fit = p.add_argument_group("fitting")
    fit.add_argument("--basis", type=Path, help="LCModel .basis (overrides the default).")
    fit.add_argument("--lcmodel", type=Path, help="LCModel binary (overrides $LCMODEL_BINARY).")
    fit.add_argument("--workers", type=int, default=6,
                     help="Concurrent LCModel fits. Results are independent of this.")
    fit.add_argument("--label-center", type=int,
                     help="Relabel the CSV's Col/Row about this isocenter, e.g. 17. "
                          "Cosmetic only: mask_value is derived from the raster "
                          "order, which is offset-invariant, so the ROI results are "
                          "identical either way (verified). Defaults to the physical "
                          "index, i.e. isocenter 16.")
    fit.add_argument("--reuse", action="store_true",
                     help="Reuse per-voxel fits already on disk (resumes a run).")
    fit.add_argument("--plot-voxels", nargs="+", metavar="COL,ROW",
                     help="Also render per-sub-voxel plots for these voxels, e.g. "
                          "--plot-voxels 17,17 18,17. Per-voxel plotting is off by "
                          "default (§3.7) — this is the escape hatch for chasing a "
                          "gate failure or a divergence between the estimators.")
    fit.add_argument("--no-regions", dest="regions", action="store_false",
                     help="Skip the per-anatomy regional fits. They are on by "
                          "default: the regional .PS is the artefact worth "
                          "looking at, and the diagnostic for whether the "
                          "combination worked (§3.7).")
    fit.add_argument("--gaba-fit", choices=("default", "nomm"), default="default",
                     help="nomm: also refit every region with LCModel's simulated "
                          "MM and lipid terms omitted and report that fit's GABA "
                          "in extra columns (gaba_nomm_ratio, gaba_nomm_crlb, "
                          "gaba_nomm_mM_est). Against ground truth it cuts the "
                          "GABA overestimate by 60-70 %% but worsens Glu/Gln, so "
                          "only GABA is taken from it (lcmodel/gaba_nomm.py).")
    fit.add_argument("--ratio-priors", dest="ratio_priors",
                     action=argparse.BooleanOptionalAction, default=False,
                     help="LCModel's built-in metabolite soft constraints (ratio priors "
                          "on Asp, GABA, Glc, Scyllo, Tau, GSH/(Gln+GSH)). OFF by default "
                          "(since 0.11.7): these are dropped (NNORAT/NORATO) in every "
                          "sub-voxel and regional control; --ratio-priors keeps them. The "
                          "Lip/MM and -CrCH2 priors always stay on. Refit without --reuse "
                          "after changing it.")
    fit.add_argument("--no-aggregate", action="store_true",
                     help="Stop after writing the study CSV; skip the ROI join.")
    fit.add_argument("--nifti-mrs", action="store_true",
                     help="Also write the reconstructed volume as NIfTI-MRS (io/nifti_mrs.py): "
                          "<scan>_mrsi.nii.gz (whole zero-filled grid) and <scan>_mrsi_box.nii.gz "
                          "(the analysed PRESS-box cells), RAS affine from the P-file geometry. "
                          "For Osprey-MRSI / FSL-MRS. In vivo files are subject data.")
    fit.add_argument("--nifti-only", action="store_true",
                     help="With --nifti-mrs: write the NIfTI-MRS files and stop -- no fits, "
                          "tables or figures (an export for another fitter).")
    fit.add_argument("--no-spectra-png", dest="spectra_png", action="store_false",
                     help="Skip Figure 2's panel C — the analysed sub-voxel "
                          "spectra on a shared, noise-normalised scale. It is "
                          "the qualitative check the numbers do not give: water "
                          "suppression across the slab, lipid bleed, which "
                          "corner of the grid is worth fitting.")

    # Same names and defaults as `mrsi-analyze`: the two entry points must not
    # disagree about which sub-voxels count, and the GUI passes the Segmentation
    # tab's values straight through.
    g = p.add_argument_group("gates")
    g.add_argument("--tissue-threshold", type=float, default=0.1)
    g.add_argument("--metab-crlb", type=float, default=None,
                   help="CRLB limit on the metabolite under study. OFF by default: it selects on the value, not the quality (rho(ratio,%%SD) -0.5 to -0.9; kept sub-voxels average 94-205%% higher than rejected ones). Give a number, e.g. 30, to reproduce prior work.")
    g.add_argument("--denom-crlb", type=float, default=10.0)
    g.add_argument("--gm-gate", action="store_true", help="Enable gm/(gm+wm) gate.")
    g.add_argument("--gm-min", type=float, default=0.5)
    _add_quality_gate_args(g)
    return p


def _add_quality_gate_args(group) -> None:
    """``--quality-gate`` and its overrides; shared with ``mrsi-svs``."""
    from ..io.config import QUALITY_GATE_MODES, QUALITY_PRESETS

    c, s = QUALITY_PRESETS["cortical"], QUALITY_PRESETS["subcortical"]
    group.add_argument(
        "--quality-gate", choices=QUALITY_GATE_MODES, default="auto",
        help=f"Flag (quality_pass/quality_note columns; values are kept) every FITTED "
             f"spectrum (regional sum or single voxel) whose FWHM or S/N is poor. auto (default) takes the thresholds from the "
             f"acquisition's series description: cortical FWHM >= {c[0]:g} ppm or "
             f"S/N < {c[1]:g}; subcortical FWHM >= {s[0]:g} or S/N < {s[1]:g} "
             f"(unrecognised descriptions get subcortical). cortical/subcortical force "
             f"one; off disables it.")
    group.add_argument("--max-fwhm", type=float, default=None, metavar="PPM",
                       help="Override the gate's FWHM limit (fails at >= this).")
    group.add_argument("--min-snr", type=float, default=None, metavar="N",
                       help="Override the gate's S/N limit (fails below this).")


def _null_settings(args):
    from .coil_null import NullSettings
    return NullSettings(threshold=float(args.null_early_component),
                        window_ms=float(getattr(args, "null_window_ms", 10.0)))


def _quality_record(gates, series_desc: str) -> dict | None:
    """The gate as applied to this acquisition, for the manifest."""
    from ..analysis.gates import acquisition_class, quality_thresholds

    cls = acquisition_class(series_desc)
    t = quality_thresholds(gates, cls)
    return {"mode": gates.quality_gate, "series_desc": series_desc, "class": cls,
            "applied_as": t[2] if t else None,
            "max_fwhm_ppm": t[0] if t else None, "min_snr": t[1] if t else None}


def _note_unclassified(series_desc: str, gates, what: str) -> None:
    """Say so when the gate falls back to subcortical thresholds."""
    from ..analysis.gates import acquisition_class
    if gates.quality_gate == "auto" and acquisition_class(series_desc) is None:
        print(f"# quality gate: {what} series description {series_desc!r} names no "
              f"cortical/subcortical target; using the subcortical thresholds "
              f"(override with --quality-gate)", file=sys.stderr)


def write_regional_all(out_root, scan_id, combos, results, tissue, gates, acq_class):
    """``<scan>_regional_results_all.csv``: every metabolite, tissue, flags."""
    from ..analysis.gates import apply_spectrum_gate
    from ..lcmodel.regional import summary_frame
    from ..reporting.writer import decimals_for
    frame = summary_frame(combos, results, None, tissue=tissue)
    if frame.empty:
        return None
    frame = frame.assign(effective_voxels=frame["effective_voxels"].round(
        decimals_for("effective_voxels")))
    frame, _ = apply_spectrum_gate(frame, gates, acq_class)
    path = Path(out_root) / f"{scan_id}_regional_results_all.csv"
    frame.to_csv(path, index=False)
    return path


def _report_flagged(flagged, what: str) -> None:
    for name, why in flagged:
        print(f"# quality gate: {what} {name} flagged ({why})", file=sys.stderr)


def default_output_root(data_dir: Path) -> Path:
    """Where a run writes when ``--out-dir`` is not given: ``~/Desktop/GUI_output``.

    A single fixed location, NOT a sibling of the data dir: a data-dir-relative
    default landed inside the source tree (e.g. deep in a Flywheel spectrowips
    dump), which differed by tree depth and was awkward to sync. One directory,
    keyed by scan id, keeps every study's output together and syncable (e.g. to a
    server). Shared with the GUI, which looks here for the study CSV, so the two
    never disagree about where a defaulted run wrote. ``data_dir`` is unused now,
    kept for the call-site signature.
    """
    return Path.home() / "Desktop" / "GUI_output"


def _gates_from(args):
    from ..io.config import Gates

    return Gates(
        tissue_threshold=args.tissue_threshold,
        metab_crlb_limit=args.metab_crlb,
        denom_crlb_limit=args.denom_crlb,
        gm_gate_enabled=args.gm_gate,
        gm_min=args.gm_min,
        quality_gate=args.quality_gate,
        max_fwhm_ppm=args.max_fwhm,
        min_snr=args.min_snr,
    )


def _fermi_params(diameter_pct: float, transition_pct: float, matrix: int):
    """SAGE's (diameter %, transition %) -> our (cutoff radius, kt).

    Thin alias for :func:`~mrsi_pipeline.recon.fermi.sage_parameters`, which owns
    the conversion in both directions — one definition, or a filter ends up
    quoted in a convention it was not measured in.
    """
    from .fermi import sage_parameters

    return sage_parameters(diameter_pct, transition_pct, matrix)


#: Where a run's wall clock goes, measured (testcsi_legacy, 99 sub-voxels, 4
#: regions, 18 workers, ~25s total): recon 0.7s, per-voxel fits 21.5s, ROI join
#: <0.1s, regional fits and their plots 3.3s. Both fit stages are parallel, and
#: a study has far fewer regions than sub-voxels, so the regional stage is one
#: round of LCModel-plus-Ghostscript whatever the region count — it does not
#: grow the way the grid does.
_STAGE_RECON = 0.03
_STAGE_FITS = 0.84
_STAGE_REGIONS = 0.13


def main(argv: list[str] | None = None,
         progress: Callable[[float, str], None] | None = None) -> int:
    """Run the recon and fit. ``progress`` is called with ``(fraction, stage)``.

    The callback exists for the GUI: fitting a grid is minutes, and a frozen
    window is indistinguishable from a hung one.
    """
    from ..io.config import (NoRegionFiles, describe_pfiles, detect_scan_id,
                             discover_pfile, mrsi_pfiles, series_of)
    from ..lcmodel.assemble import write_assembled_csv
    from ..lcmodel.control import LCModelControl
    from ..lcmodel.study import fit_grid, summarize
    from ..pipeline import run_pipeline
    from ..reporting.writer import results_to_string, write_results
    import dataclasses as _dc

    from .ecc import ECCSettings
    from .neff import spatial_noise
    from .recon import reconstruct

    args = build_parser().parse_args(argv)
    report = progress or (lambda fraction, stage: None)
    report(0.0, "reading the P-file")
    # Accept any source layout (Flywheel download, scanner export, or standard):
    # stage it to the canonical form, keyed by the study label.
    from ..io.sources import resolve_data_dir
    _study, data_dir, args.scan_id = resolve_data_dir(args.data_dir, args.scan_id)
    args.data_dir = data_dir
    if _study.staged:
        print(f"# resolved {_study.layout} source (exam {_study.exam}, "
              f"label {_study.label}) -> {data_dir}", file=sys.stderr)
        for _n in _study.notes:
            print(f"#   {_n}", file=sys.stderr)

    pfile = args.pfile or discover_pfile(data_dir, series=args.series)
    # ⚠️ Two MRSI series in one study are indistinguishable by name, matrix and
    # box, so a silent pick is a wrong result rather than an inconvenience.
    # Same rule as the phase map: choose, then SAY which, and what else there
    # was. See io/config.mrsi_pfiles.
    others = [q for q in mrsi_pfiles(data_dir) if q != pfile]
    if others and args.pfile is None:
        print(f"# MRSI series {series_of(pfile)} ({Path(pfile).parent.name})"
              f"\n#   also present: series {describe_pfiles(others)}",
              file=sys.stderr)
    if not pfile:
        print(f"error: no P-file found in {data_dir}", file=sys.stderr)
        return 1
    args.basis_source = "--basis" if args.basis else "default"
    if str(pfile).endswith((".nii", ".nii.gz")):
        # A NIfTI-MRS grid names its own sequence and TE: the default (GE sLASER TE 30)
        # basis is used only when they fit it, else the sidecar's basis or --basis.
        from ..io.nifti_mrs import BasisMismatch, resolve_basis
        try:
            basis, args.basis_source = resolve_basis(pfile, args.basis, _default_basis())
        except (BasisMismatch, FileNotFoundError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        args.basis = basis
        if args.basis_source != "default":
            print(f"# basis: {basis} ({args.basis_source})", file=sys.stderr)
    scan_id = args.scan_id or detect_scan_id(data_dir) or "scan"
    # 🔑 With several MRSI series the scan id MUST distinguish them, or series 5
    # and 6 both write <scan>_r_subcort.csv and the second silently overwrites
    # the first. An explicit --scan-id is left alone; so is a single-series
    # study, so every existing study keeps its exact filenames.
    if others and args.scan_id is None and not scan_id.endswith(f"_{series_of(pfile)}"):
        scan_id = f"{scan_id}_{series_of(pfile)}"
        print(f"# scan id -> {scan_id} (several MRSI series in this study)",
              file=sys.stderr)
    out_root = (args.out_dir or default_output_root(data_dir)).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    ecc = ECCSettings(extrapolation=args.ecc_extrapolation,
                      reference=getattr(args, "ecc_reference", "brick"),
                      poly_order=getattr(args, "ecc_poly_order", 4),
                      lipid_limit=getattr(args, "ecc_lipid_limit", None),
                      spatial_smooth=getattr(args, "ecc_spatial_smooth", 0),
                      water_centred=getattr(args, "ecc_water_centred", False))
    started = time.time()
    od_kwargs = _overdiscrete_kwargs(args, pfile)
    result = reconstruct(
        pfile,
        fermi=args.fermi, fermi_legacy=args.fermi_legacy,
        ecc=ecc if args.ecc else None,
        # Kirchner's output ECC is always the brick reference: the smooth
        # reference's phase model is what decorrelates the tail noise
        # (docs/calibration-study.md), and the alignment already removed the
        # frequency it would model.
        ecc_zf=(_dc.replace(ecc, reference=args.od_ecc_reference)
                if args.spatial == "kirchner" else ecc) if args.ecc_zf else None,
        # No getattr fallback: the parser always sets this, and a default
        # spelled twice is a default that drifts. A namespace missing it should
        # fail loudly rather than quietly pick the opposite of the real default
        # -- the panel E colour-table bug was exactly that, a fake namespace
        # missing a field turning a crash into a silently skipped step.
        # "smooth": the per-coil stage keeps the raw (tapered) phase -- a single
        # coil's water is too noisy, and in CSF-nulled voxels too beat-ridden,
        # for the phase model; see ecc.ReferenceKind.
        ecc_per_coil=_dc.replace(ecc, reference=_per_coil_reference(args))
        if args.ecc_per_coil else None,
        prewhiten=args.prewhiten,
        zerofill=args.zerofill,
        exclude_coils=getattr(args, "exclude_coils", None) or (),
        null_early=(_null_settings(args)
                    if getattr(args, "null_early_component", None) is not None else None),
        **od_kwargs,
        **({} if args.spatial == "kirchner" else _fermi_kwargs(args, pfile)),
    )
    if result.nulling:
        n = result.nulling
        print(f"# coil-space nulling: {n['voxels_nulled']}/{n['voxels_in_region']} PRESS-box "
              f"voxels (early component > {n['settings']['threshold']:g} x noise over the "
              f"first {n['settings']['window_ms']:g} ms; median {n['early_over_noise_median']})",
              file=sys.stderr)
    if result.overdiscrete:
        print(f"# spatial: Kirchner overdiscrete {result.overdiscrete}", file=sys.stderr)
        corr = result.overdiscrete.get("map_vs_water_corr")
        if corr is not None and abs(corr) < 0.5:
            # testcsi39_8 / testcsi53: the HOS maps are registered correctly but
            # were acquired at a different shim state (shim calibration), so they
            # spread 3-5x the MRSI's own field and do not correlate with it.
            print(f"# ⚠️ the B0 map agrees poorly with the data's own water "
                  f"(r = {corr:+.2f}): it was probably acquired at a different shim "
                  f"state. --b0-source water describes the field this MRSI saw.",
                  file=sys.stderr)
    print(f"# recon: {result.layout.n_coils} coils, {result.layout.matrix[0]}x"
          f"{result.layout.matrix[1]} -> {result.zerofill}x{result.zerofill}, "
          f"{time.time() - started:.0f}s", file=sys.stderr)
    if getattr(args, "nifti_mrs", False):
        from ..io.nifti_mrs import write_recon
        manufacturer = (_acquisition_info(pfile) or {}).get("manufacturer")
        for crop, tag in ((False, "mrsi"), (True, "mrsi_box")):
            path = write_recon(out_root / f"{scan_id}_{tag}.nii.gz", result, crop=crop,
                               original_file=pfile.name, manufacturer=manufacturer)
            print(f"wrote {path}", file=sys.stderr)
        if getattr(args, "nifti_only", False):
            return 0
    elif getattr(args, "nifti_only", False):
        print("error: --nifti-only needs --nifti-mrs", file=sys.stderr)
        return 2
    if result.water is not None:
        print(f"# water QC: {result.water.summary()}", file=sys.stderr)
    for warning in _acquisition_warnings(result.layout, pfile):
        print(f"# acquisition WARNING: {warning}", file=sys.stderr)
    _report_lipid_gate(result, ecc, args)

    report(_STAGE_RECON, "measuring noise")
    fids = result.fids()
    repair = None
    # ⚠️ OPT-IN. The uncorrected recon matches SAGE, whose panel C shows the
    # same inverted sub-voxels in the same places; agreeing with the reference
    # recon matters more than a tidier picture.
    if getattr(args, "phase_align", False):
        from .phase import repair_water_phase

        fids, repair = repair_water_phase(
            fids, result.fids_pre_ecc(),
            sw=result.layout.spectral_width, hzppm=result.hzppm)
        if repair.flipped.any() or repair.unrepairable.any():
            print(f"# {repair.summary(len(fids))}", file=sys.stderr)
        if repair.unrepairable.any():
            # These are NOT a fit problem to be gated away later: ECC had no
            # trustworthy water to phase them against, so the damage is already
            # in the FID and no phase operation recovers it. Name them.
            bad = np.flatnonzero(repair.unrepairable)
            shown = ", ".join(map(str, bad[:20]))
            print(f"#   unrepairable sub-voxels (raster index): {shown}"
                  + (" ..." if bad.size > 20 else ""), file=sys.stderr)
    grid = result.label_grid(args.label_center)
    # The noise covariance is measured in the FID tail (from 500 ms). A short acquisition
    # (e.g. 512 points at 2 kHz = 256 ms, Philips) has no such tail: measure its last
    # quarter instead and say so. Signal left there is spatially smooth, so it can only
    # raise the measured correlation, i.e. lower N_independent (conservative).
    from .neff import DEFAULT_TAIL_START_MS
    duration_ms = 1000.0 * fids.shape[1] / result.layout.spectral_width
    args.noise_tail_ms = DEFAULT_TAIL_START_MS
    if duration_ms * 0.75 < DEFAULT_TAIL_START_MS:
        args.noise_tail_ms = 0.75 * duration_ms
        print(f"# ⚠️ the FID is {duration_ms:.0f} ms long: the noise covariance (N_independent) is "
              f"measured from {args.noise_tail_ms:.0f} ms, not {DEFAULT_TAIL_START_MS:g} ms; any signal "
              f"left there makes N_independent conservative (lower)", file=sys.stderr)
    noise = spatial_noise(fids, result.layout.spectral_width, tail_start_ms=args.noise_tail_ms)

    # Model-based residual-water removal (HSVD). MRSI has no water reference, so
    # the residual water's dispersive wing reaches into the metabolite band; this
    # subtracts its full complex lineshape. Applied to the fids everything
    # downstream shares -- the fits AND panel C -- so the QC picture matches what
    # is fitted. The noise band (10-24 ppm) is untouched, so SNR is unchanged.
    if getattr(args, "remove_water", False):
        from .water_removal import remove_water
        water_fit = getattr(args, "water_fit", WATER_DEFAULT_FIT)
        fids = remove_water(fids, result.layout.spectral_width,
                            order=args.water_order, cutoff_hz=args.water_cutoff_hz,
                            fit=water_fit)
        print(f"# HSVD water removal: cutoff {args.water_cutoff_hz:g} Hz, "
              f"order {args.water_order}, {water_fit} fit", file=sys.stderr)

    # HZPPPM describes THIS acquisition's field, from the P-file header. The
    # basis was collected on a different scanner and carries its own HZPPPM;
    # ppm is the link between them, which is exactly what LCModel needs each
    # value for. The nominal 127.765093 that used to be hardcoded happened to
    # match the basis, not the data.
    basis_path = args.basis or _default_basis()
    template = LCModelControl(
        basis=basis_path, raw=Path("/dev/null"), title=scan_id,
        hzpppm=result.hzppm,
        deltat=1.0 / result.layout.spectral_width, nunfil=result.layout.points,
        ratio_priors=getattr(args, "ratio_priors", False))
    if not template.ratio_priors:
        print("# LCModel metabolite ratio priors OFF (NORATO; Lip/MM priors kept)", file=sys.stderr)
    started = time.time()
    def on_voxel(p) -> None:
        report(_STAGE_RECON + _STAGE_FITS * p.done / max(p.total, 1),
               f"fitting sub-voxel {p.done}/{p.total}")

    failures: list = []
    fits = fit_grid(fids, grid, template, out_root, scan_id=scan_id,
                    binary=args.lcmodel, workers=args.workers,
                    reuse_existing=args.reuse, progress=on_voxel,
                    failures=failures,
                    skip=repair.unrepairable if repair is not None else None)
    # ⚠️ ``fits`` includes a blank placeholder for each failure, so it is the
    # GRID size, not the number fitted. Subtract, or the line claims to have
    # fitted voxels LCModel gave up on and the totals do not add up.
    fitted = len(fits) - len(failures)
    print(f"# fitted {fitted} sub-voxels in {time.time() - started:.0f}s | "
          f"{summarize(fits)}", file=sys.stderr)
    if failures:
        # Named, with LCModel's own diagnostic, and never merely counted. These
        # sub-voxels are blank in the CSV, so everything downstream works from a
        # smaller N; say so here rather than leave it to be inferred.
        # ⚠️ Not all of these are LCModel's doing any more: voxels whose water
        # sat on its suppression null are never handed to it at all. Let each
        # reason speak rather than asserting a cause.
        print(f"# {len(failures)} of {len(fits)} sub-voxels DROPPED "
              f"(blank rows keep the grid rectangular):", file=sys.stderr)
        for bad in failures:
            print(f"#   ({bad.col},{bad.row}) {bad.reason}", file=sys.stderr)

    if args.spectra_png:
        report(_STAGE_RECON + _STAGE_FITS, "drawing panel C")
        _render_spectra(args, result, fids, grid, noise, out_root, scan_id,
                        template.hzpppm)
        report(_STAGE_RECON + _STAGE_FITS, "drawing panel CE")
        _render_panel_ce(args, pfile, fids, grid, noise, out_root, scan_id,
                         template.hzpppm, result.layout.spectral_width)
        report(_STAGE_RECON + _STAGE_FITS, "drawing panels A/B/D/E")
        _render_imaging_panels(args, pfile, out_root, scan_id)

    csv_path = write_assembled_csv(fits, out_root / f"{scan_id}_r_subcort.csv")
    print(f"wrote {csv_path}", file=sys.stderr)
    _write_manifest(out_root / f"{scan_id}_recon_manifest.json", args, pfile,
                    result, noise, csv_path, fits=fits, failures=failures)

    if args.no_aggregate:
        report(1.0, "done")
        return 0
    report(_STAGE_RECON + _STAGE_FITS, "joining ROIs")
    joined = _STAGE_RECON + _STAGE_FITS

    # The ROI join, with the measured independent count rather than the estimate.
    # Built explicitly rather than via from_scan_dir: segmentation lives with the
    # study while the CSV we just wrote lives in the output root, and
    # from_scan_dir would also insist on finding an existing CSV — the very thing
    # this path exists to stop needing.
    try:
        config = _config_for(data_dir, scan_id, csv_path, pfile, _gates_from(args),
                             zerofill=args.zerofill)
    except NoRegionFiles as exc:
        # 🔑 No region files yet is the NORMAL state of a freshly downloaded
        # study, not an error. The fits are the expensive deliverable and they
        # are already on disk; refusing to finish here reported "Error" over a
        # successful 99-voxel run and left the user with no idea the CSV was
        # written. Say what is missing and what produces it.
        print(f"# ROI join skipped: {exc}", file=sys.stderr)
        print(f"# The fits are complete and written to {csv_path}. Run the "
              f"Anatomy tab (or mrsi-segment) into this output directory to "
              f"produce the region files, then the Results tab.", file=sys.stderr)
        report(1.0, "fits done; segment the study to get ROI results")
        return 0
    pipeline = run_pipeline(config, spatial_noise=noise)
    _write_gate_report(pipeline, config.gates, out_root, scan_id)

    if args.regions:
        def on_region(done: int, total: int, region: str) -> None:
            report(joined + _STAGE_REGIONS * done / max(total, 1),
                   f"fitting region {done}/{total} ({region})")

        report(joined, "combining regions")
        from ..analysis.gates import acquisition_class
        desc = _series_desc(pfile)
        _note_unclassified(desc, config.gates, "this acquisition's")
        fitted = _fit_regions(args, pipeline, config.gates, fids, template,
                              out_root, scan_id,
                              sw=result.layout.spectral_width,
                              hzppm=result.hzppm, progress=on_region,
                              acq_class=acquisition_class(desc))
        if fitted is not None and getattr(args, "gaba_fit", "default") == "nomm":
            from ..lcmodel import gaba_nomm
            report(joined + _STAGE_REGIONS, "no-MM GABA fits")
            gaba_nomm.fit_scan(out_root, scan_id, binary=args.lcmodel,
                               workers=max(1, args.workers or 1))
            print(f"# {gaba_nomm.merge_scan(out_root, scan_id)}", file=sys.stderr)
        if fitted is not None:
            # ⚠️ The comparison gets the UNNARROWED frame; see _fit_regions.
            _compare_estimators(pipeline, config, noise, fitted[1], out_root,
                                scan_id)
            # Estimated mM from a same-session SVS tCr (cortical only; blank
            # until that study's single voxels have been run).
            from ..quant.anchor import anchor_scan
            print(f"# {anchor_scan(out_root, scan_id)}", file=sys.stderr)
            # R2*/QSM/SWI per region, if mrsi-megre has built the study's maps.
            from ..imaging.inbox import update_scan
            from ..imaging.pfile import read_mrsi_geometry
            note = update_scan(out_root, scan_id, read_mrsi_geometry(pfile, args.zerofill))
            if note:
                print(f"# {note}", file=sys.stderr)

    if args.plot_voxels:
        _plot_voxels(args, fids, grid, template, out_root, scan_id)
    report(0.98, "writing results")
    print(f"# N_independent measured from the FIDs "
          f"(median {pipeline.results['n_independent'].median():.1f})",
          file=sys.stderr)
    print(results_to_string(pipeline.results))
    out = write_results(pipeline.results, out_root / f"{scan_id}_recon_results.csv")
    print(f"wrote {out}", file=sys.stderr)
    report(1.0, "done")
    return 0




def _per_coil_reference(args) -> str:
    """The per-coil stage's reference: explicit, or 'auto' = taper for any
    smooth/poly reference (one coil's water is too noisy for a per-voxel
    model), else the main reference -- the rule before the option existed."""
    explicit = getattr(args, "ecc_per_coil_reference", "auto")
    if explicit != "auto":
        return explicit
    main = getattr(args, "ecc_reference", "brick")
    return "taper" if main in ("smooth", "poly", "poly_eddy") else main


def _ref_label(ref: str, args) -> str:
    """An ECC reference as titles show it: 'poly' carries its order (poly4)."""
    if ref in ("poly", "poly_eddy"):
        order = getattr(args, "ecc_poly_order", 4)
        return f"poly{order}" + ("eddy" if ref == "poly_eddy" else "")
    return ref


def _settings_caption(args) -> str:
    """The recon settings, as a reader of the panel needs them."""
    if getattr(args, "spatial", "fermi") == "kirchner":
        fermi = (f"Kirchner overdiscrete x{args.od_factor}, B0 from {args.b0_source}, "
                 f"{_ref_label(getattr(args, 'od_ecc_reference', 'brick'), args)} ECC, "
                 f"SRF " + (f"{args.srf_fwhm_mm:g} mm" if args.srf_fwhm_mm else
                            "matched to Fermi 75/40"))
    elif args.fermi:
        fermi = (f"Fermi {args.fermi_diameter:g}/{args.fermi_transition:g}"
                 + (" (legacy)" if args.fermi_legacy else ""))
    else:
        fermi = "Fermi OFF"
    ecc = []
    if getattr(args, "ecc_per_coil", False):
        ecc.append(f"per-coil ECC, {_per_coil_reference(args)} reference")
    if getattr(args, "ecc_water_centred", False) and (
            args.ecc or args.ecc_zf or getattr(args, "ecc_per_coil", False)):
        ecc.append("water-centred")
    if args.ecc:
        ecc.append(f"ECC before ZF (acquired grid, {args.ecc_extrapolation})")
    if args.ecc_zf and getattr(args, "spatial", "fermi") == "kirchner":
        ref = _ref_label(getattr(args, "od_ecc_reference", "brick"), args)
        ecc.append(f"{ref} ECC on the output ({args.ecc_extrapolation})")
    elif args.ecc_zf:
        ref = _ref_label(getattr(args, "ecc_reference", "brick"), args)
        ecc.append(f"post-ZF ECC, {ref} reference ({args.ecc_extrapolation})")
    return " — ".join([fermi, *(ecc or ["ECC OFF"])])


def _render_spectra(args, result, fids, grid, noise, out_root: Path, scan_id: str,
                    hzppm: float):
    """Panel C, into the study's figures directory.

    Written where the other panels go rather than at the output root: panel C is
    produced here, hours before anyone opens the imaging page, and a user who
    never opens it would otherwise find one panel loose at the root and the rest
    filed. The name matches what ``save_all`` would copy it to, so an imaging
    export finds it already in place and copies nothing.

    Best-effort: a missing matplotlib must not fail a fitted run.
    """
    from ..imaging.discover import detect_exam
    from ..imaging.render import figures_dir
    from .spectra import MatplotlibMissing, render_spectral_grid

    # Named by SCAN ID, not exam: a study can hold two same-exam MRSI series
    # (a cortical and a subcortical grid, or a default vs modified acquisition)
    # reconstructed into one out-dir, and an exam-based name makes the second
    # overwrite the first. The scan id is unique per run (it gains a _<series>
    # suffix when a study offers a choice), so per-run panels never collide.
    # find_panel_c prefers this name and still finds the legacy exam-named file.
    exam = detect_exam(args.data_dir) if args.data_dir else None
    figs = figures_dir(out_root, exam, scan_id)
    figs.mkdir(parents=True, exist_ok=True)
    out = figs / f"{scan_id}_panelC.png"
    try:
        render_spectral_grid(
            fids, grid, out,
            sw=result.layout.spectral_width, hzppm=hzppm,
            noise_sd=np.sqrt(noise.variance),
            title=f"{scan_id} — {_settings_caption(args)}",
        )
    except MatplotlibMissing as exc:
        print(f"# panel C skipped: {exc}", file=sys.stderr)
        return
    print(f"wrote {out}", file=sys.stderr)


def _find_labels(out_root: Path, scan_id: str) -> Path | None:
    """The study's cached FastSurfer volume for this run's scan id.

    The segmentation is keyed by the series-less BASE id (``<base>_seg``) while a
    multi-acquisition fit runs as ``<base>_<ident>``, so match the longest
    ``*_seg`` whose base is the scan id or a ``_``-prefix of it.
    """
    from ..segmentation.fastsurfer import SEG_RELPATH

    best = None
    for seg in out_root.glob("*_seg"):
        base = seg.name[: -len("_seg")]
        if scan_id == base or scan_id.startswith(base + "_"):
            cand = seg / base / SEG_RELPATH
            if cand.is_file() and (best is None or len(base) > len(best[0])):
                best = (base, cand)
    return best[1] if best else None


def _labels_with_roi(labels_path: Path, out_root: Path, scan_id: str):
    """The FastSurfer volume with the study's manual ROI applied (figures only;
    the fractions come from mrsi-segment, which applies it too)."""
    from ..segmentation.project import load_label_volume
    from ..segmentation.manual_roi import effective_labels

    return effective_labels(load_label_volume(labels_path), out_root, scan_id)[0]


def _render_panel_ce(args, pfile, fids, grid, noise, out_root: Path, scan_id: str,
                     hzppm: float, sw: float):
    """Panel CE -- this run's own (ECC'd, water-removed) spectra over the
    segmentation -- next to panel C, when the study has been segmented.

    Best-effort, like panel C: no segmentation, no T1 or no imaging extra means
    no CE, never a failed fit.
    """
    labels_path = _find_labels(out_root, scan_id)
    if labels_path is None:
        print("# panel CE skipped: no segmentation for this study in the output "
              "root (run Anatomy / mrsi-segment first)", file=sys.stderr)
        return
    try:
        from ..imaging.dicom import load_dicom_series
        from ..imaging.discover import detect_exam, discover_exam_inputs
        from ..imaging.pfile import read_mrsi_geometry
        from ..imaging.render import figures_dir, render_panel_ce

        exam = detect_exam(args.data_dir) if args.data_dir else None
        ex = discover_exam_inputs(args.data_dir, exam) if exam else None
        if ex is None or ex.t1 is None:
            print("# panel CE skipped: no T1 found in the study", file=sys.stderr)
            return
        fig = render_panel_ce(load_dicom_series(ex.t1), _labels_with_roi(labels_path, out_root, scan_id),
                              read_mrsi_geometry(pfile, args.zerofill), fids, grid,
                              sw=sw, hzppm=hzppm,
                              noise_sd=np.sqrt(noise.variance))
        out = figures_dir(out_root, exam, scan_id) / f"{scan_id}_panelCE.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        import matplotlib.pyplot as plt
        plt.close(fig)
        print(f"wrote {out}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - best effort, never fail a fitted run
        print(f"# panel CE skipped: {type(exc).__name__}: {exc}", file=sys.stderr)


def _render_imaging_panels(args, pfile, out_root: Path, scan_id: str):
    """Panels A (Rx), B (phase), D (grid) and E (segmentation) for THIS series,
    named by scan id beside its panel C and CE.

    They used to exist only when someone exported them from the imaging tab, once
    per exam, so a study's second and third MRSI series never had an A of their
    own. Default window/level and options -- the same render the tab shows.
    Best-effort, like panel CE.
    """
    try:
        import matplotlib.pyplot as plt

        from ..imaging.dicom import load_b0map, load_dicom_series
        from ..imaging.discover import detect_exam, discover_exam_inputs
        from ..imaging.pfile import read_mrsi_geometry
        from ..imaging.render import generate_figures, save_all

        exam = detect_exam(args.data_dir) if args.data_dir else None
        ex = discover_exam_inputs(args.data_dir, exam) if exam else None
        if ex is None or ex.t1 is None:
            print("# panels A/B/D/E skipped: no T1 found in the study", file=sys.stderr)
            return
        from ..imaging.discover import phase_for
        phase_path = phase_for(ex, pfile)
        phase, magnitude = load_b0map(phase_path) if phase_path else (None, None)
        labels_path = _find_labels(out_root, scan_id)
        labels = _labels_with_roi(labels_path, out_root, scan_id) if labels_path else None
        geom = read_mrsi_geometry(pfile, args.zerofill)
        result = generate_figures(geom, load_dicom_series(ex.t1),
                                  phase, magnitude, labels=labels)
        for path in save_all(result, out_root, geom, exam=exam,
                             scan_id=scan_id):
            print(f"wrote {path}", file=sys.stderr)
        plt.close("all")
    except Exception as exc:  # noqa: BLE001 - best effort, never fail a fitted run
        print(f"# panels A/B/D/E skipped: {type(exc).__name__}: {exc}", file=sys.stderr)


def _write_gate_report(pipeline, gates, out_root: Path, scan_id: str) -> Path:
    """Which sub-voxels passed the gates, and why the rest did not.

    The ROI table says a structure lost 18 of 22 sub-voxels; this says which 18
    and to which gate. Written before the regional fits, because it is also the
    explanation for a region that produces no fit at all.
    """
    from ..analysis.gate_report import gate_summary, voxel_gate_report
    from ..metabolites.table import metabolite_frame
    from ..reporting.writer import format_frame

    denom_sd = metabolite_frame(pipeline.long, "Cre+PCr")["sd"]
    frame = voxel_gate_report(pipeline.long, pipeline.segmentation, denom_sd,
                              pipeline.metabolites, gates, pipeline.grid)
    out = out_root / f"{scan_id}_voxel_gates.csv"
    format_frame(frame).to_csv(out, index=False)
    print(gate_summary(frame), file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return out


def _fit_regions(args, pipeline, gates, fids, template, out_root: Path, scan_id: str,
                 sw: float, hzppm: float, progress=None, acq_class: str | None = None):
    """Per-anatomy average-then-fit, with plots (§3.1, §3.7).

    Returns ``(reported, all_metabolites)`` — the first narrowed to the
    configured metabolite set and written to ``<scan>_regional_results.csv``,
    the second the same fits unnarrowed, for the estimator comparison. ``None``
    when no region had sub-voxels passing the gates.
    """
    from ..lcmodel.regional import (
        combine_regions, fit_regions, summary_frame, write_manifest,
    )
    from ..metabolites.table import metabolite_frame
    from ..reporting.writer import decimals_for

    denom_sd = metabolite_frame(pipeline.long, "Cre+PCr")["sd"]
    # ⚠️ sw/hzppm are REQUIRED, not decorative: they define the metabolite
    # band the phase alignment is measured on. Measured over the whole FID
    # instead, the water dominates and the alignment silently does nothing.
    combos = combine_regions(fids, pipeline.segmentation, gates, denom_sd,
                             sw=sw, hzppm=hzppm)
    # Its own directory. A study's anatomy fits are the handful of plots worth
    # looking at; sharing <scan>_fits with ~100 per-sub-voxel fits buried them.
    regions_dir = out_root / f"{scan_id}_regions"

    # The fit's title: every recon choice that changes the spectra, so two PDFs
    # are never mistaken for the same processing.
    if getattr(args, "spatial", "fermi") == "kirchner":
        note = f"kirchner({args.b0_source})"
        if args.ecc_zf:
            note += f"+{_ref_label(getattr(args, 'od_ecc_reference', 'brick'), args)}ecc"
    else:
        note = "fermi" if args.fermi else "nofermi"
        if args.ecc_zf:
            note += f"+zfecc({_ref_label(getattr(args, 'ecc_reference', 'brick'), args)})"
    if getattr(args, "ecc_per_coil", False):
        explicit = getattr(args, "ecc_per_coil_reference", "auto")
        note += ("+percoil" if explicit == "auto"
                 else f"+percoil({_ref_label(explicit, args)})")
    note += "+prewhite" if getattr(args, "prewhiten", False) else ""
    results = fit_regions(combos, template, regions_dir, scan_id=scan_id,
                          binary=args.lcmodel, note=note, workers=args.workers,
                          progress=progress)
    if not results:
        print("# no region had sub-voxels passing the gates", file=sys.stderr)
        return None

    write_manifest(regions_dir / f"{scan_id}_regions.csv", combos, results)
    # The reported table carries each region's GM/WM/CSF composition; the
    # estimator-comparison frame below does not (unchanged schema there).
    frame = summary_frame(combos, results, pipeline.metabolites,
                          tissue=pipeline.segmentation.tissue)
    frame = frame.assign(
        effective_voxels=frame["effective_voxels"].round(
            decimals_for("effective_voxels"))
    )
    # Spectral-quality gate: a region whose fitted spectrum is too broad or too
    # noisy for this acquisition class is FLAGGED (quality_pass/quality_note);
    # its values are kept, not blanked or dropped (so
    # the row and its FWHM/S/N stay as the reason). See analysis.gates.
    from ..analysis.gates import apply_spectrum_gate
    frame, flagged = apply_spectrum_gate(frame, gates, acq_class)
    _report_flagged(flagged, "region")
    frame.to_csv(out_root / f"{scan_id}_regional_results.csv", index=False)
    # Every metabolite LCModel returned, same schema, tissue and flags -- what the
    # browser's Core / Alternate / All selector reads. The Core file above stays
    # as it is so existing consumers see no new rows.
    write_regional_all(out_root, scan_id, combos, results,
                       pipeline.segmentation.tissue, gates, acq_class)
    # 🔑 The SAME fits, unfiltered (and UNGATED: the quality gate above applies
    # to the reported table only), for the estimator comparison. RH: default
    # that table to every metabolite -- it is consulted at study DESIGN time,
    # when the question is which metabolites this acquisition can support, and
    # answering it from the reporting set would beg the question. No refit: the
    # regional results already hold every metabolite LCModel returned, and
    # summary_frame(..., None) simply stops narrowing them.
    frame_all = summary_frame(combos, results, None).assign(
        effective_voxels=lambda f: f["effective_voxels"].round(
            decimals_for("effective_voxels"))
    )
    rendered = len(list(regions_dir.glob(f"{scan_id}_*.png")))
    print(f"# regional fits: {len(results)} regions, {rendered} plots -> {regions_dir}",
          file=sys.stderr)
    # ⚠️ Loud, because it is an ACQUISITION problem the recon can only mitigate.
    # Sub-voxels out of phase with each other cancel in the complex sum;
    # align_phase recovers them, but a large spread says the residual water in
    # this study was not T1/B1-insensitive and the data are worth a look.
    skewed = [(c.region, c.misalignment) for c in combos if c.misalignment > 0.05]
    if skewed:
        worst = ", ".join(f"{r} {m:.2f}" for r, m in
                          sorted(skewed, key=lambda x: -x[1])[:4])
        print(f"# ⚠ sub-voxel phase misalignment in {len(skewed)} region(s): "
              f"{worst} — residual water was not in phase across the grid; "
              f"the sum is phase-aligned, but check the acquisition",
              file=sys.stderr)
    print(frame.to_string(index=False))
    return frame, frame_all



def _compare_estimators(pipeline, config, noise, regional, out_root: Path,
                        scan_id: str) -> None:
    """Divergence between mean-of-ratios and ratio-of-means (§3.3).

    **Both sides are selected the same way.** The regional path never gates on
    the metabolite under study (§3.2's Kreis caveat, enforced in
    ``combine_regions``), so if the per-voxel side did, the comparison would be
    measuring the selection rule as much as the estimator. Measured on
    `testcsi53` that confound accounted for the whole apparent difference:
    +2.9 % with the metabolite gate on, −0.9 % with it matched, and the fraction
    of rows where mean-of-ratios was larger fell from 56 % to a coin-flip 47 %.
    (On `testcsi25` the gap survived matching, so the effect is real there.)

    The metabolite gate is off by default, so this normally costs nothing — but
    it re-aggregates rather than trusting the default, so re-enabling the gate
    for a study cannot silently confound the comparison.
    """
    import dataclasses

    from ..lcmodel.compare import KEY_TEXT, compare_estimators, summary
    from ..pipeline import run_pipeline
    from ..reporting.writer import format_frame

    # 🔑 EVERY metabolite, not the reporting set. RH: this table is consulted at
    # study DESIGN time -- "which metabolites can this acquisition support?" --
    # and narrowing it to the metabolites already chosen for reporting would
    # answer a different question. Long, and that is accepted: it is not a file
    # read on every run. The regional side is widened the same way, in
    # _fit_regions, so both estimators still cover the same rows.
    matched = dataclasses.replace(config.gates, metab_crlb_limit=None)
    per_voxel = run_pipeline(
        dataclasses.replace(config, gates=matched, metabolite_set="all"),
        spatial_noise=noise,
    ).results
    if config.gates.metab_crlb_limit is not None:
        # ⚠️ Both sides must be selected the same way; see this function's
        # docstring. The regional path never gates on the metabolite under
        # study, so leaving the gate on here would measure the selection rule.
        print("# estimator comparison re-aggregated without the metabolite gate, "
              "to match the regional path's selection", file=sys.stderr)

    comparison = compare_estimators(per_voxel, regional)
    if comparison.empty:
        return
    out = out_root / f"{scan_id}_estimator_comparison.csv"
    # 3 dp: these are differences between two estimates of the same ratio, and
    # the raw floats carry 16 places of arithmetic noise (0.010500000000000065).
    format_frame(comparison, decimals=3).to_csv(out, index=False)
    # The key travels with the table. Column names say which estimator they
    # came from, but "which is bigger and why" does not fit in a header, and
    # neither does the clash with regional_results.csv's ``_af``.
    key = out_root / f"{scan_id}_estimator_comparison_key.txt"
    key.write_text(KEY_TEXT)
    print(f"# estimators: {summary(comparison)}", file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    print(f"wrote {key}", file=sys.stderr)


def _plot_voxels(args, fids, grid, template, out_root: Path, scan_id: str) -> None:
    """Re-fit named sub-voxels with plotting on (§3.7's escape hatch).

    Deliberately a separate pass: the main loop suppresses plots with LPS=0, and
    re-running 81 fits to see one of them would be wasteful.
    """
    import dataclasses

    from ..lcmodel.plots import ps_to_png
    from ..lcmodel.raw import write_raw
    from ..lcmodel.runner import run_control
    from ..lcmodel.study import positions

    coords = positions(grid)
    fits_dir = out_root / f"{scan_id}_fits"
    fits_dir.mkdir(parents=True, exist_ok=True)

    wanted = []
    for item in args.plot_voxels:
        col, _, row = item.partition(",")
        try:
            wanted.append((int(col), int(row)))
        except ValueError:
            print(f"error: '{item}' is not COL,ROW", file=sys.stderr)
            return

    for col, row in wanted:
        if (col, row) not in coords:
            print(f"error: ({col},{row}) is outside the grid "
                  f"(Col {grid.col_min}-{grid.col_max}, "
                  f"Row {grid.row_min}-{grid.row_max})", file=sys.stderr)
            continue
        index = coords.index((col, row))
        stem = f"{scan_id}_c{col:02d}_r{row:02d}"
        raw = write_raw(fits_dir / f"{stem}.RAW", fids[index], stem)
        control = dataclasses.replace(
            template, raw=raw,
            tab=fits_dir / f"{stem}.tab", csv=fits_dir / f"{stem}.csv",
            ps=fits_dir / f"{stem}.PS",
            title=f"{scan_id} sub-voxel col={col} row={row}",
        )
        run_control(control, binary=args.lcmodel)
        try:
            ps_to_png(control.ps, fits_dir / f"{stem}.png")
        except Exception:
            pass
        print(f"# plotted sub-voxel ({col},{row}) -> {stem}.png", file=sys.stderr)


def _config_for(data_dir: Path, scan_id: str, csv_path: Path, pfile: Path,
                gates=None, zerofill: int | None = None):
    """Regions from both trees, CSV from what we just wrote.

    A thin wrapper over :meth:`PipelineConfig.from_recon` so the GUI and this
    CLI cannot drift on where a study's two halves live; the only difference is
    that a missing region file exits rather than raises.

    The generated tree is taken as **the CSV's own directory** rather than
    passed separately: that is the output root by construction, so the two can
    never be pointed at different places by a caller's mistake.
    """
    from ..io.config import PipelineConfig

    from ..io.config import NoRegionFiles

    kwargs = {"gates": gates} if gates is not None else {}
    kwargs["zerofill"] = zerofill
    try:
        return PipelineConfig.from_recon(
            data_dir, scan_id, csv_path, pfile_path=pfile,
            generated_dir=Path(csv_path).parent, **kwargs)
    except NoRegionFiles:
        raise  # a stage, not a failure — the caller decides
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc


def _overdiscrete_kwargs(args, pfile) -> dict:
    """``reconstruct`` kwargs for ``--spatial kirchner`` (empty for fermi)."""
    if getattr(args, "spatial", "fermi") != "kirchner":
        return {}
    from .overdiscrete import OverdiscreteSettings, sample_field_map
    from .pfile_data import read_layout

    settings = OverdiscreteSettings(factor=args.od_factor, srf_fwhm_mm=args.srf_fwhm_mm,
                                    b0_source=args.b0_source,
                                    ecc_reference=getattr(args, "od_ecc_reference", "brick"),
                                    ecc_poly_order=getattr(args, "ecc_poly_order", 4))
    out = dict(spatial="kirchner", overdiscrete=settings)
    if args.b0_source == "map":
        from ..imaging.dicom import load_b0map
        from ..imaging.discover import detect_exam, discover_exam_inputs
        from ..imaging.pfile import read_mrsi_geometry

        exam = detect_exam(args.data_dir) if args.data_dir else None
        ex = discover_exam_inputs(args.data_dir, exam) if exam else None
        from ..imaging.discover import phase_for
        map_path = phase_for(ex, pfile) if ex else None
        if map_path is None:
            raise SystemExit("error: --b0-source map, but no HOS field map was found "
                             "in the study")
        field, magnitude = load_b0map(map_path)
        n_fine = args.od_factor * read_layout(pfile).matrix[0]
        geom = read_mrsi_geometry(pfile, args.zerofill)
        out["field_hz"] = sample_field_map(geom, field, n_fine)
        args._b0_map_series = str(map_path)
        print(f"# B0 map: {Path(map_path).name} (last before this MRSI), sampled on a "
              f"{n_fine}x{n_fine} grid",
              file=sys.stderr)
    return out


def _fermi_kwargs(args, pfile) -> dict:
    if not args.fermi:
        return {}
    from .fermi import matlab_percentages
    from .pfile_data import read_layout

    matrix = read_layout(pfile).matrix[0]
    if getattr(args, "fermi_matlab", False):
        # Resolved against this study's own matrix: the MATLAB fixes the cutoff
        # as a fraction of it, so the percentages are matrix-independent but the
        # radius is not.
        diameter, transition = matlab_percentages(matrix)
        args.fermi_diameter, args.fermi_transition = diameter, transition
        print(f"# Fermi from the MATLAB's fixed parameters: diameter "
              f"{diameter:.1f}%, transition {transition:.1f}% (correct form)",
              file=sys.stderr)
    cutoff, kt = _fermi_params(args.fermi_diameter, args.fermi_transition, matrix)
    return {"fermi_cutoff": cutoff, "fermi_kt": kt}


#: Environment variable naming the LCModel basis set.
BASIS_ENV_VAR = "MRSI_BASIS"

#: Fallback basis path. ⚠️ This is the **development machine's** layout and will
#: not exist anywhere else, which is why ``$MRSI_BASIS`` exists: a basis set is a
#: ~10 MB binary that cannot live in the repository, so every other host has to
#: be told where its copy is. See ``docs/server_install.md`` §4.
DEFAULT_BASIS = (Path.home() / "Desktop/local_lcmodel/basis-sets"
                 / "slaser_30ms_37c_std.basis")


def _default_basis() -> Path:
    """``$MRSI_BASIS`` if set, else the development machine's path."""
    import os

    env = os.environ.get(BASIS_ENV_VAR)
    return Path(env).expanduser() if env else DEFAULT_BASIS


#: Environment variable naming the folder of basis sets the GUI offers to pick from.
BASIS_DIR_ENV_VAR = "MRSI_BASIS_DIR"
#: Basis-set file suffixes (LCModel writes either case).
BASIS_SUFFIXES = (".basis",)


def basis_dir() -> Path:
    """The standard basis-set folder: ``$MRSI_BASIS_DIR``, else the default basis's folder."""
    import os

    env = os.environ.get(BASIS_DIR_ENV_VAR)
    return Path(env).expanduser() if env else _default_basis().parent


def list_basis_sets(folder: Path | None = None) -> list[Path]:
    """The LCModel basis sets in ``folder`` (default :func:`basis_dir`), by name.

    Skips editor and backup files (``#name#``, ``name~``, ``.bak``, dot files);
    sub-folders are not searched. A missing folder gives an empty list.
    """
    folder = basis_dir() if folder is None else Path(folder)
    if not folder.is_dir():
        return []
    out = [f for f in folder.iterdir()
           if f.is_file() and f.suffix.lower() in BASIS_SUFFIXES
           and not f.name.startswith((".", "#"))]
    return sorted(out, key=lambda f: f.name.lower())


def _report_lipid_gate(result, settings, args) -> None:
    """Say how the lipid gate landed, because it fails QUIETLY at both ends.

    Too high a limit flags nothing that matters; too low a limit floods the
    grid, and then either the surface has no voxels to fit from or the flagged
    region is wider than it can reach. Both look like "no correction" in the
    output, so the counts have to be visible.
    """
    limit = getattr(args, "ecc_lipid_limit", None)
    if not limit:
        return
    from .ecc import gate_summary

    s = gate_summary(result.volume_pre_ecc, result.layout.spectral_width,
                     result.hzppm, limit)
    g = result.physical_grid()
    sl = (slice(g.row_min - 1, g.row_max), slice(g.col_min - 1, g.col_max))
    flagged = int(s["flagged"][sl].sum())
    unreachable = int(s["unreachable"][sl].sum())
    total = s["flagged"][sl].size
    print(f"# ECC lipid gate at {limit:g}: {flagged} of {total} sub-voxels "
          f"flagged, {unreachable} unreachable, surface fitted on "
          f"{s['pool']} voxels", file=sys.stderr)
    if s["pool"] == 0:
        print("#   ⚠️ NOTHING was corrected: every voxel is flagged, so there "
              "is no clean data left to fit the surface from. Raise the limit.",
              file=sys.stderr)
    elif unreachable:
        # ⚠️ The count that actually matters, and the one a flagged-total does
        # not reveal: at limit 0.3 on testcsi30 s8 only 65 of 165 were flagged,
        # which looks moderate, while HALF of them were too deep in the flagged
        # region for the surface to reach and were silently left alone.
        print(f"#   ⚠️ {unreachable} of the {flagged} flagged sub-voxels are "
              f"further than the fit can reach and were LEFT UNCORRECTED; a "
              f"higher limit flags fewer and reaches more.", file=sys.stderr)


def _acquisition_warnings(layout, pfile) -> list[str]:
    """Acquisition-level warnings for the log and the manifest (never fatal)."""
    from ..analysis.gates import freq_dir_warning
    w = freq_dir_warning(getattr(layout, "freq_dir", None), _series_desc(pfile))
    return [w] if w else []


def _acquisition_info(pfile) -> dict | None:
    try:
        from ..imaging.pfile import read_acquisition_info
        return read_acquisition_info(pfile)
    except Exception:                      # reporting only; never fail a fit over it
        return None


def _control_record(manifest_path: Path) -> dict | None:
    """Key LCModel settings, read back from one written sub-voxel .CONTROL."""
    from ..reporting.mrsinmrs import read_control
    scan = manifest_path.name[: -len("_recon_manifest.json")]
    ctl = next(iter(sorted((manifest_path.parent / f"{scan}_fits").glob("*.CONTROL"))), None)
    try:
        return read_control(ctl) if ctl else None
    except Exception:
        return None


def _write_manifest(path: Path, args, pfile: Path, result, noise, csv_path: Path,
                    fits=None, failures=None) -> Path:
    from ..lcmodel.control import basis_hzpppm
    from ..lcmodel.runner import default_binary

    """Record what produced this output.

    §3.7: a result copied out of context otherwise loses its provenance — and
    with recon parameters that change the numbers (Fermi strength, ECC placement,
    the extrapolation rule), "which settings produced this?" is a question that
    will be asked. Written next to the CSV so the two travel together.
    """
    import mrs_core

    from .. import __version__

    payload = {
        # 🔑 Which version produced this tree. 0.9.0 re-baselined every fitted
        # number (the anatomy pairing off-by-one, and per-coil ECC becoming the
        # default), so "can these two studies be pooled?" is answerable only if
        # each output says what made it. See docs/changelog.md.
        "pipeline_version": __version__,
        # The shared recon core (ECC, HSVD, PWS, LCModel I/O) is versioned
        # separately since 2026-09-28; both together say what made the numbers.
        "mrs_core_version": mrs_core.__version__,
        "pfile": str(pfile),
        "csv": str(csv_path),
        # Sub-voxels LCModel would not fit. They are missing from the CSV, so
        # the manifest is where a result copied out of context can still say
        # that its N is short and which cells are absent.
        "dropped_subvoxels": [
            {"col": f.col, "row": f.row, "reason": f.reason}
            for f in (failures or [])
        ],
        # Which fitter produced this. ⚠️ Not cosmetic: LCModel versions differ
        # between machines (6.3-1J, -1N and -1R were all in play across a laptop
        # and one server), and a results CSV alone could not say which one made
        # it — you had to go hunting in a .tab. Numbers from different versions
        # are not poolable without checking they agree.
        "lcmodel": {
            "binary": str(Path(args.lcmodel).expanduser() if args.lcmodel
                          else default_binary()),
            # Read back from the fits rather than by invoking the binary: this
            # is the version that actually produced these numbers.
            "version": next((f.version for f in (fits or []) if f.version), None),
            "basis": str(args.basis or _default_basis()),
            "basis_source": getattr(args, "basis_source", "--basis" if args.basis else "default"),
            # --gaba-fit nomm: a second regional fit without the MM/lipid basis,
            # reported for GABA only (lcmodel/gaba_nomm.py).
            "gaba_fit": getattr(args, "gaba_fit", "default"),
            # LCModel's metabolite ratio priors (False = NORATO; Lip/MM kept).
            "ratio_priors": getattr(args, "ratio_priors", False),
        },
        "acquisition": {
            "coils": result.layout.n_coils,
            "coils_combined": (len(result.coils_used) if result.coils_used is not None
                               else result.layout.n_coils),
            "matrix": list(result.layout.matrix),
            # GE rhi_freq_dir (2 = validated orientation; 1 = phase/frequency swap,
            # reoriented in recon -- see spatial.reorient_freq_dir).
            "freq_dir": getattr(result.layout, "freq_dir", None),
            "points": result.layout.points,
            "zerofill": result.zerofill,
            # What rhr_rh_user4 asked for; not used (imaging.pfile.DEFAULT_ZEROFILL).
            "header_zerofill": result.geometry.header_zerofill,
            "spectral_width_hz": result.layout.spectral_width,
            # For the SVS tCr anchor (quant.anchor): an SVS voxel only anchors
            # this scan at the same TE.
            "te_ms": _te_ms(pfile),
            # Both fields, because ppm is the link between them: the data's
            # own frequency (used as HZPPPM) and the basis', which was
            # collected on a different scanner.
            "center_frequency_mhz": round(result.hzppm, 6),
            "basis_center_frequency_mhz": round(
                basis_hzpppm(args.basis or _default_basis()), 6),
            # For reporting (mrsi-mrsinmrs): what the header says about the
            # scanner and protocol, and the prescription.
            "tr_ms": result.geometry.tr_ms if result.geometry.tr_ms == result.geometry.tr_ms else None,
            "series_desc": result.geometry.series_desc,
            "psd": result.geometry.psd,
            "fov_mm": [float(f) for f in result.geometry.fov],
            "slice_thickness_mm": float(result.geometry.slice_thickness),
            "press_size_mm": [float(v) for v in result.geometry.press_size],
            "press_center_ras": [round(float(v), 3) for v in result.geometry.press_center],
            "info": _acquisition_info(pfile),
        },
        # The LCModel control every fit used (one sub-voxel's .CONTROL is the template).
        "lcmodel_control": _control_record(path),
        "recon": {
            "spatial": result.spatial,
            "overdiscrete": (dict(result.overdiscrete,
                                  b0_map=getattr(args, "_b0_map_series", None))
                             if result.overdiscrete else None),
            "fermi": bool(args.fermi) and result.spatial == "fermi",
            "fermi_diameter_pct": args.fermi_diameter if args.fermi else None,
            "fermi_transition_pct": args.fermi_transition if args.fermi else None,
            "fermi_legacy": bool(args.fermi_legacy) if args.fermi else None,
            "ecc_acquired_grid": args.ecc_extrapolation if args.ecc else None,
            "ecc_post_zerofill": args.ecc_extrapolation if args.ecc_zf else None,
            # Where SAGE puts it. Recorded because it changes every number in
            # the file and nothing else in the output would reveal it.
            "ecc_per_coil": (args.ecc_extrapolation
                             if args.ecc_per_coil else None),
            "ecc_per_coil_reference": (_per_coil_reference(args)
                                       if args.ecc_per_coil else None),
            # brick = original brick-wall reference (rings: +-40 Hz sidebands);
            # smooth = taper + phase model. Changes every number in the file.
            "ecc_reference": getattr(args, "ecc_reference", "brick"),
            # Water low-pass centred on each voxel's water, every ECC stage.
            "ecc_water_centred": bool(getattr(args, "ecc_water_centred", False)) or None,
            # Recorded only where a polynomial reference actually ran.
            "ecc_poly_order": (getattr(args, "ecc_poly_order", 4) if any(
                r in ("poly", "poly_eddy") for r in (
                    getattr(args, "ecc_reference", ""),
                    _per_coil_reference(args) if args.ecc_per_coil else "",
                    getattr(args, "od_ecc_reference", "")
                    if getattr(args, "spatial", "fermi") == "kirchner" else ""))
                else None),
            "od_ecc_reference": (getattr(args, "od_ecc_reference", "brick")
                                 if getattr(args, "spatial", "fermi") == "kirchner" else None),
            # HSVD residual-water removal. Recorded because, like ECC placement,
            # it changes every fitted number near the water-adjacent metabolites.
            "remove_water": (
                {"method": "hsvd", "cutoff_hz": args.water_cutoff_hz,
                 "order": args.water_order,
                 "fit": getattr(args, "water_fit", WATER_DEFAULT_FIT)}
                if getattr(args, "remove_water", False) else None),
            "prewhiten": bool(args.prewhiten),
            # Coil-space nulling of an early out-of-band artefact (None = off).
            "null_early_component": result.nulling,
            # Channels left out of the combination (0-based), or None for all.
            "exclude_coils": (sorted(set(args.exclude_coils))
                              if getattr(args, "exclude_coils", None) else None),
        },
        "n_independent": {
            "source": "measured",
            "whole_grid": round(noise.effective_n(), 3),
            "n_subvoxels": noise.n_voxels,
            "tail_samples": noise.n_samples,
            "tail_start_ms": round(float(getattr(args, "noise_tail_ms", 500.0)), 1),
        },
        "quality_gate": _quality_record(_gates_from(args), _series_desc(pfile)),
        # e.g. a subcortical scan acquired with the phase/frequency swap; the
        # study page shows these beside the scan (web/discovery.scan_warnings).
        "acquisition_warnings": _acquisition_warnings(result.layout, pfile),
        "water_qc": (
            None if result.water is None
            else {
                "out_over_in_median": round(result.water.median_ratio, 4),
                "out_over_in_max": round(float(result.water.ratio.max()), 4),
                "flagged_channels": result.water.flagged,
            }
        ),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def _te_ms(pfile: Path) -> float | None:
    from ..imaging.pfile import read_mrsi_geometry
    try:
        te = read_mrsi_geometry(pfile).te_ms
        return round(te, 3) if te == te else None
    except Exception:  # noqa: BLE001 - provenance only; never fail a fitted run
        return None


def _series_desc(pfile: Path) -> str:
    from ..imaging.pfile import read_mrsi_geometry
    try:
        return read_mrsi_geometry(pfile).series_desc
    except Exception:  # noqa: BLE001 - provenance only; never fail a fitted run
        return ""


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
