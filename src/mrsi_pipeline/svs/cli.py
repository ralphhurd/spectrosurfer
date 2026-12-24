"""``mrsi-svs`` — reconstruct, fit and locate every single-voxel series in a study.

    uv run mrsi-svs --data-dir ~/Desktop/MRS_data/testcsi_test --out-dir ~/out

Single-voxel series are discovered the same way everything else in this package
is: by looking at the study directory. Every ``<exam>_<series>_*pfile.7`` whose
acquisition matrix is 1x1 is an SVS voxel; the MRSI file in the same folder is
skipped by that test, not by a naming convention. A Siemens session (single-voxel
MR Spectroscopy DICOM, one folder per acquisition) is read too: each repeat is a
voxel (svs<series>) plus a registered average (svsavg<first series>), as tCr
ratios -- no water reference is exported.

Everything downstream of the combined FID is the MRSI code unchanged — the same
LCModel control and basis, the same ``fit_regions``, the same figure panels and
the same output root. What is written is named for the series, so a study with
two voxels and an MRSI grid has three sets of fits that never collide.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..imaging.pfile import MRSIGeometry, read_mrsi_geometry
from ..lcmodel.control import LCModelControl
from ..lcmodel.regional import RegionCombination, fit_regions, summary_frame
from ..recon.cli import _default_basis
from ..recon.water_removal import (
    DEFAULT_CUTOFF_HZ as WATER_DEFAULT_CUTOFF_HZ,
    DEFAULT_FIT as WATER_DEFAULT_FIT,
    DEFAULT_ORDER as WATER_DEFAULT_ORDER,
)
from ..quant.relaxation import (
    WaterScale, fallback_scaling, water_scaling,
)
from .compose import (CSF_WARN_FRACTION, compose, coverage_note, volume_ml,
                      write_composition)
from .pfile import NotSingleVoxel, read_svs_layout
from ..cli.help_format import NoHyphenBreakRawDescription
from .recon import (DEFAULT_TARGET_RESIDUAL, PWS_LINESHAPE_WARN, SVSResult,
                    reconstruct_pfile, reconstruct_preaveraged, reconstruct_spf)

#: ``<exam>_<series>_<n>...pfile.7`` — exam, series, and the pass number ``n``.
_SERIES_RE = re.compile(r"^(\d+)_(\d+)_(\d+)")


def _disambiguate(found: "list[tuple[int, int, str, Path]]") -> "list[tuple[str, Path]]":
    """``[(id, pfile)]`` with a repeated series disambiguated by its pass number.

    A series with a single P-file keeps its plain number (``3``). Two acquisitions
    of the same series -- a default and a modified single voxel staged into one
    study, say -- would otherwise both be named ``svs3`` and overwrite each other;
    they gain the pass number instead (``3_1``, ``3_2``). Non-canonical files
    (series 0) keep their unique stem.
    """
    from collections import Counter

    counts = Counter(se for se, _, _, _ in found)
    out = []
    for se, pn, se_str, pfile in sorted(found):
        ident = f"{se_str}_{pn}" if (se and counts[se] > 1) else se_str
        out.append((ident, pfile))
    return out


def _base_series(ident: str) -> int:
    """The plain series number behind an id (``3`` from ``3`` or ``3_1``)."""
    head = str(ident).split("_")[0]
    return int(head) if head.isdigit() else 0


def _sort_series(ident: str) -> float:
    """Sort key: a repeat by its series, a Siemens average (``avg34``) after them."""
    ident = str(ident)
    if ident.startswith("avg") and ident[3:].isdigit():
        return 1e6 + int(ident[3:])          # after every repeat
    return _base_series(ident)


def _remove_water(result: SVSResult, args) -> SVSResult:
    """HSVD-clean the leftover residual water from the combined FID, if enabled.

    Applied after PWS (or after ECC on the reference-less SPF files): PWS scales
    the *acquired* water out, but the shape mismatch it leaves is still a large
    peak beside the metabolites. Off with ``--no-remove-water``.
    """
    if not getattr(args, "remove_water", False):
        return result
    from dataclasses import replace
    from ..recon.water_removal import remove_water
    clean = remove_water(result.fid, result.spectral_width,
                         order=args.water_order, cutoff_hz=args.water_cutoff_hz,
                         fit=getattr(args, "water_fit", WATER_DEFAULT_FIT))
    return replace(result, fid=clean)


def discover_svs(data_dir: str | Path) -> list[tuple[str, Path]]:
    """``(series, pfile)`` for every single-voxel acquisition in ``data_dir``.

    Sorted by series number. A P-file that is not single-voxel is skipped
    silently — that is the MRSI acquisition, and it is *expected* to be there.
    """
    found: list[tuple[int, int, str, Path]] = []
    for folder in sorted(Path(data_dir).expanduser().glob("*pfile.7")):
        match = _SERIES_RE.match(folder.name)
        for pfile in sorted(folder.glob("P*.7")):
            try:
                read_svs_layout(pfile)
            except NotSingleVoxel:
                continue
            except ValueError as exc:
                # a layout this reader does not know (e.g. nfl_press_v1's frame split):
                # skip that voxel, say so, and fit the others (RH, 2026-11-14, NAC study)
                print(f"# skipped {pfile.name}: {exc}", file=sys.stderr)
                continue
            if match:
                found.append((int(match.group(2)), int(match.group(3)),
                              match.group(2), pfile))
            else:
                found.append((0, 0, pfile.stem, pfile))
            break
    return _disambiguate(found)


def discover_spf(data_dir: str | Path) -> list[tuple[str, Path]]:
    """``(series, pfile)`` for every SIAM/SPF acquisition in ``data_dir``.

    These are phase-encoded files whose PRESS box is smaller than one acquired
    voxel — see :func:`~mrsi_pipeline.svs.pfile.is_spf`. They are handled here
    rather than by ``mrsi-recon`` because there is no spatial information in
    them: the deliverable is one spectrum, saved beside the single-voxel results.
    """
    from .pfile import is_spf

    data_dir = Path(data_dir).expanduser()
    found: list[tuple[int, int, str, Path]] = []
    for folder in sorted(data_dir.glob("*pfile.7")):
        match = _SERIES_RE.match(folder.name)
        for pfile in sorted(folder.glob("P*.7")):
            if not is_spf(pfile):
                continue
            if match:
                found.append((int(match.group(2)), int(match.group(3)),
                              match.group(2), pfile))
            else:
                found.append((0, 0, pfile.stem, pfile))
            break
    # ⚠️ Also accept BARE P-files sitting directly in the study directory. The
    # Flywheel layout nests each series in its own <exam>_<series>_<n>_pfile.7
    # folder, but SPF data arrives as a flat directory of P-files (RH's example,
    # ~/Desktop/piglet_3t3_5_7_24). Without this the discovery finds nothing and
    # reports "no SPF files" for a directory full of them.
    for pfile in sorted(data_dir.glob("P*.7")):
        if pfile.is_dir() or not is_spf(pfile):
            continue
        found.append((0, 0, pfile.stem, pfile))
    return _disambiguate(found)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=NoHyphenBreakRawDescription)
    from .. import __version__
    p.add_argument("--version", action="version",
                   version=f"mrsi-svs {__version__}",
                   help="Print the pipeline version and exit. Output trees record\nit too, in the recon manifest.")
    p.add_argument("--data-dir", type=Path, required=True,
                   help="Study directory holding the T1, phase map and P-files, "
                        "or a Siemens session (or a folder above one) with "
                        "single-voxel MR Spectroscopy DICOMs.")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="Where everything derived is written. Use the same "
                        "directory as mrsi-recon and mrsi-segment.")
    p.add_argument("--scan-id", help="Defaults to the study's detected scan id.")
    p.add_argument("--series", action="append",
                   help="Restrict to these series numbers; repeatable. A "
                        "Siemens average is avg<first series>, e.g. avg34.")

    r = p.add_argument_group("reconstruction")
    r.add_argument("--no-ecc", action="store_true",
                   help="Skip per-frame eddy-current correction. Also disables "
                        "PWS, which depends on it.")
    r.add_argument("--exclude-coils", type=int, nargs="+", default=None, metavar="N",
                   help="Leave these receive channels (0-based) out of the combination.")
    r.add_argument("--no-pws", action="store_true",
                   help="Skip pure water subtraction and fit the residual as "
                        "acquired.")
    r.add_argument("--ecc-per-frame", action="store_true",
                   help="LEGACY: phase each SUPPRESSED frame to its own residual "
                        "water (the pre-2026-09 behaviour) instead of referencing "
                        "the acquired unsuppressed water coherently for both the "
                        "metabolite and water frames. The default (coherent, "
                        "reference-based) is what lets PWS cancel the mechanical "
                        "gradient sidebands and gives sharper lines; the per-frame "
                        "path de-cohered the sidebands and, on a strongly "
                        "suppressed train, amplified them. Use only to reproduce "
                        "pre-fix numbers.")
    r.add_argument("--align-frequency", action="store_true",
                   help="Align each average onto the median water frequency "
                        "before ECC. OFF by default: measured drift on the "
                        "example study is only ~1.5 Hz and enabling this made "
                        "LCModel's linewidth worse on both voxels.")
    r.add_argument("--target-residual", type=float, default=DEFAULT_TARGET_RESIDUAL,
                   help="Residual water to leave, as a fraction of the "
                        "unsuppressed reference (default %(default)s = remove it "
                        "all). The fit has no use for residual water beyond "
                        "loading LCModel's spline; the pre-subtraction spectrum "
                        "is kept for the temperature and line-shape "
                        "measurements that do need it.")
    r.add_argument("--remove-water", dest="remove_water",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="After PWS, model the leftover residual water by HSVD and "
                        "subtract its full complex lineshape (absorptive base + "
                        "dispersive wing). OFF by default: ECC + PWS (which uses "
                        "the acquired water reference) already handle most of the "
                        "residual-water dispersion; HSVD is an opt-in extra that "
                        "trims the remaining wing but adds noise and can "
                        "over-subtract. --remove-water enables it.")
    r.add_argument("--water-cutoff-hz", type=float,
                   default=WATER_DEFAULT_CUTOFF_HZ, metavar="HZ",
                   help="HSVD keeps components within this of the carrier as "
                        f"water (default {WATER_DEFAULT_CUTOFF_HZ:g}).")
    r.add_argument("--water-order", type=int, default=WATER_DEFAULT_ORDER,
                   metavar="K", help=f"HSVD model order (default {WATER_DEFAULT_ORDER}).")
    r.add_argument("--water-fit", default=WATER_DEFAULT_FIT, choices=("joint", "kept"),
                   help="HSVD water amplitudes: 'joint' (default) fits every "
                        "component together; 'kept' is the pre-2026-09-23 "
                        "water-only fit, which over-subtracts near water.")

    f = p.add_argument_group("fitting and anatomy")
    f.add_argument("--basis", type=Path, help="LCModel basis; defaults to $MRSI_BASIS.")
    f.add_argument("--lcmodel", type=Path, help="LCModel binary.")
    f.add_argument("--ratio-priors", dest="ratio_priors",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="LCModel's built-in metabolite soft constraints (ratio priors). "
                        "OFF by default since 0.11.7 (dropped via NORATO); --ratio-priors "
                        "keeps them. The Lip/MM and -CrCH2 priors always stay on.")
    f.add_argument("--labels", type=Path,
                   help="Labelled volume for the tissue composition. Defaults to "
                        "the one mrsi-segment cached under --out-dir.")
    f.add_argument("--fig-fov", type=float, default=None,
                   help="Field of view (mm) for the per-voxel figures. Default "
                        "is 3x the largest box dimension ACROSS ALL voxels, so "
                        "every panel in a study is at the same zoom and they "
                        "can be compared directly.")
    f.add_argument("--sample-mm", type=float, default=1.0,
                   help="Projection lattice spacing (default %(default)s).")
    f.add_argument("--no-fit", action="store_true", help="Reconstruct only.")
    f.add_argument("--no-figures", action="store_true",
                   help="Skip the per-voxel figures.")

    q = p.add_argument_group("absolute quantification")
    q.add_argument("--water-scale", dest="water_scale", action="store_true",
                   default=True,
                   help="Report absolute (water-scaled) concentrations for SVS "
                        "with an unsuppressed water reference. ON by default. "
                        "Uses the CSDE-free acquired water plus a tissue-weighted "
                        "WCONC/ATTH2O and 3T literature T2/T1 (Gasparovic 2006; "
                        "Wansapura 1999; Stanisz 2005; Mlynarik 2001), adding "
                        "conc_af (apparent), conc_mM_af (T2-corrected, "
                        "CSF-corrected, 2 decimals, every metabolite but "
                        "MM/lipids) and conc_mM_source to the results CSV. The "
                        "study's cortical MRSI tables are then re-anchored "
                        "(conc_mM_est).")
    q.add_argument("--no-water-scale", dest="water_scale", action="store_false",
                   help="Disable water scaling; report tCr ratios only "
                        "(the pre-0.9.2 behaviour).")
    from ..recon.cli import _add_quality_gate_args
    _add_quality_gate_args(p.add_argument_group(
        "quality gate (each voxel judged by its own acquisition's class)"))
    return p


def cached_labels(out_dir: Path, scan_id: str) -> Path | None:
    """The labelled volume ``mrsi-segment`` left under ``out_dir``, if any."""
    from ..segmentation.fastsurfer import SEG_RELPATH

    path = out_dir / f"{scan_id}_seg" / scan_id / SEG_RELPATH
    return path if path.exists() else None


def _combination(series: str, result: SVSResult,
                 kind: str = "svs") -> RegionCombination:
    """Wrap one voxel as the thing ``fit_regions`` fits.

    ⚠️ ``mask_values``/``weights`` are MRSI provenance — which sub-voxels went
    into a regional average, at what weights. A single voxel has none: it is one
    acquisition, not a combination. They are set to a single unit weight so the
    reported ``n_voxels``/``effective_voxels`` read 1, which is true, rather
    than 0, which would look like a failed combination.
    """
    return RegionCombination(region=f"{kind}{series}", fid=result.fid,
                             mask_values=[1], weights=[1.0])


#: This run's manual ROI (segmentation.manual_roi), when the study has one:
#: ``sets`` -- its roi_<name> tokens (added to every composition), ``water`` --
#: token -> water content for the ROIs that have one set, ``water_labels`` -- the
#: labels the water scaling composes (only those ROIs applied), ``sample_mm``.
_RUN_ROI: dict = {}


def _compose(labels, geom, sample_mm: float):
    """The box composition, with the study's manual-ROI tokens when it has some."""
    from ..segmentation.project import default_label_sets

    sets = default_label_sets()
    sets.update(_RUN_ROI.get("sets", {}))
    return compose(labels, geom, label_sets=sets, sample_mm=sample_mm)


def _water_composition(geom, composition):
    """The composition the WATER SCALING uses: an ROI with no water content set
    keeps the FastSurfer tissue underneath, so it is re-composed without them."""
    if not _RUN_ROI.get("sets") or getattr(geom, "press_center", None) is None:
        return composition
    return _compose(_RUN_ROI["water_labels"], geom, _RUN_ROI.get("sample_mm", 1.0))


def _apply_water_scale(combo: RegionCombination, result: SVSResult,
                       geom: MRSIGeometry, composition: dict | None,
                       series: str) -> WaterScale | None:
    """Attach the water reference and tissue-water WCONC/ATTH2O to ``combo``.

    Returns the :class:`WaterScale` used (for logging) or ``None`` when scaling
    could not be set up. The metabolite side stays ``ATTMET=1``; the fully-relaxed
    per-metabolite correction is applied to the results frame later.
    """
    te, tr = geom.te_ms, geom.tr_ms
    if not (math.isfinite(te) and math.isfinite(tr)):
        print(f"# WARNING svs{series}: no TE/TR in the header, so no water "
              f"scaling — reported as tCr ratios.", file=sys.stderr)
        return None
    if composition is not None and sum(composition.get(t, 0.0)
                                       for t in ("gm", "wm", "csf")) > 0:
        # Labelled CSF only; the sulcal remainder counts as grey matter (see
        # compose.scaling_fractions for the 2026-09-30 test behind this).
        from .compose import scaling_fractions
        roi_water = _RUN_ROI.get("water", {})
        scale = water_scaling(
            scaling_fractions(_water_composition(geom, composition), roi_water), te, tr,
            roi_water=roi_water)
        if scale.low_coverage:
            print(f"# NOTE svs{series}: the segmentation covers little of the "
                  f"box; water scaling used a partial composition.",
                  file=sys.stderr)
    else:
        scale = fallback_scaling(te, tr)
        print(f"# NOTE svs{series}: no segmentation — water scaling assumes a "
              f"white-matter voxel (WCONC {scale.wconc:.0f}).", file=sys.stderr)
    combo.water = result.water
    combo.wconc = scale.wconc
    combo.atth2o = scale.atth2o
    combo.attmet = 1.0
    return scale


def _read_nifti(series, files, args, comp_labels, labels, out_dir, scan_id,
                results, geometries, combos) -> int:
    """One NIfTI-MRS single voxel through our own combine / ECC / PWS (svs/nifti.py).
    Returns a non-zero exit status to stop the run (basis mismatch, bad file)."""
    import types

    from ..io.nifti_mrs import NiftiMRS
    from ..io.nifti_mrs import BasisMismatch, resolve_basis
    from .nifti import reconstruct_nifti
    metab_path, water_path = files
    if getattr(args, "exclude_coils", None):
        print(f"error: --exclude-coils is supported for GE single voxels only (svs{series})",
              file=sys.stderr)
        return 2
    head = NiftiMRS(metab_path)
    try:
        basis, source = resolve_basis(metab_path, args.basis, _default_basis())
    except (BasisMismatch, FileNotFoundError) as e:
        print(f"error: svs{series}: {e} The default basis is GE sLASER TE 30 ms.", file=sys.stderr)
        return 2
    # one LCModel template per run (fit_regions), so every voxel must share a basis
    args.voxel_bases = {**getattr(args, "voxel_bases", {}), series: (Path(basis), source)}
    try:
        result, geom, m = reconstruct_nifti(
            metab_path, water_path, ecc=not args.no_ecc,
            pws=not (args.no_pws or args.no_ecc), align_freq=args.align_frequency,
            target_residual=args.target_residual)
    except ValueError as e:
        print(f"error: svs{series}: {e}", file=sys.stderr)
        return 2
    where = f"{volume_ml(geom):.2f} mL" if geom is not None else "no position in the affine"
    ref = (f"water reference {water_path.name}: ECC and coil weights from it, residual water "
           f"{100 * result.residual_before:.2f}% -> "
           + (f"{100 * result.residual_after:.2f}%" if result.residual_after is not None
              else "not subtracted")
           if water_path else "no water reference: "
           + ("ECC from residual water" if result.ecc_applied else "no ECC") + ", ratios to tCr only")
    print(f"# svs{series}: NIfTI-MRS {metab_path.name}, {m.sequence or 'sequence not stated'}, "
          f"TE {float(m.echo_time_s) * 1000:g} ms, {result.n_coils} coils, {result.n_average} "
          f"frames, {where}; {ref}", file=sys.stderr)
    result = _remove_water(result, args)
    results[series] = result
    if geom is not None:
        geometries[series] = geom
    combo = _combination(series, result, "svs")
    composition = (_compose(comp_labels, geom, args.sample_mm)
                   if labels is not None and geom is not None else None)
    if args.water_scale and water_path is not None:
        te = float(m.echo_time_s) * 1000 if m.echo_time_s is not None else float("nan")
        tr = float(m.repetition_time_s) * 1000 if m.repetition_time_s is not None else float("nan")
        _apply_water_scale(combo, result, geom or types.SimpleNamespace(te_ms=te, tr_ms=tr),
                           composition, series)
    combos.append(combo)
    if composition is not None:
        path = write_composition(out_dir / f"{scan_id}_svs{series}_composition.csv",
                                 composition, geom, sample_mm=args.sample_mm)
        print(f"wrote {path}", file=sys.stderr)
    return 0


def _read_siemens(series: str, files: list[Path], exclude_coils=()
                  ) -> tuple[SVSResult, MRSIGeometry]:
    """One Siemens voxel: a DICOM repeat, the registered average of several, or a raw
    twix ``.dat`` (coils combined and averages registered here)."""
    from .siemens import read_siemens_svs, register_average, to_svs_result

    if len(files) == 1 and files[0].suffix.lower() == ".dat":
        from .twix import read_twix_svs
        r = read_twix_svs(files[0], exclude_coils=exclude_coils or ())
        geom = r.geometry
        dropped = (f", coils {', '.join(str(c) for c in r.excluded_coils)} left out"
                   if r.excluded_coils else "")
        print(f"# svs{series}: Siemens twix {files[0].name}: {r.sequence or geom.psd} "
              f"TE {geom.te_ms:g} ms, {r.n_average} averages, {r.n_coils} coils combined "
              f"here ({r.coil_combine}){dropped}; registered, drift "
              f"{r.drift_hz[0]:+.2f} to {r.drift_hz[1]:+.2f} Hz, coherence "
              f"{r.coherence:.3f}; {volume_ml(geom):.2f} mL, {r.hzppm:.3f} MHz",
              file=sys.stderr)
        print(f"# svs{series}: no water reference in the twix, so no ECC, PWS or water "
              f"scaling (ratios to tCr only)", file=sys.stderr)
        result = to_svs_result(r.fid, r.spectral_width, r.hzppm, r.n_average)
        result.n_coils = r.n_coils
        return result, geom

    reads = [read_siemens_svs(f) for f in files]
    first = reads[0]
    geom = first.geometry
    n_average = sum(r.n_average for r in reads)
    if len(reads) > 1:
        fid, drifts, coherence = register_average([r.fid for r in reads],
                                                  first.spectral_width)
        numbers = ", ".join(str(r.series_number) for r in reads)
        print(f"# svs{series}: registered average of {len(reads)} Siemens repeats "
              f"(series {numbers}), drift {min(drifts):+.2f} to {max(drifts):+.2f} Hz, "
              f"coherence {coherence:.3f}", file=sys.stderr)
    else:
        fid = first.fid
        print(f"# svs{series}: Siemens {geom.series_desc or 'SVS'}, {n_average} averages "
              f"(coil-combined on the scanner), {volume_ml(geom):.2f} mL, "
              f"TE {geom.te_ms:g} ms", file=sys.stderr)
    # Said once per voxel: the numbers mean something different from a GE voxel.
    print(f"# svs{series}: no water reference exported, so no ECC, PWS or water "
          f"scaling (ratios to tCr only); PRESS fitted with the sLASER basis, so "
          f"coupled metabolites are biased", file=sys.stderr)
    return to_svs_result(fid, first.spectral_width, first.hzppm, n_average), geom


def _is_twix(files: list[Path] | None) -> bool:
    return bool(files) and all(f.suffix.lower() == ".dat" for f in files)


def _twix_sequence(psd: str) -> str:
    """PRESS / STEAM / sLASER from a twix voxel's sequence file name."""
    from .twix import sequence_label
    return sequence_label({"MeasYaps": {("tSequenceFileName",): psd}})


def _add_absolute_concentrations(frame, combos, fits, voxels, geometries):
    """Add absolute-concentration columns to the SVS results frame.

    Three columns, and only for water-scaled regions (SPF and ``--no-water-scale``
    stay ``NaN``, never a ratio masquerading as a concentration):

    * ``conc_af`` — LCModel's water-scaled *apparent* concentration (``ATTMET=1``,
      i.e. metabolite relaxation uncorrected), read straight from the fit.
    * ``conc_mM_af`` — the relaxation-corrected value, ``conc_af`` divided by the
      metabolite's 3T T2 factor, to 2 decimals (``reporting.writer.decimals_for``).
      Every metabolite gets one (collaborator request, 2026-09-29): a metabolite
      with no literature T2 uses :data:`~mrsi_pipeline.quant.relaxation.ASSUMED_T2_MS`,
      and an LCModel sum row (``NAA+NAAG``, ``Cre+PCr``, ...) is the sum of its
      parts. Macromolecule and lipid components stay ``NaN`` -- they are LCModel's
      simulated baseline terms, not metabolites in mM.
    * ``conc_mM_source`` — ``literature``, ``assumed T2``, ``sum`` or
      ``sum (assumed T2)``, so no assumed value is silent.

    ``conc_af`` is deliberately kept beside ``conc_mM_af`` so the correction is
    auditable. This is SVS-only: the shared ``summary_frame`` is untouched, so
    MRSI regional output is unchanged.
    """
    from ..quant.relaxation import is_macromolecule_or_lipid, metabolite_factor_or_assumed
    from ..reporting.writer import decimals_for

    scaled = {c.region for c in combos if c.water is not None}
    region_te = {
        f"{kind}{series}": g.te_ms
        for series, _pfile, kind in voxels
        if (g := geometries.get(series)) is not None
    }
    tables = {region: tab.by_metabolite() for region, tab in fits.items()}

    def _apparent(region: str, metabolite: str) -> float:
        entry = tables.get(region, {}).get(metabolite)
        return float("nan") if entry is None else entry.concentration

    def _single(region: str, metab: str) -> tuple[float, str]:
        conc = _apparent(region, metab)
        te = region_te.get(region, float("nan"))
        if not (math.isfinite(te) and math.isfinite(conc)):
            return float("nan"), ""
        factor, source = metabolite_factor_or_assumed(metab, te)
        if factor is None or factor <= 0:
            return float("nan"), ""
        return conc / factor, source

    def _cols(row) -> pd.Series:
        region, metab = row["structure"], row["metabolite"]
        nan = pd.Series({"conc_af": float("nan"), "conc_mM_af": float("nan"),
                         "conc_mM_source": ""})
        if region not in scaled:
            return nan
        conc = _apparent(region, metab)
        parts = metab.split("+")
        if len(parts) > 1 and not is_macromolecule_or_lipid(metab) \
                and all(p in tables.get(region, {}) for p in parts):
            values = [_single(region, p) for p in parts]
            if all(math.isfinite(v) for v, _ in values):
                assumed = any(src == "assumed T2" for _, src in values)
                mM = sum(v for v, _ in values)
                return pd.Series({"conc_af": conc, "conc_mM_af": mM,
                                  "conc_mM_source": "sum (assumed T2)" if assumed else "sum"})
            return pd.Series({"conc_af": conc, "conc_mM_af": float("nan"),
                              "conc_mM_source": ""})
        mM, source = _single(region, metab)
        return pd.Series({"conc_af": conc, "conc_mM_af": mM, "conc_mM_source": source})

    frame = frame.copy()
    frame[["conc_af", "conc_mM_af", "conc_mM_source"]] = frame.apply(_cols, axis=1)
    frame["conc_mM_af"] = frame["conc_mM_af"].astype(float).round(decimals_for("conc_mM_af"))
    return frame


def write_svs_manifest(out_dir: Path, scan_id: str, source: Path, data_dir: Path,
                       voxels: list[str], exclude_coils=None) -> Path:
    """``<scan_id>_svs_manifest.json``: where the single voxels came from, which the
    results tables do not say -- the source folder (as given, not a staging copy),
    the exam (the figures are filed as ``<exam>_figures``) and, per voxel, the
    receive channels left out. Merged per voxel, so a ``--series`` rerun keeps the
    record of the others. The web app and the MRSinMRS checklist use it to find a
    study outside the data root."""
    from .. import __version__
    from ..imaging.discover import detect_exam
    path = out_dir / f"{scan_id}_svs_manifest.json"
    old = {}
    if path.is_file():
        try:
            old = json.loads(path.read_text())
        except ValueError:
            old = {}
    per = old.get("voxels", {})
    for v in voxels:
        per[v] = {"exclude_coils": sorted(exclude_coils) if exclude_coils else None,
                  "pipeline_version": __version__}
    exam = detect_exam(data_dir) or old.get("exam")
    out = {"pipeline_version": __version__, "data_dir": str(source), "exam": exam,
           "figures_dir": f"{exam or scan_id}_figures", "voxels": per}
    path.write_text(json.dumps(out, indent=2) + "\n")
    return path


def read_svs_manifest(out_dir: Path, scan_id: str) -> dict:
    path = Path(out_dir) / f"{scan_id}_svs_manifest.json"
    try:
        return json.loads(path.read_text()) if path.is_file() else {}
    except ValueError:
        return {}


def run(args: argparse.Namespace) -> int:
    _RUN_ROI.clear()
    from ..io.config import detect_scan_id
    from ..io.sources import resolve_data_dir

    # Accept any source layout (Flywheel download, scanner export, standard).
    _study, data_dir, args.scan_id = resolve_data_dir(args.data_dir, args.scan_id)
    if _study.staged:
        print(f"# resolved {_study.layout} source (exam {_study.exam}, "
              f"label {_study.label}) -> {data_dir}", file=sys.stderr)
        for _n in _study.notes:
            print(f"#   {_n}", file=sys.stderr)
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    scan_id = args.scan_id or detect_scan_id(data_dir) or data_dir.name

    # 🔑 SPF acquisitions ride the same button and the same outputs, tagged so
    # the rows say which is which. They are phase-encoded files with a sub-voxel
    # PRESS box: MRSI-shaped, but with nothing to resolve spatially.
    voxels = [(s, p, "svs") for s, p in discover_svs(data_dir)]
    voxels += [(s, p, "spf") for s, p in discover_spf(data_dir)]
    # Siemens sessions: single-voxel MRS as DICOM, one file per repeat (svs34 ...),
    # plus a registered average of each group of repeats (svsavg34). They are
    # "svs" voxels downstream; their files are kept here.
    siemens_files: dict[str, list[Path]] = {}
    if _study.layout == "siemens":
        from .siemens import discover_siemens
        for ident, files in discover_siemens(data_dir):
            siemens_files[ident] = files
            voxels.append((ident, files[0], "svs"))
    # NIfTI-MRS single voxels (spec2nii conversions, other tools' exports), each
    # with its water reference when one is beside it (svs/nifti.py).
    from .nifti import discover_nifti_svs
    nifti_files: dict[str, tuple[Path, Path | None]] = {}
    for ident, metab_path, water_path in discover_nifti_svs(data_dir):
        nifti_files[ident] = (metab_path, water_path)
        voxels.append((ident, metab_path, "svs"))
    voxels.sort(key=lambda v: (_sort_series(v[0]), str(v[0]), v[2]))
    if args.series:
        # A base series number selects every acquisition of it (3 -> 3_1, 3_2);
        # a full id (3_1) selects just that one.
        wanted = {str(s) for s in args.series}
        voxels = [v for v in voxels
                  if v[0] in wanted or str(_base_series(v[0])) in wanted]
    if not voxels:
        print(f"error: no single-voxel or SPF P-files, Siemens SVS DICOM or NIfTI-MRS "
              f"single voxels under {data_dir}",
              file=sys.stderr)
        return 1

    labels = comp_labels = None
    if not args.no_figures or True:  # composition needs them too
        chosen = args.labels or cached_labels(out_dir, scan_id)
        if chosen and Path(chosen).exists():
            from ..segmentation.project import load_label_volume, mark_sulcal_csf
            labels = load_label_volume(chosen)
            # Composition uses the labels with sulcal CSF marked (for the water
            # scaling's CSF fraction); the figures keep the segmentation as made.
            comp_labels = labels
            mask_path = Path(chosen).parent / "mask.mgz"
            if mask_path.is_file():
                comp_labels, n_csf = mark_sulcal_csf(labels, load_label_volume(mask_path))
                print(f"# csf: {n_csf} unlabelled in-mask voxels counted as CSF "
                      f"({mask_path.name})", file=sys.stderr)
            else:
                print(f"# csf: no {mask_path.name} beside the labels; CSF counts "
                      f"labelled ventricles/CSF only, so the water scaling's CSF "
                      f"correction misses sulcal CSF", file=sys.stderr)
            # Manual ROIs override FastSurfer in their voxels, for the composition
            # and the figures; the water scaling applies only those with a water
            # content set (see _water_composition).
            from ..segmentation.manual_roi import effective_labels, water_labels
            base_comp = comp_labels
            comp_labels, roi = effective_labels(
                comp_labels, out_dir, scan_id, log=lambda m: print(m, file=sys.stderr))
            if roi is not None:
                labels, _ = effective_labels(labels, out_dir, scan_id)
                _RUN_ROI.update(sets=roi.label_sets(), water=roi.water_by_token(),
                                water_labels=water_labels(base_comp, roi),
                                sample_mm=args.sample_mm)
        else:
            print("# no labelled volume — skipping composition and panel E. "
                  "Run mrsi-segment into the same --out-dir first.", file=sys.stderr)

    combos: list[RegionCombination] = []
    results: dict[str, SVSResult] = {}
    geometries: dict[str, MRSIGeometry] = {}

    for series, pfile, kind in voxels:
        if series in nifti_files:
            status = _read_nifti(series, nifti_files[series], args, comp_labels, labels,
                                 out_dir, scan_id, results, geometries, combos)
            if status:
                return status
            continue
        siemens_dicom = series in siemens_files and not _is_twix(siemens_files[series])
        if getattr(args, "exclude_coils", None) and (siemens_dicom or kind == "spf"):
            print(f"error: --exclude-coils is supported for GE single voxels and Siemens "
                  f"twix only ({'Siemens DICOM' if siemens_dicom else 'SPF'} {series}: "
                  f"coil-combined on the scanner)", file=sys.stderr)
            return 2
        if series in siemens_files:
            result, geom = _read_siemens(series, siemens_files[series],
                                         getattr(args, "exclude_coils", None) or ())
            result = _remove_water(result, args)
            results[series] = result
            geometries[series] = geom
            combos.append(_combination(series, result, kind))
            continue
        geom = read_mrsi_geometry(pfile)
        if kind == "spf":
            # No water reference in these files, so no PWS and no lineshape
            # ratio; ECC comes from residual water, as it does for MRSI.
            result = reconstruct_spf(pfile, ecc=not args.no_ecc)
            print(f"# spf{series}: {result.n_coils} coils, "
                  f"{result.n_average} encodes averaged (no spatial FFT), "
                  f"{volume_ml(geom):.2f} mL, "
                  f"ECC {'per encode' if result.ecc_applied else 'off'}, "
                  f"no water reference so no PWS", file=sys.stderr)
            result = _remove_water(result, args)
            results[series] = result
            geometries[series] = geom
            combos.append(_combination(series, result, kind))
            if labels is not None:
                composition = _compose(comp_labels, geom, args.sample_mm)
                path = write_composition(
                    out_dir / f"{scan_id}_spf{series}_composition.csv",
                    composition, geom, sample_mm=args.sample_mm)
                top = sorted(composition.items(), key=lambda kv: -kv[1])[:3]
                print(f"wrote {path}  "
                      f"({', '.join(f'{k} {v:.0%}' for k, v in top)})",
                      file=sys.stderr)
            continue
        layout = read_svs_layout(pfile)
        if layout.pre_averaged:
            # On-scanner averaged (slaser_cni): no water reference, so no PWS and
            # no water scaling -- ECC from residual water, ratios to tCr only.
            result = reconstruct_preaveraged(pfile, ecc=not args.no_ecc, layout=layout,
                                             exclude_coils=getattr(args, "exclude_coils", None) or ())
            print(f"# svs{series}: {result.n_coils} coils, {result.n_average} averages "
                  f"summed on the scanner into {layout.frames_per_coil - 1} frames, "
                  f"{volume_ml(geom):.2f} mL; no water reference exported, so ECC "
                  f"from residual water and no PWS or water scaling (ratios to tCr "
                  f"only)", file=sys.stderr)
            result = _remove_water(result, args)
            results[series] = result
            geometries[series] = geom
            combos.append(_combination(series, result, kind))
            if labels is not None:
                composition = _compose(comp_labels, geom, args.sample_mm)
                path = write_composition(
                    out_dir / f"{scan_id}_svs{series}_composition.csv",
                    composition, geom, sample_mm=args.sample_mm)
                print(f"wrote {path}", file=sys.stderr)
            continue
        result = reconstruct_pfile(
            pfile, ecc=not args.no_ecc,
            exclude_coils=getattr(args, "exclude_coils", None) or (),
            ecc_per_frame=args.ecc_per_frame,
            pws=not (args.no_pws or args.no_ecc),
            align_freq=args.align_frequency,
            target_residual=args.target_residual,
        )
        after = ("%.2f%%" % (100 * result.residual_after)
                 if result.residual_after is not None else "not subtracted")
        print(f"# svs{series}: {result.n_coils} coils, {result.n_average} averages, "
              f"{volume_ml(geom):.2f} mL, residual water "
              f"{100 * result.residual_before:.2f}% -> {after}, "
              f"lineshape ratio {result.lineshape_ratio:.2f}", file=sys.stderr)
        if result.lineshape_ratio > PWS_LINESHAPE_WARN:
            print(f"# WARNING svs{series}: the residual water is "
                  f"{result.lineshape_ratio:.2f}x the linewidth of the "
                  f"unsuppressed reference, so it is NOT a scaled copy of it. "
                  f"Pure water subtraction assumes it is, and eddy-current "
                  f"correction assumes the residual describes the metabolites' "
                  f"compartment. Treat this voxel's fit as provisional.",
                  file=sys.stderr)

        result = _remove_water(result, args)
        results[series] = result
        geometries[series] = geom
        combo = _combination(series, result, kind)
        # Absolute water scaling (default on): the CSDE-free unsuppressed water
        # reference plus a tissue-weighted WCONC/ATTH2O from the composition. The
        # metabolite side stays ATTMET=1; the per-metabolite T2 correction is
        # applied to the results frame after the fit.
        composition = (_compose(comp_labels, geom, args.sample_mm)
                       if labels is not None else None)
        if args.water_scale:
            _apply_water_scale(combo, result, geom, composition, series)
        combos.append(combo)

        if composition is not None:
            path = write_composition(
                out_dir / f"{scan_id}_svs{series}_composition.csv",
                composition, geom, sample_mm=args.sample_mm)
            top = sorted(composition.items(), key=lambda kv: -kv[1])[:3]
            print(f"wrote {path}  ({', '.join(f'{k} {v:.0%}' for k, v in top)})",
                  file=sys.stderr)
            csf = composition.get("csf_ventricular", composition.get("csf", 0.0))
            if csf > CSF_WARN_FRACTION:
                print(f"# WARNING svs{series}: {csf:.0%} of this voxel is "
                      f"ventricle/labelled CSF. Single-voxel fits degrade here — the "
                      f"water reference and the metabolites stop coming from "
                      f"the same tissue, which ECC and PWS both assume. Compare "
                      f"against the MRSI sub-voxels before believing it.",
                      file=sys.stderr)
            # Said out loud, because the alternative is a reader inferring it
            # from a column of zeros -- or worse, reading a sliver of overlap
            # as the target structure.
            note = coverage_note(composition)
            if note:
                print(f"# NOTE svs{series}: {note}.", file=sys.stderr)

    if not args.no_fit:
        # The basis: --basis, else each NIfTI voxel's (its sidecar's, or the default when
        # its sequence and TE fit). One LCModel template serves the run, so they must agree.
        own = getattr(args, "voxel_bases", {})
        default = Path(args.basis or _default_basis())
        bases = {own[s][0] if s in own else default for s, _p, _k in voxels}
        if len(bases) > 1:
            print("error: these voxels need different bases ("
                  + "; ".join(f"svs{s}: {own[s][0].name if s in own else default.name}"
                              for s, _p, _k in voxels)
                  + "); fit them in separate runs (--series).", file=sys.stderr)
            return 2
        args.basis = next(iter(bases))
        for s, (b, src) in own.items():
            if src != "default":
                print(f"# basis svs{s}: {b} ({src})", file=sys.stderr)
        # A twix voxel says its field, TE and sequence: warn when the basis does not fit.
        from .twix import basis_warning
        for s, _p, _k in voxels:
            if s in siemens_files and _is_twix(siemens_files[s]) and s in geometries:
                g = geometries[s]
                why = basis_warning(results[s].hzppm, g.te_ms, _twix_sequence(g.psd),
                                    args.basis)
                if why:
                    print(f"# WARNING svs{s}: basis {Path(args.basis).name} does not match "
                          f"this acquisition ({why}); coupled metabolites will be biased",
                          file=sys.stderr)
        first = results[voxels[0][0]]
        # ⚠️ ECCDON=.FALSE. whenever this pipeline has already corrected.
        # control.py's default is .TRUE. to reproduce the lab's reference file
        # bit-for-bit, and that reference specifies no FILH2O -- so LCModel's own
        # eddy-current correction is either inert or unaudited. With per-frame
        # ECC applied here it would be a SECOND, different correction on top of
        # ours. Left .TRUE. through the first SVS fits; see docs/svs.md.
        # ⚠️ One template per timing: DELTAT, NUNFIL and HZPPPM come from the voxel.
        # A Siemens session mixes them (svs_se 512 points at 1000 Hz, svs_st 1024 at
        # 1200 Hz); a single template from the first voxel fitted the others with the
        # wrong dwell time.
        by_region = {f"{kind}{series}": results[series] for series, _p, kind in voxels
                     if series in results}
        groups: dict[tuple, list] = {}
        for c in combos:
            r = by_region.get(c.region, first)
            groups.setdefault((r.spectral_width, r.points, r.hzppm), []).append(c)
        fits = {}
        for (sw, npts, mhz), members in groups.items():
            template = LCModelControl(
                basis=args.basis or _default_basis(), raw=Path("/dev/null"),
                title=scan_id, hzpppm=mhz, eccdon=args.no_ecc,
                deltat=1.0 / sw, nunfil=npts,
                ratio_priors=getattr(args, "ratio_priors", False))
            fits.update(fit_regions(members, template, out_dir / f"{scan_id}_svs",
                                    scan_id=scan_id, binary=args.lcmodel,
                                    note="single voxel"))
        fits = {c.region: fits[c.region] for c in combos if c.region in fits}
        frame = summary_frame(combos, fits)
        if not frame.empty:
            frame = _add_absolute_concentrations(
                frame, combos, fits, voxels, geometries)
            # Which acquisition made each row: a Siemens PRESS voxel fitted with the
            # sLASER basis is not comparable, metabolite for metabolite, with a GE one.
            from .siemens import SIEMENS_SEQUENCE
            sequence = {}
            for series, _pfile, kind in voxels:
                g = geometries.get(series)
                sequence[f"{kind}{series}"] = (
                    f"Siemens {g.psd} twix" if series in siemens_files
                    and _is_twix(siemens_files[series]) and g is not None
                    else SIEMENS_SEQUENCE if series in siemens_files
                    else f"NIfTI-MRS {g.psd}" if series in nifti_files and g is not None
                    else "NIfTI-MRS" if series in nifti_files
                    else f"GE {g.psd}" if g is not None and g.psd else "GE")

            # Flags only -- a failing voxel keeps its values (ratio, %SD, conc)
            # and is marked in quality_pass/quality_note. Each voxel is its own acquisition: "SV ACC" is judged
            # as cortical, "SV L Thalamus" as subcortical.
            from ..analysis.gates import acquisition_class, apply_spectrum_gate
            from ..io.config import Gates
            from ..recon.cli import _note_unclassified, _report_flagged
            gates = Gates(quality_gate=args.quality_gate,
                          max_fwhm_ppm=args.max_fwhm, min_snr=args.min_snr)
            classes = {f"{kind}{series}": acquisition_class(geometries[series].series_desc)
                       for series, _pfile, kind in voxels if series in geometries}
            for series, geom in geometries.items():
                _note_unclassified(geom.series_desc, gates, f"voxel {series}")
            frame, flagged = apply_spectrum_gate(frame, gates, classes)
            _report_flagged(flagged, "voxel")
            frame["sequence"] = frame["structure"].map(sequence).fillna("")
            path = out_dir / f"{scan_id}_svs_results.csv"
            frame.to_csv(path, index=False)
            print(f"wrote {path}", file=sys.stderr)
            write_svs_manifest(out_dir, scan_id, Path(args.data_dir).expanduser().resolve(),
                               data_dir, [f"{kind}{series}" for series, _p, kind in voxels],
                               getattr(args, "exclude_coils", None))
            print(frame.to_string(index=False))
            # Which voxel is which, for the MRSI tCr anchor -- then re-anchor this
            # study's MRSI tables, which may have been fitted before these voxels.
            from ..quant.anchor import anchor_study, write_svs_voxels
            svs_geoms = {series: geometries[series] for series, _p, kind in voxels
                         if kind == "svs" and series in geometries}
            write_svs_voxels(out_dir, scan_id, svs_geoms, classes)
            for note in anchor_study(out_dir, scan_id):
                print(f"# {note}", file=sys.stderr)
            # R2*/QSM/SWI in these boxes, if mrsi-megre has built the study's maps.
            from ..imaging.inbox import update_svs
            note = update_svs(out_dir, scan_id, svs_geoms)
            if note:
                print(f"# {note}", file=sys.stderr)

    if not args.no_figures:
        _render(args, data_dir, out_dir, scan_id, geometries, labels)
    return 0


def _render(args, data_dir: Path, out_dir: Path, scan_id: str,
            geometries: dict[str, MRSIGeometry], labels) -> None:
    """A box view per voxel, and a segmentation view where labels exist.

    Best-effort, like the recon's panel C: the fits are the deliverable and a
    missing T1 or matplotlib must not discard them.
    """
    try:
        from ..imaging.dicom import load_dicom_series
        from ..imaging.discover import detect_exam, discover_exam_inputs
        from ..imaging.figures import render_panel_D, render_panel_E
        from ..imaging.render import figures_dir
        import matplotlib.pyplot as plt

        exam = detect_exam(data_dir)
        found = discover_exam_inputs(data_dir, exam) if exam else None
        if found is not None and found.t1 is not None:
            t1 = load_dicom_series(found.t1)
        else:
            # A Siemens session: the T1 is read from the NIfTI beside its DICOM.
            from ..segmentation.project import load_label_volume
            from .siemens import siemens_t1_nifti
            nii = siemens_t1_nifti(data_dir)
            if nii is None:
                print("# no T1 series found — skipping SVS figures", file=sys.stderr)
                return
            t1 = load_label_volume(nii)
            print(f"# T1 for figures: {nii.parent.name}/{nii.name}", file=sys.stderr)
        figs = figures_dir(out_dir, exam, scan_id)
        figs.mkdir(parents=True, exist_ok=True)
        prefix = exam or scan_id

        # ⚠️ ONE field of view for every voxel in the study, not one per voxel.
        # Derived per-voxel it would silently differ whenever two boxes differ in
        # size, and two panels at different zoom invite exactly the comparison
        # they cannot support. The figures are square because the sampled plane
        # is square; keep it that way.
        fov = args.fig_fov or 3.0 * max(
            float(np.max(g.press_size)) for g in geometries.values())

        for series, geom in geometries.items():
            fig, _ = render_panel_D(t1, geom, fov=fov, show_subvoxels=False,
                                    show_macro=False,
                                    title=f"SVS {series} — PRESS box on T1")
            path = figs / f"{prefix}_svs{series}_box.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"wrote {path}", file=sys.stderr)
            if labels is not None:
                fig, _ = render_panel_E(
                    t1, labels, geom, fov=fov, show_subvoxels=False,
                    title=f"SVS {series} — PRESS box on the segmentation")
                path = figs / f"{prefix}_svs{series}_seg.png"
                fig.savefig(path, dpi=150)
                plt.close(fig)
                print(f"wrote {path}", file=sys.stderr)
    except Exception as exc:  # pragma: no cover - best effort
        print(f"# SVS figures skipped: {type(exc).__name__}: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
