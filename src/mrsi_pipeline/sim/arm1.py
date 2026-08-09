"""Arm 1 of the §3.11 bias study: SNR x linewidth, crossed.

RH's specification: a constant ground truth over the whole array, Glu bias
against SNR at a range of Voigt linewidths, plus the summed-absolute-bias over
every measured metabolite, and the centre 5x5 sum as the second estimator --
"our finding with single voxel data is that bias is SNR dependent in lcmodel,
which means fit then average could well be different from average then fit."

Three things this measures that the real data cannot:

* **Bias, not precision.** The truth is known, so a departure is bias. Every
  earlier comparison on real data could only say two conditions *differ*.
* **SNR and linewidth separately.** They are confounded in nature -- a broader
  line spreads the same signal energy over more points, so its peak falls
  against unchanged noise. Noise here is one k-space sigma per column, held
  across linewidths, so S/N falls down a column exactly as it does on the
  scanner; the *crossing* is what separates the two mechanisms, and the
  physically reachable locus is one diagonal through the grid.
* **The two estimators against the same truth.** A uniform phantom removes
  Jensen's gap entirely, so any fit-then-average vs average-then-fit difference
  is the SNR-dependence of the fit itself, which is the mechanism RH predicted.

The phantom is uniform, so "fit then average" over identical voxels is just the
centre voxel; what changes between the estimators is the SNR the fit happens at.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..recon.ecc import ECCSettings
from ..recon.fermi import (DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                           sage_parameters)
from .lineshape import VOIGT_TARGETS_PPM
from .phantom import (DEFAULT_TAPER_PPM, LOCALISATION_PPM, MIN_WATER_RATIO_FOR_ECC,
                      build_phantom, _phase_encode_noise)
from .truth import GroundTruth

#: Residual water for every arm-1 phantom, as a multiple of the tallest
#: **metabolite** peak. Sits inside the ECC-trustworthy window (13.6-102x in
#: this convention, see
#: :data:`~mrsi_pipeline.sim.phantom.MIN_WATER_RATIO_FOR_ECC`) and matches
#: testcsi53's measured residual water.
#:
#: ⚠️ **27, not 16 — and it is the SAME PHYSICAL WATER.** Until 2026-08-08 the
#: denominator also included the non-metabolite composite, which contributed
#: ~41 % of it. Excluding the composite (so that backgrounds are comparable at
#: all) divides every ratio by 0.590, and 16 / 0.590 = 27.1.
#:
#: Rescaled deliberately rather than left at 16: leaving it would have cut the
#: phantom's *actual* water by 41 % and taken post-ZF ECC's S/N gain from x1.41
#: to x1.00 — quietly building a different and worse phantom while "only"
#: changing a normalisation.
ARM1_WATER_RATIO = 27.0

#: k-space noise sigma per SNR level, as a fraction of the clean k-space
#: maximum. Held across linewidths so S/N falls as the line broadens.
#:
#: ⚠️ **Rescaled x16 on 2026-08-09.** The old values (2e-4 … 3.2e-3) were chosen
#: against a phantom whose Fermi filter was applied in the wrong k-space
#: centring and was therefore destroying ~98 % of the signal (see
#: ``Phantom.reconstruct``). With that fixed the same sigmas land at a median
#: S/N of **100** (min 27) instead of 39 (min 2), so the ladder no longer
#: reached the S/N 3-15 regime these studies actually run at — which is the
#: whole point of the arm. These give back the intended ~S/N 30/15/8/4/2 span.
ARM1_SIGMAS = (3.2e-3, 6.4e-3, 1.28e-2, 2.56e-2, 5.12e-2)

#: Half-width of the second estimator's block, in zero-filled voxels: RH's
#: "center 5x5 sum to test ECC impact on voxel averaging".
SUM_BLOCK = 2


@dataclass
class Cell:
    """One (linewidth, sigma, condition, estimator, replicate) measurement."""

    linewidth_ppm: float
    sigma: float
    condition: str
    estimator: str
    replicate: int
    snr: float
    fwhm_ppm: float
    n_knots: int
    ratios: dict[str, float]


#: Excluded from the total because their ratios to Cre+PCr sum to **exactly
#: 1.0 by construction**. Their errors are therefore perfectly anti-correlated,
#: so including both counts one degree of freedom twice -- and that degree of
#: freedom is the Cre/PCr split, which RH has ruled out as an endpoint here
#: ("PCr/Cre separation is not the primary goal in these subcortical studies").
#: Left in the per-metabolite rows as a diagnostic; never in the sum.
DENOMINATOR_COMPONENTS = ("Cre", "PCr")


def scored_metabolites(truth: GroundTruth) -> list[str]:
    """The metabolites the summed-absolute-bias runs over.

    ``truth.measured`` already drops the artefact terms -- RH: ``-CrCH2`` is
    "really a fudge factor for poor water suppression slop, and should be zero,
    as will Crn". Anything the truth puts at zero is dropped too: a bias against
    zero is not meaningful, and those components are reported separately as
    diagnostics rather than folded into a total. So are the two halves of the
    denominator; see :data:`DENOMINATOR_COMPONENTS`.
    """
    return [m for m in truth.measured
            if truth.amplitudes.get(m, 0.0) > 0
            and m not in DENOMINATOR_COMPONENTS]


def truth_ratios(truth: GroundTruth) -> dict[str, float]:
    """Ground-truth concentration ratios to Cre+PCr, as LCModel reports them.

    Covers every reported metabolite, **including** the two denominator halves:
    they are excluded from the *total* (see :data:`DENOMINATOR_COMPONENTS`) but
    still reported per metabolite, since the Cre/PCr split is a diagnostic worth
    watching even when it is not an endpoint.
    """
    denominator = truth.amplitudes["Cre"] + truth.amplitudes["PCr"]
    reported = [m for m in truth.measured if truth.amplitudes.get(m, 0.0) > 0]
    ratios = {m: truth.amplitudes[m] / denominator for m in reported}
    if "Glu" in truth.amplitudes and "Gln" in truth.amplitudes:
        ratios["Glu+Gln"] = (truth.amplitudes["Glu"]
                             + truth.amplitudes["Gln"]) / denominator
    return ratios


def summed_absolute_bias(measured: dict[str, float], truth: dict[str, float],
                         names: list[str]) -> float:
    """RH's readout (b), in **units of Cre+PCr**: ``sum |measured - truth|``.

    RH: "if absolute bias for each metabolite is scaled by the cre+pcr
    denominator, doesn't that properly weight the effects in the sum over all
    metabolites". It does, and it is the fix for the percentage version below.

    Everything is already a ratio to Cre+PCr, so an absolute difference is
    per-metabolite bias expressed in one common unit. Each metabolite then
    enters the total in proportion to **how much signal it actually carries**.

    Summing a *percentage* instead divides each term by that metabolite's own
    truth, so a component at 1 % of tCr contributes a hundred times what NAA
    does for the same error in the spectrum -- which is why the percentage total
    was driven by the smallest components and moved opposite to every large
    metabolite in the same fit (5x5 sum "45 % worse" while Glu, Glu+Gln and MYO
    all improved). Absolute so that redistribution between components, which is
    the effect under study, cannot cancel itself out.
    """
    total = 0.0
    for name in names:
        value = measured.get(name)
        if value is not None and name in truth:
            total += abs(value - truth[name])
    return total


def summed_percent_bias(measured: dict[str, float], truth: dict[str, float],
                        names: list[str]) -> float:
    """The same sum in percent-of-own-truth. Answers a different question --
    relative accuracy per metabolite regardless of size -- and is dominated by
    the components that carry least signal. Kept as a diagnostic, not a total.
    """
    total = 0.0
    for name in names:
        value = measured.get(name)
        if value is not None and truth.get(name):
            total += abs(100.0 * (value - truth[name]) / truth[name])
    return total


def _fit(fid: np.ndarray, tag: str, out: Path, *, basis: Path, hzppm: float,
         dwell: float, points: int, lcmodel: Path | None):
    from ..lcmodel.control import LCModelControl
    from ..lcmodel.raw import write_raw
    from ..lcmodel.runner import run_control
    from ..lcmodel.tab import parse_tab

    raw = write_raw(out / f"{tag}.RAW", fid.astype(np.complex128), tag)
    control = LCModelControl(
        basis=basis, raw=raw, title=tag, tab=out / f"{tag}.tab",
        csv=out / f"{tag}.csv", hzpppm=hzppm, deltat=dwell, nunfil=points,
    )
    control.write(out / f"{tag}.CONTROL")
    run_control(control, binary=lcmodel)
    tab = parse_tab(control.tab)
    return ({c.metabolite: c.ratio for c in tab.concentrations}, tab)


def run_arm1(
    truth: GroundTruth,
    out_dir: Path,
    *,
    basis_path: Path,
    basis,
    points: int,
    dwell: float,
    hzppm: float,
    linewidths: tuple[float, ...] = VOIGT_TARGETS_PPM,
    sigmas: tuple[float, ...] = ARM1_SIGMAS,
    replicates: int = 8,
    matrix: tuple[int, int] = (16, 16),
    fov_mm: tuple[float, float] = (160.0, 160.0),
    box_mm: tuple[float, float] = (45.0, 50.0),
    conditions: tuple[str, ...] = ("fermi+ecc", "fermi"),
    b0_sd_hz: float = 0.0,
    b0_seed: int = 11,
    eddy_scale: float = 0.0,
    workers: int = 10,
    lcmodel: Path | None = None,
    progress=None,
    taper_ppm: float = DEFAULT_TAPER_PPM,
) -> list[Cell]:
    """Run the crossing. One recon per (linewidth, sigma, condition, replicate),
    two fits from it: the centre voxel and the centre 5x5 sum."""
    from concurrent.futures import ThreadPoolExecutor

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                                 matrix[0])
    size = 2 * matrix[0]
    centre = matrix[0]
    common = dict(matrix=matrix, fov_mm=fov_mm, box_mm=box_mm, points=points,
                  taper_ppm=taper_ppm,
                  dwell=dwell, hzppm=hzppm, metabolite_ppm=LOCALISATION_PPM,
                  basis=basis)

    # One phantom per linewidth, water calibrated to ARM1_WATER_RATIO. Built
    # once and reused across sigma and condition, so every condition sees
    # identical k-space and a difference between them is the processing alone.
    # Per-voxel B0 offsets, the residual the high-order shims leave. Without
    # them every voxel carries identical phase, a sum is already coherent, and
    # ECC has nothing to align — it can then only ever show its cost.
    offsets = None
    if b0_sd_hz:
        offsets = np.random.default_rng(b0_seed).normal(0.0, b0_sd_hz, size=matrix)
    common["b0_offsets"] = offsets
    # The transient ECC exists to remove. With b0_sd_hz alone the phantom has
    # only the half of ECC's job that it *pays* for -- aligning static offsets,
    # at the cost of applying a noisy phase estimate -- and none of the half it
    # is paid for, so a net loss is the expected outcome rather than a result.
    if eddy_scale:
        from .phantom import EDDY_SPREAD_RAD, eddy_transient
        common["eddy_phase"] = eddy_transient(
            matrix, points, dwell, spread_rad=eddy_scale * EDDY_SPREAD_RAD,
            seed=b0_seed)

    phantoms, references = {}, {}
    for width in linewidths:
        unit = build_phantom(truth, target_ppm=width, water_amplitude=1e6,
                             **common).meta["water_ratio"]
        phantoms[width] = build_phantom(
            truth, target_ppm=width,
            water_amplitude=ARM1_WATER_RATIO * 1e6 / unit, **common)
        assert phantoms[width].meta["water_ratio"] >= MIN_WATER_RATIO_FOR_ECC
        references[width] = float(np.abs(build_phantom(
            truth, target_ppm=width, water_amplitude=0.0, **common).kspace).max())

    jobs = [(w, s, c, r) for w in linewidths for s in sigmas
            for c in conditions for r in range(replicates)]

    def one(job) -> list[Cell]:
        width, sigma, condition, replicate = job
        phantom = phantoms[width]
        noisy = replace(phantom, kspace=phantom.kspace + _phase_encode_noise(
            phantom.kspace.shape, references[width] * sigma, replicate))
        kwargs = dict(fermi=True, fermi_cutoff=cutoff, fermi_kt=kt)
        if condition == "fermi+ecc":
            kwargs["ecc_zf"] = ECCSettings(extrapolation="linear")
        elif condition == "none":
            kwargs = dict(fermi=False)
        volume = noisy.reconstruct(size, **kwargs)

        block = volume[centre - SUM_BLOCK:centre + SUM_BLOCK + 1,
                       centre - SUM_BLOCK:centre + SUM_BLOCK + 1]
        stem = f"w{width:.3f}_s{sigma:.1e}_{condition}_r{replicate}"
        results = []
        for estimator, fid in (("voxel", volume[centre, centre]),
                               ("sum5x5", block.reshape(-1, points).sum(axis=0))):
            ratios, tab = _fit(fid, f"{stem}_{estimator}", out_dir,
                               basis=basis_path, hzppm=hzppm, dwell=dwell,
                               points=points, lcmodel=lcmodel)
            results.append(Cell(width, sigma, condition, estimator, replicate,
                                tab.snr, tab.fwhm_ppm, tab.n_knots, ratios))
        return results

    cells: list[Cell] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, batch in enumerate(pool.map(one, jobs), start=1):
            cells.extend(batch)
            if progress:
                progress(done, len(jobs))
    return cells


#: Knot-count difference between two conditions above which their fits are on
#: different spline branches and a comparison between them is confounded.
#:
#: LCModel's knot count follows linewidth (rho = -0.96), and the fit is bistable
#: across branches -- a ~7% step in every concentration from a change that does
#: not move the data. So **any recon condition that changes linewidth also moves
#: the knot count**, and the branch change can swamp the effect under study.
#:
#: This is not hypothetical. In the phantom, post-ZF ECC narrows the 5x5 sum
#: (FWHM 0.044 -> 0.037), which pulls the knot count 41 -> 64 and made ECC look
#: **39% worse** on summed bias despite a 1.38x SNR gain. Refit with the
#: baseline stiffened until both conditions land on 20 knots and the sign
#: reverses: ECC is **10% better**, which is what its SNR gain predicts.
#:
#: Checked on the real study and it is clean there -- testcsi53 gives 35.4 knots
#: without ECC and 35.1 with, and the ratio changes are stable across baseline
#: stiffness (+2.1% Glu at DKNTMN 0.02, +2.8% at 0.25). So the real ECC
#: preliminary stands; it was the phantom's summed spectra that crossed a branch.
KNOT_BRANCH_TOLERANCE = 5


def knot_branch_check(cells: list[Cell]) -> list[str]:
    """Conditions whose fits landed on different spline branches.

    Returns a human-readable warning per (linewidth, sigma, estimator) where the
    knot counts diverge by more than :data:`KNOT_BRANCH_TOLERANCE`. A comparison
    across such a pair is measuring the baseline parameterisation, not the recon.
    """
    groups: dict[tuple, dict[str, list[int]]] = {}
    for cell in cells:
        key = (cell.linewidth_ppm, cell.sigma, cell.estimator)
        groups.setdefault(key, {}).setdefault(cell.condition, []).append(
            cell.n_knots)
    warnings = []
    for (width, sigma, estimator), by_condition in sorted(groups.items()):
        if len(by_condition) < 2:
            continue
        means = {c: sum(v) / len(v) for c, v in by_condition.items()}
        spread = max(means.values()) - min(means.values())
        if spread > KNOT_BRANCH_TOLERANCE:
            detail = ", ".join(f"{c} {k:.0f}" for c, k in sorted(means.items()))
            warnings.append(
                f"{estimator} at {width:.3f} ppm, sigma {sigma:.1e}: knots "
                f"differ by {spread:.0f} ({detail}) — different spline branches, "
                f"so this comparison is confounded")
    return warnings


def write_cells(cells: list[Cell], truth: GroundTruth, path: Path) -> Path:
    """Long-format CSV: one row per cell per metabolite, plus the totals."""
    reference = truth_ratios(truth)
    names = scored_metabolites(truth)
    path = Path(path)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["linewidth_ppm", "sigma", "condition", "estimator",
                         "replicate", "snr", "fwhm_ppm", "n_knots",
                         "metabolite", "truth", "measured", "bias_pct",
                         "sum_abs_bias_tcr", "sum_abs_bias_pct"])
        for cell in cells:
            total = summed_absolute_bias(cell.ratios, reference, names)
            percent = summed_percent_bias(cell.ratios, reference, names)
            for name, want in reference.items():
                got = cell.ratios.get(name)
                bias = "" if got is None or not want else round(
                    100.0 * (got - want) / want, 3)
                writer.writerow([
                    cell.linewidth_ppm, cell.sigma, cell.condition,
                    cell.estimator, cell.replicate, cell.snr, cell.fwhm_ppm,
                    cell.n_knots, name, round(want, 4),
                    "" if got is None else round(got, 4), bias,
                    round(total, 5), round(percent, 2)])
    return path
