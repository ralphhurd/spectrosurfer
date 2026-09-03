"""Arm 2 of the §3.11 bias study: the Glu titration.

RH's specification: "a titration of Glu contribution to see any non-linearities
in fit estimate". Arm 1 measured bias at one composition; this asks whether that
bias is a *constant offset* or whether the estimator's response to Glu is itself
curved -- which is the difference between a bias you can correct and one that
distorts group comparisons.

Three things it has to separate:

* **Slope vs intercept.** A slope below 1 compresses real differences; an
  intercept only shifts them. A pilot powered to detect a Glu change of a few
  percent cares far more about the slope.
* **Curvature.** If the response bends, the same biological difference reads
  differently depending on where a subject sits, and no single correction works.
* **Crosstalk.** Scaling Glu must not move anything else. Gln is the one to
  watch -- it is the near-degenerate partner, unmeasurable per voxel at 48-50
  %SD, and if Glu is being taken from Gln then Glx is protected while Glu is not.

**The range is physiological, not 0 to 1.** LCModel's soft non-negativity
misbehaves as a component approaches zero, and including those points would bend
the fitted line by construction rather than by anything the estimator does.

Only the metabolite being titrated changes; the composite, the water, the B0 map
and the noise seeds are all held, so a difference across the sweep is the
titration and nothing else.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..recon.ecc import ECCSettings
from ..recon.fermi import (DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                           sage_parameters)
from .arm1 import ARM1_WATER_RATIO, SUM_BLOCK, _fit
from .phantom import (EDDY_SPREAD_RAD, DEFAULT_TAPER_PPM, LOCALISATION_PPM, MIN_WATER_RATIO_FOR_ECC, build_phantom,
                      eddy_transient, _phase_encode_noise)
from .truth import GroundTruth

#: Multipliers on the reference Glu. Physiological spread about the measured
#: composition rather than a 0 -> 1 ramp; see the module docstring.
DEFAULT_SCALES = (0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5)

#: Per-metabolite titration ladders. Glu uses DEFAULT_SCALES (physiological
#: spread, never 0). GABA deliberately runs from ZERO upward: at the testcsi53
#: reference GABA is ~0.14/tCr, so 0.0 -> 3.0x spans ~0 - 0.42/tCr, and the
#: near-zero rungs are the *point* -- detectability and the soft-non-negativity
#: floor at low GABA are exactly what the titration is asked to measure, not a
#: hazard to avoid as they are for a well-determined metabolite like Glu.
DEFAULT_SCALES_BY_METABOLITE: dict[str, tuple[float, ...]] = {
    "GABA": (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
}

#: Metabolites watched for crosstalk. Gln first: it is Glu's near-degenerate
#: partner, so Glu taken from Gln leaves Glx flat while Glu itself is wrong.
CROSSTALK = ("Gln", "Glu+Gln", "NAA", "MYO", "GPC", "Tau")

#: GABA's 3T overlap partners: Glu/Gln (it sits under Glx), NAA, MYO, Tau, and
#: GSH near 3.0. Unedited sLASER cannot separate GABA from these per voxel, so a
#: negative slope here is GABA being traded against a neighbour.
CROSSTALK_BY_METABOLITE: dict[str, tuple[str, ...]] = {
    "GABA": ("Glu", "Gln", "Glu+Gln", "NAA", "MYO", "Tau", "GSH"),
}


@dataclass
class TitrationPoint:
    """One (scale, sigma, linewidth, estimator, replicate) measurement."""

    scale: float
    linewidth_ppm: float
    sigma: float
    estimator: str
    replicate: int
    snr: float
    n_knots: int
    truth_ratios: dict[str, float]
    ratios: dict[str, float]


def run_arm2(
    truth: GroundTruth,
    out_dir: Path,
    *,
    basis_path: Path,
    basis,
    points: int,
    dwell: float,
    hzppm: float,
    metabolite: str = "Glu",
    scales: tuple[float, ...] | None = None,
    linewidths: tuple[float, ...] = (0.03, 0.05),
    # ⚠️ Rescaled 2026-08-09, and widened from 2 levels to 5. The old pair
    # (4e-4, 1.6e-3) lands at single-voxel S/N **105 and 69** once the inverted
    # Fermi filter was fixed, so every slope reads ~1.00 and the arm cannot see
    # the compression it exists to measure. These span S/N ~53/26/13/7/3, which
    # brackets the published 63/31/16/7/3 and covers the 3-8 these studies run at.
    # ⚠️ Rescaled TWICE on 2026-08-09. The original (4e-4, 1.6e-3) lands at
    # single-voxel S/N **105 and 69** once the inverted Fermi filter was fixed;
    # a first x2 widening still bottomed out at **11.4**, where every slope reads
    # ~1.00 and there is no compression to see. These reach S/N ~41/22/11/4/2,
    # matching the titration run that produced the slope-compression figure and
    # covering the 3-8 these studies actually run at.
    sigmas: tuple[float, ...] = (3.2e-3, 6.4e-3, 1.4e-2, 3e-2, 6e-2),
    # ⚠️ **8 IS TOO FEW AT LOW S/N — measured 2026-08-09.** At sigma 6e-2
    # (voxel S/N ~2) the fitted Glu is strongly right-skewed (skew 0.3-1.0:
    # bounded at zero, unbounded above), so n=8 means scatter enormously. Over
    # 40 replicates the n=8 subset means at one titration point span
    # **0.635 to 1.133** — and arm 2's own seeds 0-7 land on the MAXIMUM at
    # every scale, which is why it reported an inflated slope of 1.149 where the
    # truth is compression (0.903 +/- 0.103 on means, **0.828 +/- 0.012 on
    # medians**). Prefer medians, and raise this for anything below S/N ~10.
    replicates: int = 8,
    matrix: tuple[int, int] = (16, 16),
    fov_mm: tuple[float, float] = (160.0, 160.0),
    box_mm: tuple[float, float] = (45.0, 50.0),
    b0_sd_hz: float = 3.55,
    eddy_scale: float = 1.0,
    b0_seed: int = 11,
    workers: int = 10,
    lcmodel: Path | None = None,
    taper_ppm: float = DEFAULT_TAPER_PPM,
    avg_subvoxels: bool = False,
) -> list[TitrationPoint]:
    """Titrate one metabolite and fit the response."""
    from concurrent.futures import ThreadPoolExecutor

    if scales is None:
        scales = DEFAULT_SCALES_BY_METABOLITE.get(metabolite, DEFAULT_SCALES)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                                 matrix[0])
    size, centre = 2 * matrix[0], matrix[0]
    denominator = truth.amplitudes["Cre"] + truth.amplitudes["PCr"]

    common = dict(matrix=matrix, fov_mm=fov_mm, box_mm=box_mm, points=points,
                  taper_ppm=taper_ppm,
                  dwell=dwell, hzppm=hzppm, metabolite_ppm=LOCALISATION_PPM,
                  basis=basis)
    if b0_sd_hz:
        common["b0_offsets"] = np.random.default_rng(b0_seed).normal(
            0.0, b0_sd_hz, size=matrix)
    if eddy_scale:
        # 🐛 FIXED 2026-08-09: `spread_rad` was never passed, so `eddy_scale`
        # was read as a boolean and any arm-2 eddy sweep was silently flat at
        # the default amplitude. arm 1 has always passed it.
        common["eddy_phase"] = eddy_transient(
            matrix, points, dwell, spread_rad=eddy_scale * EDDY_SPREAD_RAD,
            seed=b0_seed)

    # One phantom per (scale, linewidth). Water is recalibrated at every point:
    # titrating a metabolite changes the tallest metabolite peak, and holding a
    # fixed *amplitude* would let the water ratio drift across the sweep.
    phantoms, references = {}, {}
    for scale in scales:
        for width in linewidths:
            factors = {metabolite: scale}
            probe = build_phantom(truth, target_ppm=width, scale=factors,
                                  water_amplitude=1e6, **common)
            phantom = build_phantom(
                truth, target_ppm=width, scale=factors,
                water_amplitude=ARM1_WATER_RATIO * 1e6 / probe.meta["water_ratio"],
                **common)
            assert phantom.meta["water_ratio"] >= MIN_WATER_RATIO_FOR_ECC
            phantoms[(scale, width)] = phantom
            references[(scale, width)] = float(np.abs(build_phantom(
                truth, target_ppm=width, scale=factors, water_amplitude=0.0,
                **common).kspace).max())

    jobs = [(s, w, g, r) for s in scales for w in linewidths for g in sigmas
            for r in range(replicates)]

    def one(job) -> list[TitrationPoint]:
        scale, width, sigma, replicate = job
        phantom = phantoms[(scale, width)]
        # Same seed at every scale, so the noise realisation is common along the
        # titration and the fitted slope is not blurred by resampling it.
        noisy = replace(phantom, kspace=phantom.kspace + _phase_encode_noise(
            phantom.kspace.shape, references[(scale, width)] * sigma, replicate))
        volume = noisy.reconstruct(size, fermi=True, fermi_cutoff=cutoff,
                                   fermi_kt=kt,
                                   ecc_zf=ECCSettings(extrapolation="linear"))
        block = volume[centre - SUM_BLOCK:centre + SUM_BLOCK + 1,
                       centre - SUM_BLOCK:centre + SUM_BLOCK + 1]

        scaled = truth.scaled_amplitudes({metabolite: scale})
        want = {m: v / denominator for m, v in scaled.items()}
        want["Glu+Gln"] = (scaled.get("Glu", 0.0) + scaled.get("Gln", 0.0)) / denominator

        stem = f"{metabolite}{scale:.2f}_w{width:.3f}_s{sigma:.1e}_r{replicate}"
        results = []
        for estimator, fid in (("voxel", volume[centre, centre]),
                               ("sum5x5", block.reshape(-1, points).sum(axis=0))):
            ratios, tab = _fit(fid, f"{stem}_{estimator}", out_dir,
                               basis=basis_path, hzppm=hzppm, dwell=dwell,
                               points=points, lcmodel=lcmodel)
            results.append(TitrationPoint(scale, width, sigma, estimator,
                                          replicate, tab.snr, tab.n_knots,
                                          want, ratios))
        if avg_subvoxels:
            # A TRUE within-acquisition fit-then-average: fit each of the 25
            # sub-voxels sum5x5 sums, then average the per-voxel ratios. This is
            # lcmodel.compare's avg_of_fits at the region's own per-voxel S/N --
            # the "average of means" that fit-of-average (sum5x5) is the foil
            # for. It differs from the single 'voxel' estimator by averaging N
            # distinct sub-voxels of ONE acquisition, so it also carries the
            # sqrt(N) variance reduction, not only the low-S/N bias.
            per_voxel, snrs, knots = [], [], []
            for i, sub in enumerate(block.reshape(-1, points)):
                r, t = _fit(sub, f"{stem}_avg25_v{i:02d}", out_dir,
                            basis=basis_path, hzppm=hzppm, dwell=dwell,
                            points=points, lcmodel=lcmodel)
                per_voxel.append(r)
                snrs.append(t.snr)
                knots.append(t.n_knots)
            averaged = {}
            for name in {n for r in per_voxel for n in r}:
                vals = [r[name] for r in per_voxel if r.get(name) is not None]
                if vals:
                    averaged[name] = float(np.mean(vals))
            results.append(TitrationPoint(
                scale, width, sigma, "avg25", replicate,
                float(np.mean(snrs)), float(np.mean(knots)), want, averaged))
        return results

    points_out: list[TitrationPoint] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(one, jobs):
            points_out.extend(batch)
    return points_out


def response(points: list[TitrationPoint], metabolite: str = "Glu"
             ) -> dict[tuple, dict]:
    """Fit measured-vs-input per (linewidth, sigma, estimator).

    Reports the linear slope and intercept, and the quadratic coefficient from a
    second-order fit. Curvature is given **relative to the slope over the swept
    range**, since a bare quadratic coefficient is not comparable across
    conditions with different slopes.
    """
    groups: dict[tuple, list[TitrationPoint]] = {}
    for point in points:
        groups.setdefault((point.linewidth_ppm, point.sigma, point.estimator),
                          []).append(point)

    out = {}
    for key, group in groups.items():
        x = np.array([p.truth_ratios[metabolite] for p in group])
        y = np.array([p.ratios.get(metabolite, np.nan) for p in group])
        ok = ~np.isnan(y)
        if ok.sum() < 4:
            continue
        x, y = x[ok], y[ok]
        slope, intercept = np.polyfit(x, y, 1)
        quad = np.polyfit(x, y, 2)
        span = x.max() - x.min()
        residual = y - (slope * x + intercept)
        out[key] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "r2": float(1 - residual.var() / y.var()) if y.var() else np.nan,
            # Curvature across the swept range, as a fraction of the linear rise.
            "curvature": float(quad[0] * span ** 2 / (slope * span))
            if slope else np.nan,
            "rms_residual": float(np.sqrt((residual ** 2).mean())),
            "snr": float(np.mean([p.snr for p in group])),
            "knots": float(np.mean([p.n_knots for p in group])),
            "n": int(ok.sum()),
        }
    return out


def crosstalk(points: list[TitrationPoint], metabolite: str = "Glu",
              names: tuple[str, ...] | None = None) -> dict[str, float]:
    """Slope of each other metabolite against the titrated one, in tCr units.

    Zero is correct: scaling Glu must not move Gln. A negative slope on Gln is
    the signature of the two trading against each other, which leaves Glx flat
    while Glu itself is wrong. ``names`` defaults to the titrated metabolite's
    own overlap partners (:data:`CROSSTALK_BY_METABOLITE`, else :data:`CROSSTALK`).
    """
    if names is None:
        names = CROSSTALK_BY_METABOLITE.get(metabolite, CROSSTALK)
    x = np.array([p.truth_ratios[metabolite] for p in points])
    out = {}
    for name in names:
        y = np.array([p.ratios.get(name, np.nan) for p in points])
        ok = ~np.isnan(y)
        if ok.sum() > 4 and np.ptp(x[ok]) > 0:
            out[name] = float(np.polyfit(x[ok], y[ok], 1)[0])
    return out


def write_points(points: list[TitrationPoint], path: Path,
                 metabolite: str = "Glu") -> Path:
    path = Path(path)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scale", "linewidth_ppm", "sigma", "estimator",
                         "replicate", "snr", "n_knots", "metabolite",
                         "truth", "measured"])
        for point in points:
            for name, want in point.truth_ratios.items():
                got = point.ratios.get(name)
                writer.writerow([point.scale, point.linewidth_ppm, point.sigma,
                                 point.estimator, point.replicate, point.snr,
                                 point.n_knots, name, round(want, 5),
                                 "" if got is None else round(got, 5)])
    return path
