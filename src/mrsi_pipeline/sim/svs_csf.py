r"""Sweep: does CSF break a single voxel, or does displaced water?

The real data cannot separate these — the caudate voxel has both at once, and
the MRSI region that fits has *more* CSF (36.3 % against 12.1 %). Here they are
independent axes:

* **``csf_fraction``** — how much CSF is in the voxel at all;
* **``displacement_mm``** — how far the water-selected volume sits from the
  metabolite-selected one, signed. 0.56 mm is the measured value for a 13 mm box
  at 8 kHz.

``displacement = 0`` is the control: CSF present, water and metabolites still
sampling the same volume. Anything beyond that at nonzero displacement is
attributable to the volumes differing, and to nothing else.

Each cell is fitted in **three processing conditions** because that is the
observable which discriminated on the real data: at the good voxel the answer was
invariant to processing, at the caudate voxel it moved, and turning ECC *off*
made caudate better.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .svs_voxel import build_voxel, simulate
from .truth import GroundTruth

#: CSF fractions. 0.12 is svs9's measured value; 0.36 is UR3x3's, the MRSI
#: region that fits *despite* holding more CSF than the voxel that does not.
DEFAULT_FRACTIONS = (0.0, 0.12, 0.25, 0.36)

#: Signed displacements (mm). 0.56 is Δf/BW × 13 mm at 8 kHz — the measured
#: value; 1.0 and 2.0 probe beyond it in case the real geometry is worse.
DEFAULT_DISPLACEMENTS = (0.0, 0.56, -0.56, 1.0, -1.0, 2.0)

#: (label, recon kwargs). Mirrors the conditions run on the real voxels.
CONDITIONS = {
    "ecc+pws": dict(ecc=True, pws=True),
    "no-pws": dict(ecc=True, pws=False),
    "no-ecc": dict(ecc=False, pws=False),
}

#: Reported metabolites — the pipeline's core set, minus Gln, which fails at
#: zero noise by construction and would only add a column of 999s.
REPORTED = ("NAA", "Glu", "GPC+Pch", "MYO")


@dataclass
class Cell:
    csf_fraction: float
    displacement_mm: float
    csf_fraction_water: float
    condition: str
    seed: int
    fwhm_ppm: float | None
    snr: float | None
    residual_before: float
    residual_after: float | None
    ratios: dict
    pct_sd: dict


def truth_ratios(truth: GroundTruth) -> dict[str, float]:
    """Truth as ratios to Cre+PCr, which is what LCModel reports.

    ⚠️ The truth stores ``Cre`` and ``PCr`` separately — there is no combined
    key — so the denominator has to be summed here.
    """
    denom = truth.amplitudes.get("Cre", 0.0) + truth.amplitudes.get("PCr", 0.0)
    if denom <= 0:
        raise ValueError("truth has no Cre/PCr to form a ratio denominator")
    out = {m: truth.amplitudes[m] / denom
           for m in truth.amplitudes if m in ("NAA", "Glu", "Gln", "MYO")}
    gpc = truth.amplitudes.get("GPC", 0.0) + truth.amplitudes.get("Pch", 0.0)
    if gpc:
        out["GPC+Pch"] = gpc / denom
    return out


def _fit(fid, tag: str, out: Path, *, basis: Path, hzppm: float, dwell: float,
         points: int, lcmodel: Path | None):
    """One LCModel fit, in the same shape as ``arm1._fit``."""
    from ..lcmodel.control import LCModelControl
    from ..lcmodel.raw import write_raw
    from ..lcmodel.runner import run_control
    from ..lcmodel.tab import parse_tab

    raw = write_raw(out / f"{tag}.RAW", np.asarray(fid, dtype=np.complex128), tag)
    control = LCModelControl(
        basis=basis, raw=raw, title=tag, tab=out / f"{tag}.tab",
        csv=out / f"{tag}.csv", hzpppm=hzppm, deltat=dwell, nunfil=points)
    control.write(out / f"{tag}.CONTROL")
    run_control(control, binary=lcmodel)
    return parse_tab(control.tab)


def solve_sigma(truth: GroundTruth, *, points: int, dwell: float, hzppm: float,
                target_snr: float, basis: Path, lcmodel: Path | None,
                out: Path) -> float:
    """Noise for a target LCModel S/N. Linear in ``1/sigma``, so one trial does.

    Calibrated on the **clean** voxel (no CSF, no displacement) so the noise
    level is a property of the experiment rather than of the cell.
    """
    voxel = build_voxel(truth, points=points, dwell=dwell, hzppm=hzppm)
    guess = 0.02 * float(np.abs(voxel.metabolites[0]))
    result = simulate(voxel, spectral_width=1.0 / dwell, hzppm=hzppm,
                      sigma=guess, seed=0, **CONDITIONS["ecc+pws"])
    tab = _fit(result.fid, "_calib", out, basis=basis, hzppm=hzppm, dwell=dwell,
               points=points, lcmodel=lcmodel)
    if not tab.snr:
        raise ValueError("calibration fit reported no S/N")
    return guess * float(tab.snr) / target_snr


def run_csf(
    truth: GroundTruth,
    out_dir: Path,
    *,
    basis_path: Path,
    points: int,
    dwell: float,
    hzppm: float,
    fractions=DEFAULT_FRACTIONS,
    displacements=DEFAULT_DISPLACEMENTS,
    seeds: int = 2,
    target_snr: float = 7.0,
    voxel_mm: float = 13.0,
    lcmodel: Path | None = None,
    progress=None,
) -> list[Cell]:
    """Fit every (fraction x displacement x condition x seed) cell."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fits = out_dir / "fits"
    fits.mkdir(exist_ok=True)
    sw = 1.0 / dwell

    sigma = solve_sigma(truth, points=points, dwell=dwell, hzppm=hzppm,
                        target_snr=target_snr, basis=basis_path,
                        lcmodel=lcmodel, out=fits)

    jobs = [(f, d, c, s) for f in fractions for d in displacements
            for c in CONDITIONS for s in range(seeds)]
    cells: list[Cell] = []
    for i, (frac, disp, cond, seed) in enumerate(jobs):
        voxel = build_voxel(truth, points=points, dwell=dwell, hzppm=hzppm,
                            csf_fraction=frac, displacement_mm=disp,
                            voxel_mm=voxel_mm)
        result = simulate(voxel, spectral_width=sw, hzppm=hzppm, sigma=sigma,
                          seed=seed, **CONDITIONS[cond])
        tag = f"f{int(round(frac*100)):02d}_d{disp:+.2f}_{cond}_s{seed}".replace(".", "p")
        tab = _fit(result.fid, tag, fits, basis=basis_path, hzppm=hzppm,
                   dwell=dwell, points=points, lcmodel=lcmodel)
        by = {c.metabolite: c for c in tab.concentrations}
        cells.append(Cell(
            csf_fraction=frac, displacement_mm=disp,
            csf_fraction_water=voxel.csf_fraction_water,
            condition=cond, seed=seed,
            fwhm_ppm=tab.fwhm_ppm, snr=tab.snr,
            residual_before=result.residual_before,
            residual_after=result.residual_after,
            ratios={m: (by[m].ratio if m in by else None) for m in REPORTED},
            pct_sd={m: (by[m].pct_sd if m in by else None) for m in REPORTED},
        ))
        if progress:
            progress(i + 1, len(jobs), tag)
    return cells


def to_frame(cells: list[Cell], truth: GroundTruth):
    """Long-form table with the bias against truth already computed."""
    import pandas as pd

    want = truth_ratios(truth)
    rows = []
    for cell in cells:
        base = {k: v for k, v in asdict(cell).items()
                if k not in ("ratios", "pct_sd")}
        for metabolite, ratio in cell.ratios.items():
            expected = want.get(metabolite)
            rows.append({**base, "metabolite": metabolite, "ratio": ratio,
                         "pct_sd": cell.pct_sd[metabolite], "truth": expected,
                         "bias_pct": (None if not expected or ratio is None
                                      else 100.0 * (ratio - expected) / expected)})
    return pd.DataFrame(rows)
