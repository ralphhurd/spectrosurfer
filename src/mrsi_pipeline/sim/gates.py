"""Gate selection bias, measured on a phantom where every voxel is identical.

The plan's observation: with identical truth everywhere, **any difference
between the gated and the ungated average is pure selection**, cleanly separable
from every other effect. On real data a gate's effect is confounded with real
composition differences between the voxels it keeps and drops; here there are
none, so what is left is the gate.

The mechanism is arithmetic rather than subtle. ``%SD = SD/value``, so for a
given noise level a voxel whose fitted value happens to be **high** gets a
**low** %SD and survives the gate. Gating on a metabolite's own %SD therefore
selects on that metabolite's value, and the surviving mean is biased upward by
construction. On the real studies that showed as rho(ratio, %SD) of -0.74 to
-0.91 and kept-vs-rejected means differing by +118 % to +205 %, but those
numbers could not distinguish selection from genuine voxel differences.

Gates that do **not** read the metabolite under study -- the denominator's %SD,
or S/N -- are included because RH's expectation was that "snr would have been
the better gate", and because the real-data analysis found no quality measure
that is independent of the value: S/N correlates +0.10 to +0.45 with the ratio,
measured sigma +0.31 to +0.72, FWHM -0.45 to -0.71. Whether that residual
correlation is enough to bias an average is what this measures.

Measured on the uniform phantom, Glu at 0.05 ppm. ``selection`` is the gated
mean against the **ungated** one, i.e. the gate's own contribution with the
fit's bias divided out:

=========  ====  =====  =========  =========  =========
gate       lim   kept   S/N 3      S/N 6      S/N 18
=========  ====  =====  =========  =========  =========
metab %SD    30  61-99%    +6.3 %     +0.8 %     +0.1 %
metab %SD    20   9-93%   +16.4 %     -1.3 %     +0.0 %
denom %SD    10  12-98%   -14.2 %     -4.7 %     +0.2 %
denom %SD     7  0-92%         --     -6.0 %     -0.7 %
S/N floor     8  0-84%         --     -6.1 %     -1.0 %
=========  ====  =====  =========  =========  =========

**The three gates do three different things, and the signs are the point.**

* **The metabolite gate pushes bias UP**, in the same direction as the fit's own
  error, so it makes a biased average worse: at S/N 3 a 20 % limit adds 16.4
  points on top of an already +43 % fit bias, while keeping 9 % of the grid.
  ``%SD = SD/value`` is the whole mechanism.
* **The denominator gate pushes DOWN**, and therefore *improves* accuracy here.
  It is not selection-free -- a voxel with a low Cre+PCr %SD has a **high**
  fitted denominator, so its ratio reads low -- but it selects opposite to the
  bias. At S/N 6 it takes Glu +25.5 % to +18.0 %. **This qualifies the earlier
  real-data reading that the denominator gate "is independent of the
  metabolite": it is, but not independent of the ratio.**
* **An S/N floor also improves it** (+25.5 % -> +17.9 % at S/N 6), which is RH's
  "snr would have been the better gate". The reason is arm 1's: bias falls with
  S/N, so keeping the high-S/N voxels keeps the less biased ones. That is a
  *correction*, not a selection artefact.

**Inverse-variance weighting is the same question without the cliff**, and the
plan warned that "weighting inherits the problem -- weighting by a
value-correlated quantity pulls the mean exactly as gating does". Half right,
and the half that matters is *which* uncertainty is used. LCModel reports **%SD,
a relative uncertainty**; the absolute one is ``sigma = ratio * %SD/100``.
Weighting by ``1/%SD^2`` is weighting by ``value^2``. Measured on the same
478 voxel fits, bias against truth with the shift from the unweighted mean in
brackets:

====================  ==============  ==============  ==============
scheme                S/N 17          S/N 6           S/N 3
====================  ==============  ==============  ==============
unweighted            +8.5 %          +26.3 %         +44.0 %
1/sigma_abs^2         +7.4 % (-1.0)   +20.6 % (-4.5)  +34.1 % (-6.9)
1/%SD^2 (relative)    +8.6 % (+0.1)   +25.8 % (-0.4)  +50.0 % (+4.1)
1/sigma_denom^2       +7.2 % (-1.2)   +19.7 % (-5.2)  +32.7 % (-7.9)
S/N^2                 +7.4 % (-1.0)   +20.4 % (-4.7)  +37.1 % (-4.8)
====================  ==============  ==============  ==============

* **Proper inverse-variance weighting improves accuracy** -- ``1/sigma_abs^2``
  takes +44.0 % to +34.1 % at the lowest SNR, the same direction as the S/N gate
  and for the same reason.
* **Weighting by the relative %SD is the trap the plan warned about**, and it is
  the only scheme that makes things *worse* (+4.1 points at S/N 3). It is
  ``value^2`` weighting wearing a statistical name.
* **Weighting by the denominator's uncertainty is best** (-7.9 points) and is
  independent of the metabolite under study -- the same property that made the
  denominator *gate* work.
* **Unlike a gate, none of this discards data**, so the accuracy gain is not
  paid for in n. Where a gate at S/N 3 kept 12-31 % of the grid to buy its
  improvement, the weighted mean uses every voxel.

⚠️ **The gate results are bought with n.** At S/N 3 the useful gates keep
12-31 % of the grid, so their accuracy gain is paid for in variance; the
weighted means above are not. And on real data the kept and dropped voxels also
differ in composition, which a uniform phantom removes by construction.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .phantom import DEFAULT_TAPER_PPM

#: Metabolite %SD limits to test. ``None`` is the shipped default (off); 30 is
#: what the prior work used and what `--metab-crlb 30` reproduces.
METABOLITE_LIMITS = (None, 30.0, 20.0, 10.0)

#: Denominator (Cre+PCr) %SD limits. 10 is the shipped default, 7 the workbook's.
DENOMINATOR_LIMITS = (None, 10.0, 7.0)

#: S/N floors, RH's suggested alternative.
SNR_FLOORS = (None, 4.0, 8.0)


@dataclass
class VoxelFit:
    """One fitted voxel of the uniform phantom."""

    linewidth_ppm: float
    sigma: float
    voxel: tuple[int, int]
    replicate: int
    snr: float
    ratio: float
    pct_sd: float
    denominator_pct_sd: float

    def passes(self, *, metabolite_limit=None, denominator_limit=None,
               snr_floor=None) -> bool:
        if metabolite_limit is not None and self.pct_sd >= metabolite_limit:
            return False
        if denominator_limit is not None and self.denominator_pct_sd >= denominator_limit:
            return False
        if snr_floor is not None and self.snr < snr_floor:
            return False
        return True


def selection_bias(fits: list[VoxelFit], truth_ratio: float, **gate) -> dict:
    """What a gate does to the average of an identically-composed grid.

    Reports the bias of the surviving mean against the known truth, and how much
    of the grid survived. On a uniform phantom the ungated mean's departure is
    the fit's own bias; **the difference between gated and ungated is the gate's
    contribution alone**.
    """
    kept = [f for f in fits if f.passes(**gate)]
    if not kept:
        return {"n": 0, "kept_fraction": 0.0, "mean": np.nan, "bias_pct": np.nan,
                "selection_pct": np.nan}
    mean = float(np.mean([f.ratio for f in kept]))
    ungated = float(np.mean([f.ratio for f in fits]))
    return {
        "n": len(kept),
        "kept_fraction": len(kept) / len(fits),
        "mean": mean,
        "bias_pct": 100.0 * (mean - truth_ratio) / truth_ratio,
        # The gate's own contribution, with the fit's bias divided out.
        "selection_pct": 100.0 * (mean - ungated) / ungated if ungated else np.nan,
    }


def run_gates(
    truth,
    out_dir: Path,
    *,
    basis_path: Path,
    basis,
    points: int,
    dwell: float,
    hzppm: float,
    metabolite: str = "Glu",
    linewidths: tuple[float, ...] = (0.05,),
    sigmas: tuple[float, ...] = (2e-3, 6e-3, 1.4e-2),
    replicates: int = 8,
    n_voxels: int = 20,
    matrix: tuple[int, int] = (16, 16),
    fov_mm: tuple[float, float] = (160.0, 160.0),
    box_mm: tuple[float, float] = (45.0, 50.0),
    workers: int = 10,
    lcmodel: Path | None = None,
    seed: int = 5,
    taper_ppm: float = DEFAULT_TAPER_PPM,
) -> list[VoxelFit]:
    """Fit many voxels of a **uniform** phantom, keeping each one's %SD."""
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    from ..lcmodel.control import LCModelControl
    from ..lcmodel.raw import write_raw
    from ..lcmodel.runner import run_control
    from ..lcmodel.tab import parse_tab
    from ..recon.ecc import ECCSettings
    from ..recon.fermi import (DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                               sage_parameters)
    from .arm1 import ARM1_WATER_RATIO
    from .hetero import classify_overlap
    from .phantom import (DEFAULT_TAPER_PPM, LOCALISATION_PPM, build_phantom, eddy_transient,
                          _phase_encode_noise)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT,
                                 matrix[0])
    interior, _ = classify_overlap((2 * matrix[0], 2 * matrix[1]), fov_mm, box_mm)
    rng = np.random.default_rng(seed)
    chosen = [interior[k] for k in
              rng.choice(len(interior), min(n_voxels, len(interior)),
                         replace=False)]

    common = dict(matrix=matrix, fov_mm=fov_mm, box_mm=box_mm, points=points,
                  taper_ppm=taper_ppm,
                  dwell=dwell, hzppm=hzppm, metabolite_ppm=LOCALISATION_PPM,
                  basis=basis,
                  b0_offsets=np.random.default_rng(11).normal(0.0, 3.55, size=matrix),
                  eddy_phase=eddy_transient(matrix, points, dwell, seed=11))

    out: list[VoxelFit] = []
    for width in linewidths:
        probe = build_phantom(truth, target_ppm=width, water_amplitude=1e6,
                              **common)
        phantom = build_phantom(
            truth, target_ppm=width,
            water_amplitude=ARM1_WATER_RATIO * 1e6 / probe.meta["water_ratio"],
            **common)
        reference = float(np.abs(build_phantom(
            truth, target_ppm=width, water_amplitude=0.0, **common).kspace).max())

        def one(job):
            sigma, replicate = job
            noisy = replace(phantom, kspace=phantom.kspace + _phase_encode_noise(
                phantom.kspace.shape, reference * sigma, replicate))
            volume = noisy.reconstruct(2 * matrix[0], fermi=True,
                                       fermi_cutoff=cutoff, fermi_kt=kt,
                                       ecc_zf=ECCSettings(extrapolation="linear"))
            rows = []
            for (i, j) in chosen:
                tag = f"w{width:.3f}_s{sigma:.1e}_r{replicate}_{i}_{j}"
                raw = write_raw(out_dir / f"{tag}.RAW",
                                volume[i, j].astype(np.complex128), tag)
                control = LCModelControl(
                    basis=basis_path, raw=raw, title=tag,
                    tab=out_dir / f"{tag}.tab", csv=out_dir / f"{tag}.csv",
                    hzpppm=hzppm, deltat=dwell, nunfil=points)
                control.write(out_dir / f"{tag}.CONTROL")
                run_control(control, binary=lcmodel)
                tab = parse_tab(control.tab)
                by_name = {c.metabolite: c for c in tab.concentrations}
                target = by_name.get(metabolite)
                denominator = by_name.get("Cre+PCr")
                if target is None or denominator is None:
                    continue
                rows.append(VoxelFit(width, sigma, (i, j), replicate, tab.snr,
                                     target.ratio, target.pct_sd,
                                     denominator.pct_sd))
            return rows

        jobs = [(s, r) for s in sigmas for r in range(replicates)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch in pool.map(one, jobs):
                out.extend(batch)
    return out


def write_gate_table(fits: list[VoxelFit], truth_ratio: float, path: Path
                     ) -> Path:
    """Every gate against every noise level, with the selection term separated."""
    path = Path(path)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["linewidth_ppm", "sigma", "mean_snr", "gate", "limit",
                         "n", "kept_fraction", "mean", "bias_pct",
                         "selection_pct"])
        keys = sorted({(f.linewidth_ppm, f.sigma) for f in fits})
        for width, sigma in keys:
            group = [f for f in fits if f.linewidth_ppm == width
                     and f.sigma == sigma]
            snr = float(np.mean([f.snr for f in group]))
            for name, limits, kwarg in (
                    ("metabolite_%SD", METABOLITE_LIMITS, "metabolite_limit"),
                    ("denominator_%SD", DENOMINATOR_LIMITS, "denominator_limit"),
                    ("snr_floor", SNR_FLOORS, "snr_floor")):
                for limit in limits:
                    stats = selection_bias(group, truth_ratio, **{kwarg: limit})
                    writer.writerow([
                        width, sigma, round(snr, 1), name,
                        "" if limit is None else limit, stats["n"],
                        round(stats["kept_fraction"], 3),
                        round(stats["mean"], 5) if stats["n"] else "",
                        round(stats["bias_pct"], 2) if stats["n"] else "",
                        round(stats["selection_pct"], 2) if stats["n"] else ""])
    return path
