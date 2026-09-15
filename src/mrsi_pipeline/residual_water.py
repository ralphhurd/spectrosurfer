"""Measure the residual water left by a suppression train, from acquired data.

This is the empirical counterpart to :mod:`mrsi_pipeline.wsupp`, which *designs*
the suppression: here we *measure* what a real acquisition actually left, so the
default and a modified VAPOR (or CHESS) can be compared on the scanner.

Two paths, because the right reference differs:

* **Single voxel** — the P-file carries its own **unsuppressed water reference**
  (the first frames, ~40x larger; see :mod:`mrsi_pipeline.svs.pfile`). So the
  residual is reported as an **absolute Mz/M0 fraction** = residual water /
  unsuppressed water, which is exactly the quantity ``wsupp`` targets (2-5%).
  Valid even in a half-CSF voxel, since the water reference is always present.

* **MRSI** — there is usually no per-voxel water reference. Residual water is
  reported per voxel in **two** ways: an **absolute institutional-unit (IU)**
  amplitude (the recon's own consistent units, so two acquisitions in one
  session with the same receiver gain are directly comparable -- the gain is
  read from the header and a mismatch is flagged), **and** relative to the NAA
  peak. The IU number is the one that survives CSF-in-the-box, where NAA -> 0.

Residual water is isolated the way ECC does it -- a low-pass about the carrier
(:func:`mrsi_pipeline.recon.ecc.water_reference`) -- and its amplitude taken over
the first :data:`AMPLITUDE_POINTS` of the FID, where water dominates and neither
signal has decayed into noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .recon.ecc import DEFAULT_LOWPASS_HZ, water_reference

#: FID start window the water amplitude is averaged over (magnitude, per frame).
#: Matches ``svs.pfile``'s water-amplitude window -- water-dominated, pre-decay.
AMPLITUDE_POINTS = 64


@dataclass(frozen=True)
class SvsResidual:
    """Residual water for one single-voxel acquisition, as a Mz/M0 fraction."""

    residual_pct: float          # 100 * residual water / unsuppressed reference
    unsuppressed_amp: float      # coil-combined unsuppressed water amplitude
    residual_amp: float          # coil-combined residual water amplitude
    n_water: int                 # unsuppressed frames used
    n_average: int               # suppressed frames used
    n_coils: int


def _frame_water_amp(frames: np.ndarray, sw: float, lowpass_hz: float) -> float:
    """Mean per-frame residual-water magnitude over the FID-start window.

    Magnitude is taken **per frame** before averaging, so the phase-cycling of
    the water reference (and of the suppressed averages) cannot cancel it.
    """
    water = water_reference(frames, sw, lowpass_hz)          # (n_frames, points)
    amp = np.abs(water[..., :AMPLITUDE_POINTS]).mean(axis=-1)  # per frame
    return float(amp.mean())


def measure_svs_residual_water(
    path: str | Path, *, lowpass_hz: float = DEFAULT_LOWPASS_HZ
) -> SvsResidual:
    """Residual water as an absolute Mz/M0 % for one single-voxel P-file."""
    from .svs.pfile import read_coil_frames, read_svs_layout, split_frames

    layout = read_svs_layout(path)
    sw = layout.spectral_width
    # RMS-combine the coils: the ratio residual/unsuppressed is combination-
    # invariant, but summing the coil powers keeps a per-coil amplitude honest.
    unsup2 = res2 = 0.0
    for c in range(layout.n_coils):
        water, metab = split_frames(read_coil_frames(path, c, layout), layout)
        unsup2 += _frame_water_amp(water, sw, lowpass_hz) ** 2
        res2 += _frame_water_amp(metab, sw, lowpass_hz) ** 2
    unsup, res = np.sqrt(unsup2), np.sqrt(res2)
    return SvsResidual(
        residual_pct=100.0 * res / unsup,
        unsuppressed_amp=unsup, residual_amp=res,
        n_water=layout.n_water, n_average=layout.n_average, n_coils=layout.n_coils,
    )


#: NAA band the MRSI reference peak is taken from (ppm), matching prewhiten.
NAA_BAND = (1.8, 2.2)


@dataclass(frozen=True)
class MrsiResidual:
    """Per-voxel residual water for one MRSI acquisition, over the analysed grid.

    ``water_iu`` is the absolute residual-water amplitude in the recon's own
    (institutional) units -- comparable between two acquisitions in one session
    at the same receiver gain, and the number that survives CSF-in-the-box.
    ``water_over_naa`` divides by the per-voxel NAA peak; it is only meaningful
    where NAA is well above noise (parenchyma), so ``naa_iu`` is kept for masking.
    All arrays are ``(n_rows, n_cols)`` over the analysed sub-voxel grid.
    """

    grid: object
    water_iu: np.ndarray
    naa_iu: np.ndarray
    water_over_naa: np.ndarray
    spectral_width: float
    hzppm: float
    points: int


def measure_mrsi_residual_water(
    pfile: str | Path, *, lowpass_hz: float = DEFAULT_LOWPASS_HZ, **recon_kwargs
) -> MrsiResidual:
    """Per-voxel residual water (IU) and residual/NAA for one MRSI P-file.

    Uses ``volume_pre_ecc``: ECC is a phase rotation, so it leaves the residual-
    water *amplitude* unchanged, but the pre-ECC volume avoids any doubt.
    ``recon_kwargs`` pass through to :func:`mrsi_pipeline.recon.recon.reconstruct`.
    """
    from .recon.prewhiten import ppm_axis
    from .recon.recon import reconstruct

    result = reconstruct(pfile, **recon_kwargs)
    vol = result.volume_pre_ecc
    sw, hzppm, n = result.layout.spectral_width, result.hzppm, result.layout.points
    ppm = ppm_axis(n, sw, hzppm)
    naa = (ppm > min(NAA_BAND)) & (ppm < max(NAA_BAND))

    grid = result.physical_grid()
    water_iu = np.empty((grid.n_rows, grid.n_cols))
    naa_iu = np.empty((grid.n_rows, grid.n_cols))
    for i, row in enumerate(range(grid.row_min, grid.row_max + 1)):
        for j, col in enumerate(range(grid.col_min, grid.col_max + 1)):
            fid = vol[row, col]
            water = water_reference(fid, sw, lowpass_hz)
            water_iu[i, j] = float(np.abs(water[:AMPLITUDE_POINTS]).mean())
            spec = np.abs(np.fft.fftshift(np.fft.fft(fid)))
            naa_iu[i, j] = float(spec[naa].max())
    return MrsiResidual(
        grid=grid, water_iu=water_iu, naa_iu=naa_iu,
        water_over_naa=water_iu / naa_iu,
        spectral_width=sw, hzppm=hzppm, points=n,
    )


def csf_fraction_grid(seg_dir: str | Path, grid) -> np.ndarray:
    """Per-voxel CSF fraction over the analysed grid, as ``(n_rows, n_cols)``.

    CSF is the remainder the segmentation does not assign to a tissue class:
    ``clip(1 - gm - wm - subcort, 0, 1)`` (see ``segmentation/project.py`` --
    "the remainder is CSF/background"). The gm/wm/subcort ``_percentages_*.txt``
    are read from ``seg_dir``; a few PSF-inflated edge voxels sum above 1 and
    clip to CSF 0, which is correct -- they are dense tissue.
    """
    from .io.segmentation_txt import parse_segmentation_txt

    seg_dir = Path(seg_dir).expanduser()

    def load(token: str):
        hits = sorted(seg_dir.glob(f"*_percentages_{token}.txt"))
        if not hits:
            raise SystemExit(f"error: no *_percentages_{token}.txt in {seg_dir}")
        return parse_segmentation_txt(hits[0])

    total = load("gm").add(load("wm"), fill_value=0.0).add(load("subcort"), fill_value=0.0)
    csf = (1.0 - total).clip(lower=0.0, upper=1.0)
    out = np.full((grid.n_rows, grid.n_cols), np.nan)
    for i in range(grid.n_rows):
        for j in range(grid.n_cols):
            mask_value = i * grid.n_cols + j + 1        # GridSpec.mask_value, row-major
            if mask_value in csf.index:
                out[i, j] = float(csf.loc[mask_value])
    return out


def csf_slope(water_iu: np.ndarray, csf: np.ndarray) -> tuple[float, float]:
    """Within-sequence slope of residual water IU against CSF fraction.

    A least-squares fit of ``water_iu ~ a * csf_fraction + b`` over the voxels
    with a finite CSF fraction, returning ``(slope, pearson_r)``. This is the
    read on whether *this* suppression train nulls CSF: a steep **negative**
    slope means residual water falls off toward CSF while the parenchyma
    reference stays strong. It is a per-sequence quantity, so -- unlike a
    cross-sequence ratio -- it is not confounded when two trains leave a
    different overall reference amplitude. ``nan`` if fewer than two voxels
    have a finite CSF fraction, or CSF fraction is constant.
    """
    good = np.isfinite(csf)
    x, y = csf[good], water_iu[good]
    if x.size < 2 or np.ptp(x) == 0:
        return float("nan"), float("nan")
    slope = float(np.polyfit(x, y, 1)[0])
    r = float(np.corrcoef(x, y)[0, 1])
    return slope, r


def _resolve_pfile(spec: str) -> Path:
    """A P-file path, or a study dir (optionally ``dir:series``) to discover in."""
    from .io.config import discover_pfile

    if ":" in spec and not Path(spec).exists():
        d, _, s = spec.rpartition(":")
        found = discover_pfile(Path(d).expanduser(), int(s))
    else:
        p = Path(spec).expanduser()
        found = p if p.is_file() else discover_pfile(p)
    if not found:
        raise SystemExit(f"error: no P-file found for {spec!r}")
    return found


def build_parser():
    import argparse

    p = argparse.ArgumentParser(
        prog="mrsi-residual-water",
        description="Measure residual water left by a suppression train "
                    "(single voxel: absolute Mz/M0; MRSI: IU and /NAA per voxel).")
    subs = p.add_subparsers(dest="mode", required=True)
    for name, helptext in (("svs", "single-voxel Mz/M0 residual water"),
                           ("mrsi", "per-voxel MRSI residual water (IU and /NAA)")):
        sp = subs.add_parser(name, help=helptext)
        sp.add_argument("acquisitions", nargs="+", metavar="PFILE",
                        help="One P-file/study to measure, or two to compare "
                             "(read as default then modified). A study dir may be "
                             "given as 'dir' or 'dir:series'.")
        sp.add_argument("--labels", nargs="+", default=None,
                        help="Names for the acquisitions (default: default, modified).")
    p2 = subs.choices["mrsi"]
    p2.add_argument("--out", type=Path, help="Write a residual-water map PNG.")
    p2.add_argument("--segmentation", type=Path,
                    help="Study output dir with <scan>_percentages_gm/wm/subcort.txt; "
                         "splits residual water by CSF fraction (CSF = the remainder). "
                         "The point when CSF is deliberately in the PRESS box.")
    p2.add_argument("--csf-threshold", type=float, default=0.5,
                    help="A voxel is 'CSF-rich' at CSF fraction above this (default 0.5); "
                         "'parenchyma' is below 1 - this.")
    return p


def _label_for(i: int, labels) -> str:
    if labels and i < len(labels):
        return labels[i]
    return ("default", "modified")[i] if i < 2 else f"acq{i}"


def main(argv=None) -> int:
    import sys

    args = build_parser().parse_args(argv)
    labels = args.labels

    if args.mode == "svs":
        results = []
        for i, spec in enumerate(args.acquisitions):
            r = measure_svs_residual_water(_resolve_pfile(spec))
            results.append(r)
            print(f"{_label_for(i, labels):>10}: residual water {r.residual_pct:.2f}% "
                  f"of unsuppressed (Mz/M0)  [{r.n_coils} coils, {r.n_average} averages]")
        if len(results) == 2:
            d = results[1].residual_pct - results[0].residual_pct
            print(f"{'delta':>10}: {d:+.2f} %-points "
                  f"({_label_for(1, labels)} - {_label_for(0, labels)})")
        return 0

    # mrsi
    import numpy as np
    measured = []
    for i, spec in enumerate(args.acquisitions):
        r = measure_mrsi_residual_water(_resolve_pfile(spec))
        measured.append(r)
        print(f"{_label_for(i, labels):>10}: residual water IU median {np.median(r.water_iu):.3e} "
              f"(range {r.water_iu.min():.2e}-{r.water_iu.max():.2e}); "
              f"/NAA median {np.median(r.water_over_naa):.3f}  "
              f"[{r.grid.n_rows}x{r.grid.n_cols} grid]")
    if len(measured) == 2:
        a, b = measured
        naa_scale = float(np.median(b.naa_iu) / np.median(a.naa_iu))
        flag = "" if 0.9 <= naa_scale <= 1.1 else "  ⚠ gains differ — IU not directly comparable"
        print(f"{'IU ratio':>10}: {np.median(b.water_iu) / np.median(a.water_iu):.3f} "
              f"({_label_for(1, labels)}/{_label_for(0, labels)}); "
              f"NAA-scale check {naa_scale:.3f}{flag}")

    csf = None
    if getattr(args, "segmentation", None):
        csf = csf_fraction_grid(args.segmentation, measured[0].grid)
        thr = args.csf_threshold
        rich, paren = csf > thr, csf < (1.0 - thr)
        print(f"{'':>10}  tissue split (CSF = 1 - gm - wm - subcort; "
              f"{int(np.nansum(rich))} CSF-rich >{thr:g}, {int(np.nansum(paren))} parenchyma):")
        slopes = []
        for i, m in enumerate(measured):
            cr = np.median(m.water_iu[rich]) if rich.any() else float("nan")
            pr = np.median(m.water_iu[paren]) if paren.any() else float("nan")
            slope, r = csf_slope(m.water_iu, csf)
            slopes.append(slope)
            print(f"{_label_for(i, labels):>10}:   residual water IU  "
                  f"CSF-rich {cr:.3e}   parenchyma {pr:.3e}   "
                  f"slope vs CSF frac {slope:+.2e}/frac (r {r:+.2f})")
        if len(measured) == 2 and np.isfinite(slopes[0]) and slopes[0] != 0:
            factor = slopes[1] / slopes[0]
            print(f"{'CSF null':>10}: {_label_for(1, labels)} slope is {factor:.1f}x the "
                  f"{_label_for(0, labels)} slope — a steeper negative slope means residual "
                  f"water falls off more toward CSF (better CSF null, parenchyma reference kept)")

    if getattr(args, "out", None):
        _plot_mrsi(measured, labels, args.out, csf)
        print(f"wrote {args.out}")
    return 0


def _plot_mrsi(measured, labels, out: Path, csf=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    n = len(measured)
    ncol = n + (1 if csf is not None else 0)
    vmax = max(float(m.water_iu.max()) for m in measured)
    fig, axes = plt.subplots(1, ncol, figsize=(4.6 * ncol, 4.4), squeeze=False)
    for i, m in enumerate(measured):
        ax = axes[0][i]
        # origin="upper" so row_min is at the top, matching panel C and the
        # anatomical images (anterior up). "lower" here rendered the maps
        # vertically flipped against the anatomy.
        im = ax.imshow(m.water_iu, origin="upper", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(f"{_label_for(i, labels)}\nresidual water (IU), "
                     f"median {np.median(m.water_iu):.2e}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046)
    if csf is not None:
        ax = axes[0][n]
        cols = ("#1f77b4", "#e6550d", "#2ca02c")
        for i, m in enumerate(measured):
            good = np.isfinite(csf)
            slope, r = csf_slope(m.water_iu, csf)
            label = _label_for(i, labels)
            if np.isfinite(slope):
                label += f"  (slope {slope:+.1e}/frac, r {r:+.2f})"
            ax.scatter(csf[good], m.water_iu[good], s=18, alpha=0.7,
                       color=cols[i % len(cols)], label=label)
        ax.set_xlabel("CSF fraction")
        ax.set_ylabel("residual water (IU)")
        ax.set_title("residual water vs CSF fraction", fontsize=9)
        ax.set_ylim(0, vmax * 1.05)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("MRSI residual water per voxel", fontweight="bold")
    fig.tight_layout()
    out = out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=135)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
