"""``mrsi-sim-pfile``: build a simulated study as a GE P-file, reproducibly.

The first simulated P-file (``testcsi_sim``) was produced by a scratch script
that no longer exists, so the study it underpins could not be rebuilt — the same
failure that ``mrsi-truth`` was written to prevent for the ground truth. This is
that command for the acquisition::

    mrsi-sim-pfile --truth ~/Desktop/truth/testcsi53_sum_truth.npz \\
                   --template ~/Desktop/mrsi_data/testcsi_test \\
                   --out-dir ~/Desktop/mrsi_data/testcsi_sim2 --linewidth 0.060

**Only the spectroscopy is simulated.** The header, the per-channel sensitivity
and the per-channel noise level all come from the template study, so the coil
structure a recon sees is a real array's and the geometry parser sees a real
prescription. That is what makes the output exercise the reader, the frame
ordering, the coil loop and the geometry parser rather than bypassing them.

⚠️ **The output carries the template's exam and series identifiers.** It is
derived data — a simulation wearing a real study's header, not a de-identified
scan — and belongs under the same governance as the study it was built from.

📌 **Expect the recon's water QC to flag a channel on every simulated study.**
It is a true observation, not a defect: the phantom's object is confined to the
PRESS box, so out-of-box signal is point-spread leakage rather than tissue, and
the array's most peripherally-sensitive channel then trips the outlier rule. See
:mod:`~mrsi_pipeline.recon.qc` for the measurement. Harmless here — combination
reads the water-dominated first FID point inside the box, and the analysed grid
is entirely within PRESS.

🔑 **``--basis`` is what reaches the narrow linewidths, and it is usually what
you want.** Two routes build the metabolites:

* **Default (``.COORD`` curves).** These carry the study's *own* linewidth
  (0.0565 ppm on the 9x9 sum) and apodisation only broadens, so the floor is
  that width and ``--linewidth`` is refused below it.
* **``--basis`` (recommended for a sweep).** The basis carries only its
  intrinsic lineshape, so **the whole 0.02-0.09 ppm range comes from one truth**
  — and from the *well-determined whole-grid* composition, which is the point.

⚠️ **Do NOT reach for ``mrsi-truth --sharpest K`` to get a narrow line.** It
bottoms out near 0.036 ppm and *costs the composition*: sharp sub-voxels are a
different part of the slab, and NAA/(Cre+PCr) runs 1.109 (whole grid) -> 1.358
(sharp-12) -> 1.679 (sharp-6) -> 1.525 (sharp-3), non-monotonically. A linewidth
ladder built that way confounds linewidth with composition. Use one truth and
``--basis``; amplitudes are the truth's own and they come back (fitted at
0.02 ppm: NAA -0.5 %, Glu +4.5 %, MYO -1.9 %, GPC -4.9 %).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

#: Band the per-channel sensitivity is estimated from. NAA, matching
#: :mod:`~mrsi_pipeline.recon.prewhiten` — see its module docs for why a
#: metabolite peak and not the water-dominated first FID point.
SENSITIVITY_BAND = (1.8, 2.2)

#: Off-resonance band the per-channel noise level is measured in.
NOISE_BAND_PPM = (10.0, 24.0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mrsi-sim-pfile",
        description="Write a simulated study as a GE P-file readable by the pipeline.",
    )
    p.add_argument("--truth", required=True, type=Path,
                   help="Ground truth .npz from mrsi-truth (its .json must sit beside it).")
    p.add_argument("--template", required=True, type=Path,
                   help="Study directory or P-file supplying the header, coil "
                        "sensitivities and per-channel noise.")
    p.add_argument("--out-dir", required=True, type=Path,
                   help="Study directory to create; the P-file goes in a "
                        "'sim_pfile.7' subdirectory, as a real study does.")
    p.add_argument("--linewidth", type=float, required=True,
                   help="Simulated Voigt input in ppm. LCModel reports roughly "
                        "18 %% less than this. Without --basis it must be >= the "
                        "truth's own width; with --basis any width down to the "
                        "basis grid is reachable.")
    p.add_argument("--basis", type=Path,
                   help="LCModel .basis. Builds the metabolites from the basis "
                        "rather than the truth's .COORD curves, which is what "
                        "reaches 0.02-0.03 ppm. Strongly recommended for a "
                        "linewidth sweep: one truth then serves every rung.")
    p.add_argument("--target-snr", type=float,
                   help="Per-voxel spectral S/N to calibrate the noise to "
                        "(NAA peak / 2*SD, centre voxel, measured through the "
                        "real recon path). Prints the absolute sigma it solved "
                        "for; pass that as --noise-sigma to hold the noise fixed "
                        "while changing the linewidth, which is the only way two "
                        "linewidth conditions form a fair pair.")
    p.add_argument("--noise-sigma", type=float,
                   help="Absolute per-sample k-space noise SD, in the phantom's "
                        "own units. Overrides --target-snr.")
    p.add_argument("--noise-scale", type=float, default=1.0,
                   help="Relative per-channel noise weighting, taken from the "
                        "template so channels differ as they really do.")
    p.add_argument("--water-ratio", type=float, default=27.0,
                   help="Residual water, as a multiple of the metabolite peak. "
                        "⚠️ There is no physical water-free condition — every "
                        "real acquisition and every basis spectrum carries "
                        "residual water — so this is not a knob to turn to zero. "
                        "It is enforced because a water-free simulation makes "
                        "post-ZF ECC fit its phase to noise, which inverts NAA "
                        "while leaving Cr upright. Must stay above "
                        "sim.phantom.MIN_WATER_RATIO_FOR_ECC.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scan-id", default="testcsi_sim",
                   help="Prefix for the segmentation files written alongside.")
    p.add_argument("--regions", action="store_true", default=True,
                   help="Also write centred all/7x7/5x5/3x3 percentages files.")
    return p


def load_truth(path: Path):
    """Rebuild a :class:`GroundTruth` from ``mrsi-truth``'s .npz + .json pair."""
    from .truth import GroundTruth

    npz = np.load(path, allow_pickle=True)
    manifest = json.loads(path.with_suffix(".json").read_text())
    truth = GroundTruth(
        ppm=npz["ppm"],
        amplitudes=manifest["amplitudes"],
        composite=npz["composite"],
        unit_curves={k[5:]: npz[k] for k in npz.files if k.startswith("unit_")},
    )
    return truth, manifest


def channel_profiles(pfile: Path, sw: float, hzppm: float):
    """Per-channel complex sensitivity and noise SD, measured on the template.

    Returns ``(sensitivity, noise_sd)`` shaped ``(n_coils, nx, ny)`` and
    ``(n_coils,)``. Streaming one coil at a time, as the recon does.
    """
    from ..recon.pfile_data import iter_coil_kspace, read_layout
    from ..recon.spatial import kspace_to_image
    from ..recon.prewhiten import ppm_axis

    layout = read_layout(pfile)
    sens, noise = [], []
    for _, kspace in iter_coil_kspace(pfile, layout):
        images = kspace_to_image(kspace)
        spectra = np.fft.fftshift(np.fft.fft(images, axis=-1), axes=-1)
        ppm = ppm_axis(spectra.shape[-1], sw, hzppm)

        band = (ppm > min(SENSITIVITY_BAND)) & (ppm < max(SENSITIVITY_BAND))
        within = spectra[..., band]
        peak = np.abs(within).mean(axis=(0, 1)).argmax()
        sens.append(within[..., peak])

        quiet = (ppm > min(NOISE_BAND_PPM)) & (ppm < max(NOISE_BAND_PPM))
        noise.append(float(spectra[..., quiet].real.std()))
    return np.array(sens), np.array(noise)


def _centre_spectrum(coil_kspace, layout, sw, sigma, seed):
    """Reconstruct in memory through the REAL recon path, return centre voxel."""
    from ..recon.ecc import ECCSettings
    from ..recon.fermi import apply_fermi
    from ..recon.recon import apply_spatial_path, combine_coils
    from ..recon.spatial import kspace_to_image

    rng = np.random.default_rng(seed)

    def images():
        for c in range(layout.n_coils):
            k = coil_kspace(c, sigma, rng)
            # 🐛 FIXED 2026-10-09. `image_to_acquired_kspace` emits DC at n/2
            # since 2026-08-25, where fermi_axis centres its window, so filter
            # directly (as Phantom.reconstruct). The fftshift/ifftshift pair
            # left here from the 2026-08-09 workaround made it a HIGH-PASS, so
            # --target-snr calibrated sigma on a recon that is not the pipeline's.
            yield kspace_to_image(apply_fermi(k))

    volume = apply_spatial_path(combine_coils(images()), sw, 2 * layout.matrix[0],
                                ecc_zf=ECCSettings(extrapolation="linear"))
    c = layout.matrix[0]
    return volume[c, c]


def _spectral_snr(fid, sw, hzppm):
    """NAA peak over twice the off-resonance SD -- LCModel's own convention."""
    spec = np.fft.fftshift(np.fft.fft(fid))
    hz = np.fft.fftshift(np.fft.fftfreq(len(fid), 1.0 / sw))
    ppm = (4.65 - hz / hzppm)[::-1]
    real = spec[::-1].real
    peak = real[(ppm > 1.9) & (ppm < 2.1)].max()
    sd = real[(ppm > 10.0) & (ppm < 24.0)].std()
    return float(peak / (2 * sd)), float(peak)


def _solve_sigma(coil_kspace, layout, sw, target, seed):
    """S/N is linear in 1/sigma, so one trial fixes the scale."""
    hzppm = layout.hzppm
    trial = _spectral_snr(_centre_spectrum(coil_kspace, layout, sw, 0.0, seed),
                          sw, hzppm)[1]
    guess = trial / 1e3
    snr, _ = _spectral_snr(
        _centre_spectrum(coil_kspace, layout, sw, guess, seed), sw, hzppm)
    sigma = guess * snr / target
    check, _ = _spectral_snr(
        _centre_spectrum(coil_kspace, layout, sw, sigma, seed), sw, hzppm)
    print(f"# calibration: sigma {guess:.4g} -> S/N {snr:.1f}; solved "
          f"{sigma:.4g} -> S/N {check:.1f} (target {target})", file=sys.stderr)
    return sigma


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from ..recon.pfile_data import read_layout
    from ..recon.spatial import image_to_acquired_kspace
    from .pfile_writer import write_pfile
    from .phantom import (LOCALISATION_PPM, MIN_WATER_RATIO_FOR_ECC,
                          build_phantom)

    template = args.template
    if template.is_dir():
        from ..io.config import discover_pfile
        found = discover_pfile(template)
        if not found:
            raise SystemExit(f"error: no P-file found under {template}")
        template = found

    layout = read_layout(template)
    truth, manifest = load_truth(args.truth)
    # Acquisition parameters come from the TEMPLATE, not the truth's manifest:
    # the file being written has the template's header, so a mismatch would
    # produce a P-file whose header disagrees with its own data.
    hzppm, sw, points = layout.hzppm, layout.spectral_width, layout.points
    dwell = 1.0 / sw

    basis = None
    if args.basis:
        from .basis import read_basis
        basis = read_basis(args.basis)
        print(f"# metabolites from {args.basis.name} (basis route)", file=sys.stderr)

    floor = manifest.get("linewidth_ppm")
    if basis is None and floor and args.linewidth < floor:
        raise SystemExit(
            f"error: --linewidth {args.linewidth:.4f} is below this truth's own "
            f"width of {floor:.4f} ppm and apodisation only broadens. Pass "
            f"--basis to build the metabolites from the basis instead, which "
            f"reaches any width from this one truth."
        )

    nx, ny = layout.matrix
    print(f"# template {template.name}: {layout.n_coils} coils, {nx}x{ny}, "
          f"{points} points", file=sys.stderr)

    sens, noise_sd = channel_profiles(template, sw, hzppm)
    print(f"# per-channel noise SD {noise_sd.min():.3g}-{noise_sd.max():.3g}, "
          f"sensitivity |s| spread {np.abs(sens).std() / np.abs(sens).mean():.1%}",
          file=sys.stderr)

    if args.water_ratio < MIN_WATER_RATIO_FOR_ECC:
        raise SystemExit(
            f"error: --water-ratio {args.water_ratio} is below "
            f"MIN_WATER_RATIO_FOR_ECC ({MIN_WATER_RATIO_FOR_ECC}); post-ZF ECC "
            f"would fit its phase to noise"
        )
    common = dict(matrix=(nx, ny), fov_mm=(160.0, 160.0), box_mm=(45.0, 50.0),
                  points=points, dwell=dwell, hzppm=hzppm,
                  metabolite_ppm=LOCALISATION_PPM, target_ppm=args.linewidth,
                  basis=basis)
    # Two passes, as arm 1 does: water_ratio is measured against the metabolite
    # peak, so the amplitude that reaches a given ratio has to be calibrated.
    unit = build_phantom(truth, water_amplitude=1e6, **common).meta["water_ratio"]
    phantom = build_phantom(
        truth, water_amplitude=args.water_ratio * 1e6 / unit, **common)
    got = phantom.meta["water_ratio"]
    assert got >= MIN_WATER_RATIO_FOR_ECC, got
    print(f"# residual water {got:.1f}x the metabolite peak", file=sys.stderr)
    # image_to_acquired_kspace is the exact inverse of kspace_to_image (pinned
    # by a round-trip test), so this recovers the phantom's image volume in the
    # convention the per-coil weighting needs.
    from ..recon.spatial import kspace_to_image
    images = kspace_to_image(phantom.kspace)
    print(f"# phantom built at Voigt input {args.linewidth:.4f} ppm", file=sys.stderr)

    # Per-channel noise is used only for its SHAPE across channels -- the
    # template's absolute level is in the scanner's units and the phantom is in
    # its own, which is the mismatch that produced S/N 806 on the first attempt.
    weights = noise_sd / noise_sd.mean()

    def coil_kspace(c, sigma, rng):
        k = image_to_acquired_kspace(images * sens[c][:, :, None])
        if sigma:
            sd = sigma * weights[c] / np.sqrt(2)
            k = k + rng.normal(0, sd, k.shape) + 1j * rng.normal(0, sd, k.shape)
        return k

    sigma = args.noise_sigma
    if sigma is None:
        if not args.target_snr:
            raise SystemExit("error: give --target-snr or --noise-sigma")
        sigma = _solve_sigma(coil_kspace, layout, sw, args.target_snr, args.seed)
    print(f"# noise sigma {sigma:.6g} (phantom units) -> pass "
          f"--noise-sigma {sigma:.6g} to match this in another condition",
          file=sys.stderr)

    rng = np.random.default_rng(args.seed)

    def coils():
        for c in range(layout.n_coils):
            yield coil_kspace(c, sigma, rng)

    out_dir = args.out_dir
    (out_dir / "sim_pfile.7").mkdir(parents=True, exist_ok=True)
    dest = out_dir / "sim_pfile.7" / "P00000.7"
    written = write_pfile(template, dest, coils())
    print(f"# wrote {dest} ({written.n_coils} coils, "
          f"size matches: {written.size_matches}, clipped {written.clipped})",
          file=sys.stderr)

    if args.regions:
        write_region_files(out_dir, args.scan_id, nx=9)
    return 0


def write_region_files(out_dir: Path, scan_id: str, *, nx: int = 9) -> list[Path]:
    """The centred all / 7x7 / 5x5 / 3x3 percentages files the regional fits read.

    ⚠️ The blocks are centred on the analysed grid's own centre, which for the
    9x9 grid is **mask_value 42, not 41** — matching the convention the shipped
    ``middle3x3`` file already used.
    """
    n = nx * nx
    centre = n // 2 + 2 if nx == 9 else n // 2 + 1   # 42 on the 9x9, per above
    row0, col0 = (centre - 1) // nx, (centre - 1) % nx
    written = []
    for token, half in (("all", None), ("middle7x7", 3), ("middle5x5", 2), ("middle3x3", 1)):
        if half is None:
            inside = set(range(1, n + 1))
        else:
            inside = {(row0 + dr) * nx + (col0 + dc) + 1
                      for dr in range(-half, half + 1)
                      for dc in range(-half, half + 1)}
            assert len(inside) == (2 * half + 1) ** 2
        path = out_dir / f"{scan_id}_percentages_{token}.txt"
        lines = ["mask_value tissue%"]
        lines += [f"{mv} {1.0 if mv in inside else 0.0:.6f}" for mv in range(1, n + 1)]
        path.write_text("\n".join(lines) + "\n")
        written.append(path)
    return written


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
