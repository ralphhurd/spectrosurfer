"""Build synthetic k-space from a ground truth and push it through the recon.

The chain, matching what the scanner and the pipeline actually do:

1. a **spectrum per metabolite** from the truth, at the requested linewidth;
2. each one placed in space by **its own selected volume**, so chemical shift
   displacement is present rather than assumed away (:mod:`.selection`);
3. the non-metabolite composite added, plus residual water if ECC is under test;
4. forward-transformed to **k-space on the acquired matrix**;
5. **noise per phase encode, each with its own seed** — where noise physically
   enters, so the recon's spatial correlation emerges instead of being imposed;
6. through :func:`~mrsi_pipeline.recon.recon.combine_coils` and
   :func:`~mrsi_pipeline.recon.recon.apply_spatial_path` — the **real** recon,
   not a copy of it.

Step 6 is the point of the whole module. A simulation that reimplemented Fermi,
the FFT conventions, ECC and the zero-fill would be measuring the
reimplementation; the bias study needs the code that processes real studies.
Feeding a single synthetic channel through ``combine_coils`` also runs
``phase_align`` exactly as on real data.

**Noise level is set once and held.** Every recon condition sees identical
k-space, so a difference between conditions is the processing and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..recon.ecc import ECCSettings
from ..recon.fermi import apply_fermi
from ..recon.recon import apply_spatial_path, combine_coils
from ..recon.spatial import image_to_acquired_kspace, kspace_to_image
from .lineshape import (METABOLITE_T2_HZ, gaussian_weights,
                        incremental_gaussian)
from .selection import metabolite_profiles
from .truth import GroundTruth

if TYPE_CHECKING:  # pragma: no cover
    from .basis import BasisSet

#: The resonance each metabolite is **localised** by — its dominant peak, since
#: that is what the selection pulse sees. Only used for chemical shift
#: displacement; a metabolite absent from this table simply does not move.
LOCALISATION_PPM = {
    "Ala": 1.47, "ASC": 3.73, "ASP": 2.65, "Cre": 3.03, "Crn": 3.04,
    "GABA": 3.01, "Glc": 3.43, "Gln": 2.44, "Glu": 2.35, "Gly": 3.55,
    "GPC": 3.21, "GSH": 2.93, "GSSG": 3.00, "Lac": 1.31, "MYO": 3.56,
    "NAA": 2.01, "NAAG": 2.04, "Pch": 3.21, "PCr": 3.03, "PE": 3.98,
    "SCY": 3.34, "Suc": 2.39, "Tau": 3.42,
}

#: Where residual water sits, and how wide. The ``.COORD`` stops at 0.1 ppm so
#: it carries none, and without water the eddy-current correction has nothing to
#: act on — a phantom missing it would show ECC as inert by construction.
WATER_PPM = 4.7
DEFAULT_WATER_FWHM_HZ = 12.0


@dataclass
class Phantom:
    """A simulated acquisition: k-space plus the truth that produced it."""

    kspace: np.ndarray                       # (nx, ny, points), complex
    truth: dict[str, float]                  # metabolite -> true amplitude
    dwell: float
    hzppm: float
    noise_sigma: float = 0.0
    meta: dict = field(default_factory=dict)

    def reconstruct(self, size: int, *, fermi: bool = True,
                    fermi_cutoff: float | None = None,
                    fermi_kt: float | None = None,
                    fermi_legacy: bool = False,
                    ecc: ECCSettings | None = None,
                    ecc_zf: ECCSettings | None = None) -> np.ndarray:
        """Run the **real** recon path. Returns the zero-filled volume.

        Every step is the pipeline's own function — ``apply_fermi``,
        ``kspace_to_image``, ``combine_coils``, ``apply_spatial_path``. Nothing
        here reimplements a transform, because a simulation that did would be
        measuring the reimplementation.
        """
        if (ecc is not None or ecc_zf is not None) and not self.meta.get(
                "water_amplitude"):
            # ECC derives its phase correction from residual water. With none in
            # the phantom it is estimating from nothing, and the result is not
            # subtly wrong but nonsense — measured NAA/tCr 1.12 -> 4.96 and
            # Glu/tCr 0.80 -> 59.3. Refuse rather than return that.
            raise ValueError(
                "this phantom has no residual water, so ECC has nothing to "
                "estimate its correction from; rebuild with water_amplitude > 0 "
                "(the .COORD stops at 0.1 ppm and carries no water)"
            )
        kspace = self.kspace
        if fermi:
            kspace = apply_fermi(kspace, cutoff=fermi_cutoff, legacy=fermi_legacy,
                                 **({} if fermi_kt is None else {"kt": fermi_kt}))
        image = kspace_to_image(kspace)
        combined = combine_coils(iter([image]), what="phantom")
        return apply_spatial_path(combined, 1.0 / self.dwell, size,
                                  ecc=ecc, ecc_zf=ecc_zf)


#: Width of the raised-cosine roll-off applied at each end of the fitted range
#: before the spectrum is transformed, in ppm.
#:
#: The ``.COORD`` stops at the fit limits, where the curve is still at the
#: baseline level — **13 % of the peak on the low-field edge here**, not zero.
#: Simply zeroing beyond it is a step of that size, and because the Hilbert
#: transform is non-local the resulting dispersion is wrong *everywhere*, not
#: only near the edge. Measured cost of leaving it in: Glu +5.4 %, Glu+Gln
#: +11.2 %, Gln +42.6 % in a noiseless fit that should have returned the truth
#: exactly. Metabolite signal at those edges is only 1.8 % and 0.8 % of peak, so
#: the taper costs almost nothing where it is applied.
DEFAULT_TAPER_PPM = 0.0


def _taper(values: np.ndarray, ppm: np.ndarray, width_ppm: float) -> np.ndarray:
    """Raised-cosine roll-off to zero at both ends of the ppm range."""
    if width_ppm <= 0:
        return values
    lo, hi = min(ppm[0], ppm[-1]), max(ppm[0], ppm[-1])
    window = np.ones_like(values, dtype=float)
    rising = (ppm - lo) / width_ppm
    falling = (hi - ppm) / width_ppm
    for ramp in (rising, falling):
        edge = ramp < 1.0
        window[edge] *= 0.5 * (1.0 - np.cos(np.pi * np.clip(ramp[edge], 0.0, 1.0)))
    return values * window


def _analytic_fid(spectrum_real: np.ndarray, ppm: np.ndarray, *, points: int,
                  dwell: float, hzppm: float,
                  taper_ppm: float = DEFAULT_TAPER_PPM) -> np.ndarray:
    """A real absorption spectrum on a ppm axis -> a complex FID on the data grid.

    The ``.COORD`` curves are the **real, absorption-mode** line. Its dispersion
    partner is the Hilbert transform of it — Kramers-Kronig — and making the
    spectrum analytic in frequency is exactly the statement that the FID is
    one-sided in time, i.e. a physical FID starting at t=0. Inverse-transforming
    the bare real curve instead gives a two-sided signal: half the energy lands
    at negative time, which is not something an acquisition can produce.

    The curves cover only the fitted range, so they are interpolated into a
    full-bandwidth spectrum and left empty elsewhere. That is where the water
    goes, added separately.
    """
    tapered = _taper(np.asarray(spectrum_real, dtype=float), ppm, taper_ppm)
    freqs = np.fft.fftshift(np.fft.fftfreq(points, dwell))
    offset_hz = (WATER_PPM - ppm) * hzppm          # ppm axis -> offset from carrier
    order = np.argsort(offset_hz)
    resampled = np.interp(freqs, offset_hz[order], tapered[order],
                          left=0.0, right=0.0)

    # Build the analytic signal in *our* transform convention rather than
    # borrowing one: after ``ifft`` index 0 is t=0, 1..N/2-1 are positive times
    # and N/2.. are negative. Zeroing the negative half and doubling the
    # positive one is the analytic construction, and it is what makes the FID
    # causal. scipy's ``hilbert`` assumes the opposite sign and puts 99.8 % of
    # the energy at negative time here — verified, not guessed.
    fid = np.fft.ifft(np.fft.ifftshift(resampled))
    fid[1:points // 2] *= 2.0
    fid[points // 2:] = 0.0
    return fid


def truth_fids(
    truth: GroundTruth,
    *,
    points: int,
    dwell: float,
    hzppm: float,
    scale: dict[str, float] | None = None,
    target_ppm: float | None = None,
    taper_ppm: float = DEFAULT_TAPER_PPM,
    basis: "BasisSet | None" = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-metabolite FIDs and the composite FID, on the acquisition grid.

    ``target_ppm`` applies extra apodisation to reach that total Voigt width.
    It can only **broaden**: the curves already carry the study's own linewidth,
    so a target below it is refused rather than silently ignored.

    **The Gaussian goes on the composite too, the Lorentzian does not.** RH:
    *"MMs and Lips are chemical shift dispersions and T2. T2\\* is the constant
    between metabolites and MMs and Lips."* The swept Gaussian stands for T2\\*
    — a property of the shim, common to everything in the voxel — so broadening
    the metabolites while leaving the non-metabolite background at the study's
    width would simulate a condition no scanner can produce. The 1.25 Hz
    Lorentzian is metabolite T2 and stays metabolite-only; the composite's own
    intrinsic width is already in the curve it came from.

    ``basis`` switches the metabolites to the basis set's own lineshapes instead
    of the ``.COORD``'s. See :func:`basis_metabolite_fids` — it is the only way
    to reach the narrow arm, since the ``.COORD`` curves carry the study's own
    linewidth and apodisation cannot take it back off.
    """
    scale = scale or {}
    composite = _analytic_fid(truth.composite, truth.ppm, points=points,
                              dwell=dwell, hzppm=hzppm, taper_ppm=taper_ppm)

    if basis is not None:
        return basis_metabolite_fids(
            basis, truth, points=points, dwell=dwell, hzppm=hzppm,
            scale=scale, target_ppm=target_ppm), composite

    per_metabolite: dict[str, np.ndarray] = {}
    for name, amplitude in truth.amplitudes.items():
        factor = scale.get(name, 1.0)
        curve = factor * amplitude * truth.unit_curves[name]
        per_metabolite[name] = _analytic_fid(curve, truth.ppm, points=points,
                                             dwell=dwell, hzppm=hzppm,
                                             taper_ppm=taper_ppm)

    if target_ppm is not None:
        gaussian_hz = incremental_gaussian(truth.linewidth_ppm(), target_ppm,
                                           hzppm=hzppm,
                                           lorentzian_hz=METABOLITE_T2_HZ)
        # One weighting, applied to everything: T2* is a property of the voxel,
        # not of what is in it.
        weights = gaussian_weights(points, dwell, gaussian_hz=gaussian_hz)
        for name in per_metabolite:
            per_metabolite[name] = per_metabolite[name] * weights
        composite = composite * weights
    return per_metabolite, composite


def basis_metabolite_fids(
    basis: "BasisSet",
    truth: GroundTruth,
    *,
    points: int,
    dwell: float,
    hzppm: float,
    scale: dict[str, float] | None = None,
    target_ppm: float | None = None,
) -> dict[str, np.ndarray]:
    r"""Metabolite FIDs from the ``.basis``, at any linewidth down to the grid's.

    **The narrow arm of the sweep — AC/DC's target condition — needs this.** The
    ``.COORD`` curves carry the study's own linewidth (0.0565 ppm on the 9x9
    sum) and apodisation only broadens, so 0.02 and 0.03 ppm are unreachable
    from them. Selecting the sharpest sub-voxels does not get there either: it
    bottoms out near 0.036 ppm and costs the composition, since sharp voxels are
    a different part of the slab. The basis carries only its intrinsic
    lineshape, so the whole 0.02-0.09 range comes from **one** truth with the
    well-determined whole-grid composition.

    Amplitudes are the truth's own, and they come back: fitted at 0.02 ppm the
    input ratios return NAA -0.5 %, Glu +4.5 %, MYO -1.9 %, GPC -4.9 %. So the
    basis' ``CONC``/``TRAMP`` scaling is consistent with LCModel's reported
    concentrations and needs no per-metabolite calibration.

    **The composite is not narrowed with them**, because MM/Lip shapes exist
    only in the ``.COORD``. RH: their width is chemical-shift dispersion plus
    T2, with T2\* a shared increment on top — and measured off the ``.COORD``
    those components run 12.7-33.6 Hz, so removing a 6.53 Hz T2\* Gaussian
    would change them by only -2 % (at 30 Hz) to -5 % (at 20 Hz). A bounded
    approximation, and the only one in this route.
    """
    scale = scale or {}
    fids = basis.resample(dwell=dwell, points=points)
    missing = [m for m in truth.amplitudes if m not in fids]
    if missing:
        raise ValueError(
            f"the truth names metabolites absent from the basis: {missing}. "
            f"MM and Lip components are LCModel NSIMUL terms and are only ever "
            f"in the composite, never here."
        )

    weights = None
    if target_ppm is not None:
        floor = basis.linewidth_ppm(dwell=dwell, points=points, hzppm=hzppm)
        gaussian_hz = incremental_gaussian(floor, target_ppm, hzppm=hzppm,
                                           lorentzian_hz=METABOLITE_T2_HZ)
        weights = gaussian_weights(points, dwell, gaussian_hz=gaussian_hz)

    out: dict[str, np.ndarray] = {}
    for name, amplitude in truth.amplitudes.items():
        fid = scale.get(name, 1.0) * amplitude * fids[name]
        out[name] = fid if weights is None else fid * weights
    return out


def water_fid(points: int, dwell: float, *, amplitude: float,
              fwhm_hz: float = DEFAULT_WATER_FWHM_HZ,
              offset_hz: float = 0.0) -> np.ndarray:
    """Residual water at the carrier, so ECC has something to correct."""
    t = np.arange(points) * dwell
    return amplitude * np.exp(2j * np.pi * offset_hz * t
                              - np.pi * fwhm_hz * t)


def build_phantom(
    truth: GroundTruth,
    *,
    matrix: tuple[int, int],
    fov_mm: tuple[float, float],
    box_mm: tuple[float, float],
    points: int,
    dwell: float,
    hzppm: float,
    metabolite_ppm: dict[str, float],
    scale: dict[str, float] | None = None,
    target_ppm: float | None = None,
    noise_sigma: float = 0.0,
    seed: int = 0,
    water_amplitude: float = 0.0,
    displacement: bool = True,
    basis: "BasisSet | None" = None,
) -> Phantom:
    """Assemble one simulated acquisition.

    ``metabolite_ppm`` gives the resonance each metabolite is *localised* by —
    its dominant peak, since that is what the selection pulse sees. Anything
    absent gets no displacement.

    ``basis`` builds the metabolites from the basis set rather than the truth's
    ``.COORD`` curves, which is what the 0.02-0.03 ppm arm requires — see
    :func:`basis_metabolite_fids`.
    """
    fids, composite = truth_fids(truth, points=points, dwell=dwell, hzppm=hzppm,
                                 scale=scale, target_ppm=target_ppm,
                                 basis=basis)

    profiles = metabolite_profiles(
        {k: v for k, v in metabolite_ppm.items() if k in fids} if displacement
        else {}, matrix, fov_mm, box_mm, hzppm=hzppm)
    from .selection import selection_profile
    flat = selection_profile(matrix, fov_mm, box_mm)

    image = np.zeros((*matrix, points), dtype=np.complex128)
    for name, fid in fids.items():
        profile = profiles.get(name, flat)
        image += profile[:, :, None] * fid[None, None, :]
    # The composite and the water are not localised per metabolite: the MMs are
    # broad and their displacement is not resolvable, and water is at the
    # carrier so it does not move at all.
    image += flat[:, :, None] * composite[None, None, :]
    if water_amplitude:
        image += flat[:, :, None] * water_fid(points, dwell,
                                              amplitude=water_amplitude)[None, None, :]

    kspace = image_to_acquired_kspace(image)
    if noise_sigma:
        kspace = kspace + _phase_encode_noise(kspace.shape, noise_sigma, seed)

    return Phantom(
        kspace=kspace,
        truth=truth.scaled_amplitudes(scale),
        dwell=dwell, hzppm=hzppm, noise_sigma=noise_sigma,
        meta={"target_ppm": target_ppm, "seed": seed,
              "displacement": displacement, "water_amplitude": water_amplitude,
              # Which lineshape source produced the metabolites. A 0.02 ppm arm
              # can only be the basis route, and mixing the two within a sweep
              # would compare different constructions as if they were conditions.
              "metabolite_source": "basis" if basis is not None else "coord"},
    )


def _phase_encode_noise(shape: tuple[int, int, int], sigma: float,
                        seed: int) -> np.ndarray:
    """Complex noise, **one independent seed per phase encode**.

    RH's specification, and where noise physically enters. Drawing it in k-space
    rather than in the image lets the recon's own spatial correlation emerge —
    Fermi weighting and the zero-fill interpolation both shape it, and that
    shaping is exactly what §2.2 and `recon/neff.py` are about. Per-encode seeds
    make a given phantom reproducible encode by encode, so two conditions can be
    compared on identical noise.
    """
    nx, ny, nt = shape
    noise = np.empty(shape, dtype=np.complex128)
    for kx in range(nx):
        for ky in range(ny):
            rng = np.random.default_rng((seed, kx, ky))
            noise[kx, ky] = (rng.normal(0.0, sigma, nt)
                             + 1j * rng.normal(0.0, sigma, nt))
    return noise
