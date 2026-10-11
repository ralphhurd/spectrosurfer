"""Overdiscrete B0-corrected reconstruction (Kirchner, Fillmer & Henning, MRM 2017).

An alternative to Fermi + post-zero-fill ECC for the step after coil
combination:

1. **Fine grid.** Zero-fill the combined acquired-grid image to ``factor`` x
   finer than acquired (16 -> 64 at the default factor 4: 2.5 mm at 160 mm FOV).
   For one channel of uniform sensitivity this *is* the paper's intermediate
   image F' (their Discussion); the multichannel F' with coil sensitivities is
   a later step.
2. **Align.** Demodulate every fine sub-voxel by its own B0 offset,
   ``h * exp(-i 2 pi df0 t)``. sLASER is an echo acquisition, so the paper's
   ``TE*`` term for FID sequences is not needed. ``df0`` comes from each fine
   sub-voxel's residual water (default; no extra scan) or from the study's HOS
   field map, sampled on the fine grid.
3. **Target SRF.** Combine fine sub-voxels into the 32 x 32 analysis grid with a
   Gaussian target spatial response function (separable weights), so the
   output keeps the pipeline's grid, labels and isocentre.

🔑 **With df0 = 0 this is exactly a Gaussian k-space filter.** The whole
difference from a conventional filtered reconstruction is that the frequency
alignment sits *between* the interpolation and the spatial averaging. That is
also why the method's SNR gain is mostly **noise decorrelation**. Sub-voxels
shifted by different frequencies stop sharing noise and then partly cancel when
averaged. The calibration study (``docs/calibration-study.md``) found that kind
of decorrelation correlates spectral points and makes LCModel understate %SD,
so this path must be judged by the calibration harness, not by its %SD.

⚠️ The output is the analysis grid (``geometry.zerofill`` = 32). The fine grid is
internal. Every sub-voxel position, label and tissue fraction downstream is
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spatial import zerofill_image

#: Fine grid relative to the ACQUIRED matrix. 4 puts the fine grid exactly on the
#: 32-grid (every second fine cell is an output centre) for 16x16 acquisitions;
#: the paper used 5.
DEFAULT_FACTOR = 4

#: Default overall PSF FWHM, in acquired voxels: the Fermi 75/40 default's
#: (fermi.py). Matching it means a comparison isolates the method rather than a
#: resolution change.
DEFAULT_PSF_FWHM_VOXELS = None   # None = match Fermi 75/40, computed

#: Water amplitude (x max) a sub-voxel needs to take part in the map's sign/offset
#: fit. Far above the 2 % ECC floor on purpose: outside the excitation box the
#: "water" is the box's own signal leaked through the PSF, not the local field,
#: and on testcsi39_8 those cells flipped the fitted sign.
MAP_FIT_FLOOR = 0.25

#: FID points the water frequency is measured over (the water is early).
FIELD_POINTS = 1024

#: Light smoothing of a water-derived field, in fine sub-voxels (the field is
#: physically smooth; per-sub-voxel estimates carry noise).
WATER_FIELD_SMOOTH = 1.0


@dataclass(frozen=True)
class OverdiscreteSettings:
    """Settings for :func:`overdiscrete_volume`."""

    factor: int = DEFAULT_FACTOR
    #: Target-SRF Gaussian FWHM in mm. None = match the Fermi 75/40 PSF.
    srf_fwhm_mm: float | None = None
    #: "water" (residual water, default), "map" (supplied field map, sign and
    #: offset fitted against the water), "given" (a supplied field used as is,
    #: e.g. a simulation's true field), "ecc" (NOT a frequency: the full
    #: time-dependent water phase removed per fine sub-voxel by brick ECC -- the
    #: "zero-fill to 64 then ECC" comparison), or "none" (the null: a
    #: Gaussian-filtered recon with no alignment).
    b0_source: str = "water"
    #: ECC reference for the ``"ecc"`` source's fine-grid ECC ("brick", "smooth"
    #: or "taper"). The recon CLI's ``--od-ecc-reference`` also uses it for the
    #: output ECC. Brick keeps every earlier result reproducible; RH wants a
    #: default without it (its brick-wall low-pass puts a phase discontinuity,
    #: and sidebands, at the cutoff).
    ecc_reference: str = "brick"
    #: Spatial polynomial degree when ``ecc_reference`` is "poly"/"poly_eddy".
    ecc_poly_order: int = 4


# --- the target SRF -------------------------------------------------------------


def psf_fwhm(window: np.ndarray, *, oversample: int = 512) -> float:
    """FWHM (acquired voxels) of the 1-D PSF of a k-space window.

    ``window`` is the weight at each acquired k sample, DC at ``n // 2``. The PSF
    is the window's Fourier sum, so Fermi and Gaussian SRFs are measured the
    same way.
    """
    n = len(window)
    k = np.arange(n) - n // 2
    x = np.linspace(-n / 2, n / 2, n * oversample, endpoint=False)
    psf = np.abs(np.exp(2j * np.pi * np.outer(x, k) / n) @ window)
    psf /= psf.max()
    above = x[psf >= 0.5]
    return float(above.max() - above.min() + n / (n * oversample))


def gaussian_window(n: int, fwhm_voxels: float) -> np.ndarray:
    """k-space weights of a Gaussian SRF of image FWHM ``fwhm_voxels``."""
    sigma = fwhm_voxels / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    nu = (np.arange(n) - n // 2) / n                 # cycles per acquired voxel
    return np.exp(-2.0 * np.pi ** 2 * sigma ** 2 * nu ** 2)


def srf_fwhm_for_psf(n: int, target_psf_fwhm: float) -> float:
    """Gaussian SRF FWHM (acquired voxels) whose overall PSF has this FWHM.

    The overall PSF is the acquired sampling (a Dirichlet kernel) convolved with
    the Gaussian, so the SRF's own width is smaller than the target.
    """
    lo, hi = 1e-3, 4.0 * target_psf_fwhm
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if psf_fwhm(gaussian_window(n, mid)) < target_psf_fwhm:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fermi_psf_fwhm(n: int) -> float:
    """PSF FWHM (acquired voxels) of the default Fermi 75/40, the match target."""
    from .fermi import (DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT, fermi_axis,
                        sage_parameters)
    cutoff, kt = sage_parameters(DEFAULT_DIAMETER_PCT, DEFAULT_TRANSITION_PCT, n)
    return psf_fwhm(fermi_axis(n, cutoff=cutoff, kt=kt))


def srf_weights(n_fine: int, n_out: int, sigma_fine: float) -> np.ndarray:
    """Gaussian SRF weights, ``(n_out, n_fine)``, rows summing to 1.

    Output cell ``i`` is centred at fine index ``n_fine/2 + (i - n_out/2) *
    n_fine/n_out``, so both grids keep their isocentre at ``n/2``. Distances
    are periodic: the zero-filled image is periodic over the FOV, and periodic
    weights keep the df0 = 0 case an exact k-space filter.
    """
    centres = n_fine / 2 + (np.arange(n_out) - n_out / 2) * (n_fine / n_out)
    d = np.arange(n_fine)[None, :] - centres[:, None]
    d = (d + n_fine / 2) % n_fine - n_fine / 2
    w = np.exp(-0.5 * (d / sigma_fine) ** 2)
    return w / w.sum(axis=1, keepdims=True)


# --- the field --------------------------------------------------------------------


def water_field(fine: np.ndarray, sw: float, *, floor: float | None = None,
                smooth: float = WATER_FIELD_SMOOTH) -> np.ndarray:
    """Per fine sub-voxel residual-water frequency (Hz); see :func:`water_field_mask`."""
    return water_field_mask(fine, sw, floor=floor, smooth=smooth)[0]


def water_field_mask(fine: np.ndarray, sw: float, *, floor: float | None = None,
                     smooth: float = WATER_FIELD_SMOOTH) -> tuple[np.ndarray, np.ndarray]:
    """Per fine sub-voxel residual-water frequency (Hz), ``fine.shape[:2]``.

    Sub-voxels whose water amplitude is below ``floor`` x the maximum (no
    water: outside the excitation, or CSF-nulled) take the value of the
    nearest sub-voxel that has it. The field is then smoothed lightly, since it
    is physically smooth and each estimate carries noise.
    """
    from mrs_core.align import frame_frequencies
    from mrs_core.ecc import DEFAULT_LOWPASS_HZ, DEFAULT_WATER_FLOOR, water_reference
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    floor = DEFAULT_WATER_FLOOR if floor is None else floor
    nr, nc, nt = fine.shape
    # The water lives in the early FID; 1024 points also keep this affordable on
    # a 64 x 64 fine grid.
    flat = fine.reshape(-1, nt)[:, :min(nt, FIELD_POINTS)]
    t = np.arange(flat.shape[1]) / sw
    df = frame_frequencies(flat, sw, DEFAULT_LOWPASS_HZ)
    # 🔑 One refinement pass. The estimator's brick low-pass truncates an
    # off-centre Lorentzian asymmetrically and shrinks the estimate toward 0 by
    # ~7 % (measured on a synthetic field); re-measuring after demodulating by
    # the first estimate leaves only a small residual, whose bias is negligible.
    df = df + frame_frequencies(flat * np.exp(-2j * np.pi * df[:, None] * t[None, :]),
                                sw, DEFAULT_LOWPASS_HZ)
    df = df.reshape(nr, nc)
    amp = np.abs(water_reference(flat, sw, DEFAULT_LOWPASS_HZ)[:, :64]).mean(axis=1)
    good = (amp >= floor * amp.max()).reshape(nr, nc)
    if not good.any():
        return np.zeros((nr, nc)), good
    _, (ii, jj) = distance_transform_edt(~good, return_indices=True)
    df = df[ii, jj]
    return (gaussian_filter(df, smooth, mode="wrap") if smooth else df), good


def fit_map_sign_offset(map_hz: np.ndarray, water_hz: np.ndarray,
                        weights: np.ndarray | None = None) -> tuple[int, float]:
    """``(s, c)`` with ``water ~= s * map + c``, ``s`` in {+1, -1}.

    No sign convention for the GE HOS map is established in this code base, so
    it is measured against the data's own water rather than assumed. ``c`` is a
    weighted median offset (the map's zero need not be the carrier).
    """
    m, w = np.ravel(map_hz), np.ravel(water_hz)
    wt = np.ones_like(m) if weights is None else np.ravel(weights)
    ok = np.isfinite(m) & np.isfinite(w) & (wt > 0)
    best = None
    for s in (1, -1):
        r = w[ok] - s * m[ok]
        c = float(np.median(r))
        cost = float(np.median(np.abs(r - c)))
        if best is None or cost < best[2]:
            best = (s, c, cost)
    return best[0], best[1]


# --- the reconstruction ---------------------------------------------------------------


def align(fine: np.ndarray, df0: np.ndarray, sw: float) -> np.ndarray:
    """Demodulate each fine sub-voxel by its own frequency: ``h e^{-i2pi df0 t}``."""
    t = np.arange(fine.shape[-1]) / sw
    return fine * np.exp(-2j * np.pi * df0[..., None] * t[None, None, :])


def apply_srf(fine: np.ndarray, w_rows: np.ndarray, w_cols: np.ndarray) -> np.ndarray:
    """Separable target SRF: ``out[i, k] = sum_jl w_rows[i, j] w_cols[k, l] fine[j, l]``."""
    tmp = np.einsum("ij,jlt->ilt", w_rows, fine, optimize=True)
    return np.einsum("kl,ilt->ikt", w_cols, tmp, optimize=True)


@dataclass
class OverdiscreteResult:
    volume: np.ndarray            # (size, size, t) on the analysis grid
    df0: np.ndarray               # fine-grid field actually applied (Hz)
    srf_fwhm_mm: float
    psf_fwhm_voxels: float
    factor: int
    b0_source: str
    meta: dict


def overdiscrete_volume(combined: np.ndarray, sw: float, size: int, *,
                        fov_mm: float, settings: OverdiscreteSettings = OverdiscreteSettings(),
                        field_hz: np.ndarray | None = None) -> OverdiscreteResult:
    """Combined acquired-grid volume -> aligned, SRF-combined ``size x size`` volume.

    ``field_hz`` is required for ``b0_source="map"``: the field map resampled
    onto the fine grid, ``(n_fine, n_fine)`` in Hz (:func:`sample_field_map`).
    Its sign and offset are fitted here against the data's own water
    (:func:`fit_map_sign_offset`), on the sub-voxels that have water, and
    recorded in ``meta``.
    """
    n = combined.shape[0]
    if combined.shape[1] != n:
        raise ValueError(f"square acquired matrix expected, got {combined.shape[:2]}")
    n_fine = settings.factor * n
    fine = zerofill_image(combined, n_fine)
    extra: dict = {}

    if settings.b0_source == "ecc":
        # Full water-phase removal on every fine sub-voxel instead of a single,
        # smoothed frequency: removes each one's eddy transient too, but stamps
        # an independent, noisy, time-varying phase on each (recon-plan §2.4).
        from .ecc import ECCSettings, apply_ecc
        fine = apply_ecc(fine, sw, ECCSettings(extrapolation="linear",
                                               reference=settings.ecc_reference,
                                               poly_order=settings.ecc_poly_order))
        df0 = np.zeros(fine.shape[:2])
    elif settings.b0_source == "none":
        df0 = np.zeros(fine.shape[:2])
    elif settings.b0_source == "water":
        df0 = water_field(fine, sw)
    elif settings.b0_source == "given":
        if field_hz is None or field_hz.shape != fine.shape[:2]:
            raise ValueError(f"b0_source='given' needs a {fine.shape[:2]} field in Hz")
        df0 = np.asarray(field_hz, float)
    elif settings.b0_source == "map":
        if field_hz is None or field_hz.shape != fine.shape[:2]:
            raise ValueError(f"b0_source='map' needs a {fine.shape[:2]} field in Hz")
        water, _ = water_field_mask(fine, sw)
        _, strong = water_field_mask(fine, sw, floor=MAP_FIT_FLOOR, smooth=0)
        raw = np.asarray(field_hz, float)
        ok = strong & np.isfinite(raw)
        sign, offset = fit_map_sign_offset(raw[ok], water[ok])
        df0 = np.where(np.isfinite(raw), sign * raw + offset, water)
        extra.update(map_sign=sign, map_offset_hz=round(offset, 3),
                     map_vs_water_sd_hz=round(float(np.std(df0[ok] - water[ok])), 3),
                     map_vs_water_corr=round(float(np.corrcoef(raw[ok], water[ok])[0, 1]), 3),
                     map_fit_cells=int(ok.sum()))
    else:
        raise ValueError(f"unknown b0_source {settings.b0_source!r}")
    if settings.b0_source not in ("none", "ecc"):
        fine = align(fine, df0, sw)

    voxel_mm = fov_mm / n
    if settings.srf_fwhm_mm is None:
        srf_vox = srf_fwhm_for_psf(n, fermi_psf_fwhm(n))
    else:
        srf_vox = settings.srf_fwhm_mm / voxel_mm
    sigma_fine = srf_vox * settings.factor / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    w = srf_weights(n_fine, size, sigma_fine)
    # zerofill_image's inverse FFT scales as 1/n_fine^2; rescale to the Fermi
    # path's 1/size^2 so amplitudes (and water-QC thresholds) mean the same.
    volume = apply_srf(fine, w, w) * (n_fine / size) ** 2
    return OverdiscreteResult(
        volume=volume, df0=df0, srf_fwhm_mm=srf_vox * voxel_mm,
        psf_fwhm_voxels=psf_fwhm(gaussian_window(n, srf_vox)),
        factor=settings.factor, b0_source=settings.b0_source,
        meta=dict(df0_sd_hz=float(np.std(df0)), n_fine=n_fine, **extra))


def sample_field_map(geometry, field, n_fine: int, *, magnitude=None,
                     mag_thr: float | None = None) -> np.ndarray:
    """The field map (Hz) averaged over each fine sub-voxel's box, ``(n_fine, n_fine)``.

    Each fine cell is sampled through its in-plane extent and the full slab
    (``imaging.phase_stats._sample_box``), so the value is what that sub-voxel's
    excited volume sees. Cells with no map coverage (or below ``mag_thr`` in
    ``magnitude``) are NaN; the caller falls back to the water there. Indexed
    ``[row, col]`` like the recon volume: row = ``col_dir`` (iy), col =
    ``row_dir`` (ix).
    """
    from dataclasses import replace as _replace

    from ..imaging.phase_stats import _sample_box

    g = _replace(geometry, zerofill=n_fine)
    vx, vy = g.voxel_size
    out = np.full((n_fine, n_fine), np.nan)
    for iy in range(n_fine):
        for ix in range(n_fine):
            vals = _sample_box(field, g.cell_center(ix, iy), g.row_dir, g.col_dir, g.normal,
                               (vx, vy, g.slice_thickness), magnitude=magnitude,
                               mag_thr=mag_thr)
            if vals.size:
                out[iy, ix] = float(vals.mean())
    return out
