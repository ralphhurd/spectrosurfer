"""Multi-coil phantom: real array sensitivities and noise covariance, in memory.

The single-coil calibration phantom (``sim/calibration.py``) cannot test the
recon's coil stage -- per-coil ECC, prewhitening, the Roemer weights -- and the
real data say that stage matters: switching per-coil ECC off raises regional
S/N 10-100 % and moves Glu/Gln/MYO (``docs/overdiscrete.md``, coil grid), and
ECC at 64 with per-coil ECC off reproduces Glu/Gln far worse on test-retest.

This builds the same phantom per channel and runs it through the REAL recon
(:func:`mrsi_pipeline.recon.recon.reconstruct_coils`), so nothing about the
coil stage is reimplemented:

* **Sensitivities** from a template study's residual water (see
  :func:`water_sensitivity` for why not NAA), normalised to unit root-sum-of-squares so the template's own NAA distribution
  drops out, interpolated onto the object's fine grid and applied there -- each
  coil weights the field inside an acquired voxel differently, which is the only
  way per-coil phase evolution can differ between channels.
* **Noise** coloured by the template's measured inter-channel covariance Ψ
  (Cholesky), drawn per phase encode as the single-coil phantom draws it.
* **The eddy transient and B0 field** are field effects, common to every coil.

⚠️ The template's sensitivities and Ψ are derived from a subject scan. The
cache written by :func:`coil_model` is subject-derived data; keep it out of git.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Template voxels whose RSS sensitivity is below this fraction of the maximum
#: carry too little NAA for a sensitivity estimate; they take the nearest good
#: voxel's value. The phantom's object is confined to the PRESS box, so what
#: they get barely matters.
SENSITIVITY_FLOOR = 0.25


@dataclass
class CoilModel:
    """What the simulation borrows from a real array."""

    #: (n_coils, nx, ny) complex, unit RSS, common phase removed. Acquired grid.
    sensitivity: np.ndarray
    #: (n_coils, n_coils) noise covariance, scaled to unit mean diagonal.
    psi: np.ndarray
    source: str = ""

    @property
    def n_coils(self) -> int:
        return self.sensitivity.shape[0]

    @property
    def chol(self) -> np.ndarray:
        return np.linalg.cholesky(self.psi)

    def fine(self, factor: int) -> np.ndarray:
        """Sensitivities on the object's ``factor``x grid (cubic, voxel-centred)."""
        if factor == 1:
            return self.sensitivity
        from scipy.ndimage import zoom

        def up(a):
            return zoom(a, factor, order=3, mode="nearest", grid_mode=True)
        return np.stack([up(s.real) + 1j * up(s.imag) for s in self.sensitivity])


def normalise_sensitivity(raw: np.ndarray, floor: float = SENSITIVITY_FLOOR) -> np.ndarray:
    """Unit-RSS, common-phase-free sensitivities, nearest-filled where too weak."""
    from scipy.ndimage import distance_transform_edt

    rss = np.sqrt((np.abs(raw) ** 2).sum(axis=0))
    good = rss > floor * rss.max()
    # The phase common to every channel is the template voxel's own (its B0,
    # its zero-order phase), not the array's. Reference to the channel sum.
    common = raw.sum(axis=0)
    s = raw * np.exp(-1j * np.angle(common))[None] / np.where(rss > 0, rss, 1.0)[None]
    _, (ix, iy) = distance_transform_edt(~good, return_indices=True)
    return s[:, ix, iy]


#: FID points averaged for the water sensitivity: past the first two (the
#: filter transient) and before the water has decayed.
WATER_POINTS = (2, 40)


def water_sensitivity(template: Path) -> np.ndarray:
    """Per-coil complex sensitivity (n_coils, nx, ny) from the early residual water.

    🔑 Not the NAA peak (``sim_pfile.channel_profiles``): one coil's NAA in one
    acquired voxel is too noisy on testcsi53 -- neighbouring voxels' phases
    jumped by ~1.5 rad, which no receive coil does. The water is ~27x stronger
    and gives maps that vary smoothly across the box. Its B0 and eddy phase are
    common to every coil and :func:`normalise_sensitivity` removes them.
    """
    from ..recon.pfile_data import iter_coil_kspace, read_layout
    from ..recon.spatial import kspace_to_image

    lo, hi = WATER_POINTS
    layout = read_layout(template)
    return np.array([kspace_to_image(k)[:, :, lo:hi].mean(axis=-1)
                     for _, k in iter_coil_kspace(template, layout)])


def coil_model(template: Path, *, cache: Path | None = None) -> CoilModel:
    """Sensitivities and Ψ from ``template`` (a P-file), cached as .npz."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        return CoilModel(z["sensitivity"], z["psi"], str(z["source"]))
    from ..recon.recon import reconstruct

    raw = water_sensitivity(Path(template))
    psi = reconstruct(template, fermi=False, prewhiten=True).noise_stats.covariance
    psi = psi / np.real(np.trace(psi)) * psi.shape[0]
    model = CoilModel(normalise_sensitivity(raw), psi, str(template))
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, sensitivity=model.sensitivity, psi=model.psi,
                 source=np.array(model.source))
    return model


#: Per-coil frequency disagreement beyond sensitivity weighting (Hz, coil-voxel
#: SD). Measured 2026-10-10 on testcsi26_8/28_8/35_8/39_8: each coil's water
#: frequency against the combined, fitted over 2-40 ms, spreads 0.18-0.32 Hz,
#: against 0.12-0.17 Hz in the noisy simulation without such a term (0.06 Hz
#: noiseless). The excess is at most ~0.1-0.25 Hz; this is the upper value.
COIL_FREQ_SD_HZ = 0.25


def coil_offsets(n_coils: int, grid: tuple[int, int], fov_mm, matrix, *,
                 sd_hz: float = COIL_FREQ_SD_HZ, seed: int = 0) -> np.ndarray:
    """Per-coil frequency maps (n_coils, *grid), Hz: half channel-level, half smooth.

    A constant per channel (SD ``sd_hz / sqrt 2``) plus a smooth spatial field
    per channel (12 mm correlation, acquired-voxel SD ``sd_hz / sqrt 2``).
    """
    from .phantom import smooth_field

    rng = np.random.default_rng((seed, 31))
    part = sd_hz / np.sqrt(2.0)
    return np.stack([rng.normal(0.0, part) + smooth_field(
        grid, fov_mm, between_voxel_sd_hz=part, acquired=matrix, seed=seed * 1000 + c)
        for c in range(n_coils)])


def coil_noise(shape: tuple[int, int, int, int], chol: np.ndarray, sigma: float,
               seed: int) -> np.ndarray:
    """Coloured complex noise ``(n_coils, nx, ny, t)``, one seed per phase encode.

    White draws (real and imaginary SD ``sigma``, as ``_phase_encode_noise``)
    mixed across channels by ``chol``, so the covariance is ``2σ² Ψ``.
    """
    n, nx, ny, nt = shape
    out = np.empty(shape, dtype=np.complex128)
    for kx in range(nx):
        for ky in range(ny):
            rng = np.random.default_rng((seed, kx, ky))
            w = rng.normal(0.0, sigma, (n, nt)) + 1j * rng.normal(0.0, sigma, (n, nt))
            out[:, kx, ky] = chol @ w
    return out


#: Seed tags, so the CSF, deep-tissue and global jitters are independent draws.
JITTER_TAGS = {"csf": 7_919, "deep": 104_729, "global": 1_299_709}

#: Measured shot-to-shot residual-water phase in the existing sLASER SVS
#: (scripts/csf_null/svs_shot_phase.py, 172 voxels, 2026-10-12): cortical
#: ACC/PCC/DLPFC 4.2 deg median, thalamus/insula 5.7 deg (p = 1e-4), thermal
#: noise < 0.1 deg. Not related to voxel CSF fraction (rho -0.07): it follows
#: REGIONAL TISSUE motion (Greitz 1992), so the cortical value is the global
#: part and the deep excess sqrt(5.7^2 - 4.2^2) the moving compartment's.
GLOBAL_JITTER_RAD = np.radians(4.2)
DEEP_JITTER_RAD = np.radians(np.sqrt(5.7 ** 2 - 4.2 ** 2))


def encode_jitter(matrix: tuple[int, int], sd_rad: float, seed: int,
                  tag: str = "csf") -> np.ndarray:
    """Per-phase-encode random phase (radians): motion between excitations.

    The same for every coil and every time point of an encode -- the object
    moved between excitations, not during the readout. ``tag`` makes the CSF,
    deep-tissue and global jitters independent.
    """
    if not sd_rad:
        return np.zeros(matrix)
    return np.random.default_rng((seed, JITTER_TAGS[tag])).normal(0.0, sd_rad, matrix)


def coil_source(kspace: np.ndarray, *, noise: np.ndarray | None = None,
                pool: np.ndarray | None = None, pool_phase: np.ndarray | None = None,
                moving: np.ndarray | None = None, moving_phase: np.ndarray | None = None,
                global_phase: np.ndarray | None = None):
    """A re-iterable ``(coil, kspace)`` source for ``reconstruct_coils``.

    ``kspace`` (n_coils, nx, ny, t) is the noiseless (static) object. ``pool``
    (the CSF water) and ``moving`` (the moving tissue compartment) have the same
    shape, and each has its encodes rotated by its own phase (nx, ny).
    ``global_phase`` rotates every compartment (the whole head, or a global B0
    fluctuation). ``noise`` is added last.
    """
    def rot(phase):
        return None if phase is None else np.exp(1j * phase)[:, :, None]
    r_pool, r_move, r_glob = rot(pool_phase), rot(moving_phase), rot(global_phase)

    def source():
        for c in range(kspace.shape[0]):
            k = kspace[c]
            if pool is not None:
                k = k + (pool[c] if r_pool is None else pool[c] * r_pool)
            if moving is not None:
                k = k + (moving[c] if r_move is None else moving[c] * r_move)
            if r_glob is not None:
                k = k * r_glob
            if noise is not None:
                k = k + noise[c]
            yield c, k
    return source


# --- stage B: a CSF water pool ------------------------------------------------

#: Residual water per unit CSF fraction, relative to tissue water per unit tissue
#: fraction, and what the CSF-null train does to each. Measured on troy 9/18 (the
#: final CSF-null VAPOR train; scripts/csf_null/residual_dose.py), the fit
#: water = a·tissue + b·CSF over the pre-ECC residual, gain-corrected by the
#: session's NAA ratio (1.09): default b/a = 0.34; CSF-null keeps tissue x1.23
#: and CSF x0.53, so b/a 0.34 -> 0.15. Measured doses rather than modelled tip
#: angles: the scanner's realised train is what the troy linewidths reflect.
SUPPRESSION = {
    "default": dict(tissue=1.0, csf_share=0.34),
    "csf_null": dict(tissue=1.23, csf_share=0.34 * 0.53 / 1.23),
}


def csf_map(percentages: Path, *, size: int = 32, factor: int = 4,
            matrix: tuple[int, int] = (16, 16), smooth: float = 1.0) -> np.ndarray:
    """A study's CSF fraction (``*_percentages_csf.txt``) on the object's fine grid.

    The file lists the analysed grid by ``mask_value`` (columns inner), centred
    on the zero-filled isocentre ``size // 2``. Zero-filled cell ``j`` is centred
    on fine index ``2j + 1.5`` for a 4x object (acquired voxel ``i`` sits on
    zero-filled ``2i`` and spans fine ``4i .. 4i+3``), so each cell fills fine
    ``2j+1 .. 2j+2``. Outside the analysed grid the nearest value is used, then a
    light Gaussian (``smooth`` fine voxels) removes the cell edges.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    values = np.loadtxt(percentages, skiprows=1)
    n = int(round(np.sqrt(len(values))))
    if n * n != len(values):
        raise ValueError(f"{percentages}: {len(values)} rows is not a square grid")
    cells = np.zeros(n * n)
    cells[values[:, 0].astype(int) - 1] = values[:, 1]
    cells = np.clip(cells.reshape(n, n), 0.0, 1.0)
    if size // matrix[0] * factor != 2 * factor or factor % 2:
        raise ValueError("csf_map assumes a 2x zero-fill and an even object factor")
    grid = (matrix[0] * factor, matrix[1] * factor)
    half = factor // 2
    fine = np.full(grid, np.nan)
    j0 = size // 2 - n // 2
    for r in range(n):
        for c in range(n):
            fr, fc = half * (j0 + r) + half // 2, half * (j0 + c) + half // 2
            fine[fr:fr + half, fc:fc + half] = cells[r, c]
    _, (ix, iy) = distance_transform_edt(np.isnan(fine), return_indices=True)
    fine = fine[ix, iy]
    return np.clip(gaussian_filter(fine, smooth, mode="nearest"), 0.0, 1.0) if smooth else fine


def csf_pool_kspace(csf: np.ndarray, *, water_amplitude: float, share: float,
                    matrix, fov_mm, box_mm, points, dwell, gaussian_hz,
                    eddy_phase, b0_offsets, coil_sensitivity, factor) -> np.ndarray:
    """The CSF water pool, per coil: same selection, field and coils as the tissue.

    Narrow (CSF T2) and slightly off the tissue line, as ``svs_voxel`` models it.
    """
    from .phantom import object_to_kspace, water_fid
    from .selection import selection_profile
    from .svs_voxel import CSF_WATER_OFFSET_HZ, CSF_WATER_T2_HZ

    grid = (matrix[0] * factor, matrix[1] * factor)
    flat = selection_profile(grid, fov_mm, box_mm)
    fid = water_fid(points, dwell, amplitude=water_amplitude * share,
                    lorentzian_hz=CSF_WATER_T2_HZ, gaussian_hz=gaussian_hz,
                    offset_hz=CSF_WATER_OFFSET_HZ)
    image = (flat * csf)[:, :, None] * fid[None, None, :]
    return object_to_kspace(image, matrix=matrix, factor=factor, points=points, dwell=dwell,
                            eddy_phase=eddy_phase, b0_offsets=b0_offsets,
                            coil_sensitivity=coil_sensitivity)
