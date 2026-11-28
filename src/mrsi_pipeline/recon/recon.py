"""End-to-end recon: GE P-file to per-sub-voxel FIDs.

Chain, in the MATLAB's order::

    per coil:  read k-space -> Fermi -> spatial FFT -> phase-align, weight
    combined:  -> back to k-space -> quadrant zerofill -> inverse FFT
    output:    -> extract the analysed grid, in raster order

Coils are streamed. The combination accumulates, so memory stays at roughly one
channel's image volume no matter how many channels the file holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..grid.reconcile import GridSpec
from ..imaging.pfile import MRSIGeometry, read_mrsi_geometry
from .coil_null import NullSettings, null_early_component
from .combine import CoilAccumulator
from .ecc import ECCSettings, apply_ecc
from .fermi import apply_fermi
from .pfile_data import PfileLayout, iter_coil_kspace, read_layout
from .qc import WaterContainment, press_mask, water_band_energy, water_containment
from .prewhiten import (
    NoiseStats, covariance_from_samples, noise_samples, roemer_weights,
    sensitivity_map,
)
from .spatial import kspace_to_image, reorient_freq_dir, zerofill_image


@dataclass
class ReconResult:
    """Recon output plus the provenance needed to interpret it."""

    #: Full zero-filled volume, ``(size, size, points)``.
    volume: np.ndarray
    #: The same volume BEFORE post-zero-fill ECC, kept because ECC erases the
    #: residual water's phase and that phase is the only evidence of whether a
    #: sub-voxel's water was positive, inverted, or on its null. Identical
    #: object to ``volume`` when no post-ZF ECC ran.
    volume_pre_ecc: np.ndarray
    geometry: MRSIGeometry
    layout: PfileLayout
    fermi: bool
    fermi_legacy: bool
    ecc: ECCSettings | None = None
    ecc_zf: ECCSettings | None = None
    #: ECC applied per channel INSIDE the combine, the way SAGE does it.
    ecc_per_coil: ECCSettings | None = None
    #: The ppm<->Hz scale this recon used, from the P-file header.
    hzppm: float = 0.0
    noise_stats: NoiseStats | None = None
    water: WaterContainment | None = None
    #: "fermi" (default) or "kirchner" (recon/overdiscrete.py), and the latter's
    #: settings and diagnostics (SRF width, PSF, B0 source, field SD).
    spatial: str = "fermi"
    overdiscrete: dict | None = None
    #: The receive channels combined (0-based), when not every channel was
    #: (``reconstruct(exclude_coils=...)``); None means all of them.
    coils_used: list[int] | None = None
    #: What coil-space nulling did (``recon.coil_null``), when it ran.
    nulling: dict | None = None

    @property
    def zerofill(self) -> int:
        return self.volume.shape[0]

    def physical_grid(self) -> GridSpec:
        """Where the analysed sub-voxels actually sit in the volume.

        Centred on the acquisition's own isocenter (``center_index``, i.e.
        ``zerofill // 2`` = 16 for a 32x32 grid) and sized from the PRESS box.
        For the ACPC studies this is 12..20 in both axes.

        **This is not the CSV labelling** — see :meth:`label_grid`.
        """
        n_cols, n_rows = self.geometry.analyzed_shape()
        cx, cy = self.geometry.analysis_center
        return GridSpec(
            col_min=cx - n_cols // 2, col_max=cx + n_cols // 2,
            row_min=cy - n_rows // 2, row_max=cy + n_rows // 2,
        )

    def label_grid(self, center: int | None = None) -> GridSpec:
        """The Col/Row labels a study's CSV carries, which need not match physics.

        The 2026-07-24 recon-numbering change relabelled the isocenter 16 -> 17
        **without moving any voxel**, so `testcsi53`'s CSV reads 13..21 for the
        physical voxels at 12..20. Pass ``center`` to match the export being
        reproduced; it defaults to the physical grid, i.e. no relabelling.

        Conflating this with :meth:`physical_grid` shifts the analysed window by
        a voxel and yields entirely plausible numbers for the wrong anatomy —
        which is exactly what §3.5 warns about.
        """
        if center is None:
            return self.physical_grid()
        n_cols, n_rows = self.geometry.analyzed_shape()
        return GridSpec(
            col_min=center - n_cols // 2, col_max=center + n_cols // 2,
            row_min=center - n_rows // 2, row_max=center + n_rows // 2,
        )

    def voxel(self, col: int, row: int) -> np.ndarray:
        """One sub-voxel's FID by 1-based **physical** ``(col, row)``.

        **Row is the volume's first axis, column its second** — matching the
        MATLAB, which writes ``csi_3d_2x_fid(row, col, :)`` into a file named
        ``<col>_<row>.out``. Note that it *builds* k-space the other way round
        (``fid_4d(kx, …)`` puts kx first), so the transpose is real and lives in
        its output loop, not in ours.

        🔑 **The labels ARE the array indices.** ``center_index`` is
        ``zerofill // 2`` = 16, and a sub-voxel PRESS box at isocenter
        (``piglet_3t3_5_7_24/P58880.7``, 8x8, box 7.9x9.9 mm against 30 mm
        voxels) puts its point source at ``volume[16, 16]`` — the same cell
        ``cell_center(16, 16)`` places at ``geom.center``. So ``voxel(16, 16)``
        is the isocenter in both the geometry and the data.

        ⚠️ This read ``volume[row - 1, col - 1]`` until 2026-08-25, treating the
        labels as 1-based while ``cell_center`` treated them as 0-based. The two
        are COMPOSED — segmentation takes anatomy from ``cell_center`` and the
        spectra come from here — so every CSV row paired a voxel's anatomy with
        its NEIGHBOUR's spectrum, by one zero-filled voxel (5 mm on the ACPC
        studies). Each side was self-consistent, which is why nothing caught it.

        ⚠️ The MATLAB's ``*_16_16.out`` matches ``volume[15, 15]``, not this —
        **because MATLAB numbers 1-32** (RH), so its isocenter is 17,17. Its
        files are offset by one from these labels by construction; that is a
        naming difference, not a disagreement about which voxel is the centre.
        SAGE calls the same cell 16,16, which is the convention kept here.
        """
        return self.volume[row, col]

    def fids(self) -> np.ndarray:
        """Analysed sub-voxel FIDs as ``(n_voxels, points)``, raster order.

        Always drawn from :meth:`physical_grid`; columns vary fastest, which is
        the order :func:`mrsi_pipeline.lcmodel.study.fit_grid` expects and the
        same convention as ``mask_value``. Labelling is a separate concern —
        pass :meth:`label_grid` to ``fit_grid`` when the two differ.
        """
        return self._grid_fids(self.volume)

    def fids_pre_ecc(self) -> np.ndarray:
        """The same sub-voxels before post-ZF ECC, in the same order.

        Only the residual water's phase differs, and only that is wanted: it
        says whether each voxel's water was positive, inverted, or on its null.
        """
        return self._grid_fids(self.volume_pre_ecc)

    def _grid_fids(self, volume: np.ndarray) -> np.ndarray:
        grid = self.physical_grid()
        # Labels are array indices; see :meth:`voxel` for why this is not -1.
        return np.array([
            volume[row, col]
            for row in range(grid.row_min, grid.row_max + 1)
            for col in range(grid.col_min, grid.col_max + 1)
        ])



def _combine_prewhitened(coil_images, layout: PfileLayout, hzppm: float,
                         known: NoiseStats | None = None):
    """Roemer combination with the inter-channel noise covariance folded in.

    Two passes over the channels. The first collects what is small — the noise
    covariance and the per-voxel sensitivity — and the second streams the
    channels again applying a scalar weight per voxel. Peak memory therefore
    stays at one channel, as in the unwhitened path.
    """
    samples, images, shape, dtype = [], [], None, None
    for image in coil_images(record_water=True):
        if shape is None:
            shape, dtype = image.shape, image.dtype
        # Subsample the off-resonance band: 10^4 samples is ample for a 32x32
        # covariance and keeps this pass cheap.
        samples.append(noise_samples(image, layout.spectral_width, hzppm)[::37])
        images.append(image)
    if shape is None:
        raise ValueError("no coil data")

    # ``known``: a covariance measured elsewhere (the simulation's true Ψ, for
    # its noiseless reference, whose own noise band holds no noise).
    stats = known or covariance_from_samples(np.array(samples))
    # From a metabolite peak, NOT the first FID point: that is residual water,
    # whose phase does not match the metabolites' and wrecks the combination.
    sensitivity = sensitivity_map(np.array(images), layout.spectral_width, hzppm)
    # 🐛 FIXED 2026-10-09: unit root-sum-of-squares per voxel. The NAA-peak
    # estimate is coil x OBJECT, and the unit-gain Roemer form divides by
    # sᴴΨ⁻¹s, so without this every voxel came out with its own NAA peak at
    # exactly 1 (measured on testcsi53: all 49 in-box voxels 1.00; noise-only
    # voxels outside the box at "S/N" 9-10). Per-voxel S/N is scale-free and
    # was unaffected; regional sums weighted each voxel by 1/NAA, and absolute
    # scale was lost. Normalised, the output is object x RSS(coil), the scale
    # of the unwhitened combination. The 2026-08 "t=0 sensitivity fails"
    # result (prewhiten.py) is the same defect: it divided by residual water.
    rss = np.sqrt((np.abs(sensitivity) ** 2).sum(axis=0))
    sensitivity = sensitivity / np.where(rss > 0, rss, 1.0)[None]
    weights, norm = roemer_weights(sensitivity, stats)

    total = np.zeros(shape, dtype=dtype)
    for index, image in enumerate(images):
        total += (weights[index].conj()[:, :, None] * image).astype(dtype)
    # No further phase rotation. The Roemer estimate already carries the phase
    # of the sensitivity reference (the NAA peak), so the metabolites are
    # correctly aligned in the real spectrum. Rotating to make the *first point*
    # real — the unwhitened path's convention — would impose residual water's
    # phase instead and undo exactly that.
    return total / norm[:, :, None].astype(dtype), stats


def combine_coils(images, *, what: str = "input") -> np.ndarray:
    """Magnitude-squared weighted, phase-aligned sum over channels.

    Streams: one channel is added and discarded, so peak memory is one image
    volume however many channels there are.
    """
    accumulator: CoilAccumulator | None = None
    for image in images:
        if accumulator is None:
            accumulator = CoilAccumulator(shape=image.shape, dtype=image.dtype)
        accumulator.add(image)
    if accumulator is None:
        raise ValueError(f"{what}: no coil data")
    return accumulator.result()


def apply_spatial_path(
    combined: np.ndarray,
    spectral_width: float,
    size: int,
    *,
    ecc: ECCSettings | None = None,
    ecc_zf: ECCSettings | None = None,
) -> np.ndarray:
    """Combined acquired-grid volume -> zero-filled sub-voxel volume.

    Everything after coil combination, factored out so the §3.11 phantom can
    enter **this** code rather than a reimplementation of it. A simulation that
    reproduced the recon rather than running it would be measuring the
    reproduction.
    """
    if ecc is not None:
        # On the acquired grid, after combination and before zero-filling: this
        # is the physical correction (§3.4). Applying it after interpolation
        # instead removes a beat artefact between voxels at different water
        # frequencies, which is a different operation with different bias risk.
        combined = apply_ecc(combined, spectral_width, ecc)

    volume = zerofill_image(combined, size)
    if ecc_zf is not None:
        # A *second*, different correction (§3.4 item 2). What it removes is the
        # beat phase created by interpolating between voxels at different water
        # frequencies — an artefact of zero-filling, not a field effect (§2.4b).
        # This is the variant §2.2 measured at N_eff 21.9 -> 57.4 on a 9x9 block,
        # and the one §3.11's bias study exists to gate.
        volume = apply_ecc(volume, spectral_width, ecc_zf)
    return volume


def apply_spatial_path_overdiscrete(combined, spectral_width, size, *, fov_mm,
                                    settings=None, field_hz=None, ecc=None, ecc_zf=None):
    """The Kirchner path (recon/overdiscrete.py) in place of zero-fill + post-ZF ECC.

    Returns ``(volume, volume_pre_ecc, info)``. ``ecc`` still runs on the
    acquired grid if asked; ``ecc_zf`` runs on the 32 x 32 OUTPUT, after the
    alignment and the target SRF. Callers pass the brick reference, which the
    calibration study found leaves %SD honest. The pre-ECC volume is kept for
    the residual-water sign classification, as on the Fermi path.
    """
    from .overdiscrete import OverdiscreteSettings, overdiscrete_volume

    if ecc is not None:
        combined = apply_ecc(combined, spectral_width, ecc)
    res = overdiscrete_volume(combined, spectral_width, size, fov_mm=fov_mm,
                              settings=settings or OverdiscreteSettings(),
                              field_hz=field_hz)
    pre = res.volume
    volume = apply_ecc(pre, spectral_width, ecc_zf) if ecc_zf is not None else pre
    info = dict(factor=res.factor, b0_source=res.b0_source,
                fine_ecc_reference=(settings or OverdiscreteSettings()).ecc_reference
                if res.b0_source == "ecc" else None,
                output_ecc_reference=ecc_zf.reference if ecc_zf is not None else None,
                srf_fwhm_mm=round(res.srf_fwhm_mm, 3),
                psf_fwhm_voxels=round(res.psf_fwhm_voxels, 4),
                df0_sd_hz=round(res.meta["df0_sd_hz"], 3), n_fine=res.meta["n_fine"],
                **{k: v for k, v in res.meta.items() if k.startswith("map_")})
    return volume, pre, info


def apply_spatial_path_with_pre_ecc(combined, spectral_width, size, *,
                                    ecc=None, ecc_zf=None):
    """As :func:`apply_spatial_path`, but also return the pre-ECC volume.

    🔑 ECC rotates each voxel's residual water to zero phase BY CONSTRUCTION,
    which destroys the one measurement that says whether that water was
    positive, inverted, or sitting on its null. The classification therefore
    has to be made before ECC runs, even though the repair is applied after.
    """
    if ecc is not None:
        combined = apply_ecc(combined, spectral_width, ecc)
    pre = zerofill_image(combined, size)
    if ecc_zf is None:
        return pre, pre
    return apply_ecc(pre, spectral_width, ecc_zf), pre


def reconstruct(
    pfile: str | Path,
    *,
    zerofill: int | None = None,
    exclude_coils=(),
    **kwargs,
) -> ReconResult:
    """Reconstruct a P-file into a zero-filled sub-voxel volume.

    Reads the header and geometry, then streams the channels through
    :func:`reconstruct_coils`; every other keyword is passed through to it, and
    documented there.

    ``exclude_coils`` (0-based channel numbers) leaves those receive channels out
    of everything -- combination, noise statistics, water QC -- as if they had not
    been recorded (RH, 2026-10-24: testcsi52's off-resonance water artefact sits
    on channels 13-20, not on the channels that see the PRESS box).
    """
    pfile = Path(pfile)
    if pfile.name.endswith((".nii", ".nii.gz")):
        # An already-reconstructed NIfTI-MRS grid (recon/nifti_grid.py).
        if exclude_coils:
            raise ValueError("exclude_coils needs per-channel data; a NIfTI-MRS grid is combined")
        from .nifti_grid import reconstruct_nifti_grid
        return reconstruct_nifti_grid(pfile, zerofill=zerofill, **kwargs)
    layout = read_layout(pfile)
    # The geometry carries the grid size, so the volume and every sub-voxel
    # position derived from ``geometry`` agree (None = DEFAULT_ZEROFILL).
    geometry = read_mrsi_geometry(pfile, zerofill)
    drop = {int(c) for c in exclude_coils}
    bad = sorted(c for c in drop if not 0 <= c < layout.n_coils)
    if bad:
        raise ValueError(f"exclude_coils {bad} outside 0..{layout.n_coils - 1}")
    if len(drop) >= layout.n_coils:
        raise ValueError("exclude_coils leaves no channel to combine")
    source = (lambda: iter_coil_kspace(pfile, layout)) if not drop else (
        lambda: ((c, k) for c, k in iter_coil_kspace(pfile, layout) if c not in drop))
    result = reconstruct_coils(source, layout, geometry, name=pfile.name, **kwargs)
    if drop:
        used = [c for c in range(layout.n_coils) if c not in drop]
        result.coils_used = used
        if result.water is not None:     # channel positions -> channel numbers
            result.water.flagged = [used[i] for i in result.water.flagged]
    return result


def reconstruct_coils(
    coil_source,
    layout: PfileLayout,
    geometry: MRSIGeometry,
    *,
    name: str = "input",
    fermi: bool = True,
    fermi_legacy: bool = False,
    fermi_cutoff: float | None = None,
    fermi_kt: float | None = None,
    ecc: ECCSettings | None = None,
    ecc_zf: ECCSettings | None = None,
    ecc_per_coil: ECCSettings | None = None,
    prewhiten: bool = False,
    noise_stats: NoiseStats | None = None,
    hzppm: float | None = None,
    spatial: str = "fermi",
    overdiscrete=None,
    field_hz: np.ndarray | None = None,
    null_early: NullSettings | None = None,
) -> ReconResult:
    """Reconstruct coil k-space into a zero-filled sub-voxel volume.

    ``coil_source`` is a zero-argument callable returning a FRESH iterable of
    ``(coil_index, kspace)`` each time it is called -- the prewhitened path
    reads the channels more than once. :func:`reconstruct` passes the P-file's
    stream; the multi-coil simulation (``sim/multicoil.py``) passes channels
    built in memory, so it runs exactly this code rather than a copy of it.

    ``fermi`` defaults **on**, at the mild 90/10 setting the CLI supplies.
    §3.4 set it off on the strength of a 3.7x cost in effective independent
    samples — but that was measured on the MATLAB's 25%-diameter filter, which is
    far harsher than anything you would choose. Measured at 9x9 on `testcsi53`:

    ====================  =============  ==================
    filter                N_eff, no ECC  N_eff + post-ZF ECC
    ====================  =============  ==================
    none                           21.3                49.8
    90/10 (default)                17.2                47.2
    75/10                          13.1                43.7
    MATLAB 25%                      5.7                46.9
    ====================  =============  ==================

    The 3.7x reproduces for the MATLAB filter, so §3.4 was right about it. But a
    mild filter costs 1.24x alone and only **1.05x once ECC is on** — ECC largely
    cancels the independence cost — while still buying the per-voxel gain
    (NAA 7 -> 6 %SD).

    ``fermi_cutoff``/``fermi_kt`` are in samples; use
    :func:`mrsi_pipeline.recon.cli._fermi_params` to convert from SAGE's
    diameter/transition percentages. ``fermi_legacy=True`` reproduces the
    as-written MATLAB form for legacy studies.
    """
    # None means "ask the scanner": the nominal 3 T constant is 0.026 % off the
    # measured frequency on this system, which shifts every ppm axis derived
    # from the recon. An explicit value still wins, for reproducing an export
    # that was made under the old assumption.
    hzppm = layout.hzppm if hzppm is None else hzppm

    # The lipid check needs a ppm scale, and the caller builds ECCSettings
    # before the header has been read. Fill it in rather than making every
    # caller thread it through.
    import dataclasses as _dc

    def _with_scale(settings):
        if settings is None or not settings.lipid_limit or settings.hzppm:
            return settings
        return _dc.replace(settings, hzppm=hzppm)

    ecc, ecc_zf, ecc_per_coil = (_with_scale(ecc), _with_scale(ecc_zf),
                                 _with_scale(ecc_per_coil))
    size = geometry.zerofill

    mask = press_mask(geometry, layout.matrix)
    water_in: list[float] = []
    water_out: list[float] = []
    if spatial not in ("fermi", "kirchner"):
        raise ValueError(f"unknown spatial path {spatial!r}")
    if spatial == "kirchner":
        # The target SRF replaces the Fermi window: both shape the PSF, and
        # applying both would double the smoothing.
        fermi = False

    def base_images():
        for _, kspace in coil_source():
            if fermi:
                kspace = apply_fermi(kspace, cutoff=fermi_cutoff, legacy=fermi_legacy,
                                     **({} if fermi_kt is None else {'kt': fermi_kt}))
            # Before anything that uses the geometry (PRESS mask, nulling, QC):
            # a freq_dir 1 image is rotated 90 deg against it.
            yield reorient_freq_dir(kspace_to_image(kspace), layout.freq_dir)

    nulling: dict | None = None
    nulled_cache: list | None = None

    def source_images():
        """The channels' images, coil-space nulled first when asked (which needs
        every channel at once: held for this run, ~200 MB at 32 x 14 x 14 x 4096)."""
        nonlocal nulling, nulled_cache
        if null_early is None:
            yield from base_images()
            return
        if nulled_cache is None:
            stack = np.stack(list(base_images()))
            out, nulling = null_early_component(stack, mask, layout.spectral_width,
                                                null_early)
            nulled_cache = list(out)
        yield from nulled_cache

    def coil_images(record_water: bool = False):
        for image in source_images():
            if ecc_per_coil is not None:
                # 🔑 SAGE applies ECC HERE, as part of coil combination, not
                # afterwards on the combined signal -- RH: "i cant do pre ECC
                # in sage as it is part of the coil combination step".
                #
                # The difference is real. Our combine only aligns each coil's
                # ZEROTH order (``phase_align`` makes the first point real and
                # positive); any per-coil time-dependent phase survives into
                # the sum and the channels then interfere at later t. Measured
                # on testcsi50 s8 the summed NAA narrows 43.9 -> 29.3 Hz while
                # per-voxel linewidth and phase coherence do not move, which is
                # the signature of the channels being made to AGREE rather than
                # of any voxel being sharpened.
                image = apply_ecc(image, layout.spectral_width, ecc_per_coil)
            if record_water:
                inside, outside = water_band_energy(
                    image, layout.spectral_width, hzppm, mask)
                water_in.append(inside)
                water_out.append(outside)
            yield image

    if prewhiten:
        combined, noise_stats = _combine_prewhitened(coil_images, layout, hzppm,
                                                     known=noise_stats)
    else:
        noise_stats = None
        combined = combine_coils(coil_images(record_water=True),
                                 what=name)

    od_info = None
    if spatial == "kirchner":
        volume, volume_pre_ecc, od_info = apply_spatial_path_overdiscrete(
            combined, layout.spectral_width, size, fov_mm=float(geometry.fov[0]),
            settings=overdiscrete, field_hz=field_hz, ecc=ecc, ecc_zf=ecc_zf)
    else:
        volume, volume_pre_ecc = apply_spatial_path_with_pre_ecc(
            combined, layout.spectral_width, size, ecc=ecc, ecc_zf=ecc_zf)

    return ReconResult(
        volume=volume, volume_pre_ecc=volume_pre_ecc,
        geometry=geometry, layout=layout,
        fermi=fermi, fermi_legacy=fermi_legacy, ecc=ecc, ecc_zf=ecc_zf,
        ecc_per_coil=ecc_per_coil,
        hzppm=hzppm,
        noise_stats=noise_stats,
        water=water_containment(water_in, water_out) if water_in else None,
        spatial=spatial, overdiscrete=od_info, nulling=nulling,
    )
