"""One synthetic MRSI session: placed anatomy -> 32-coil k-space -> P-file.

The phantom (``sim/phantom.build_phantom``) is linear in its object, so a
tissue-resolved acquisition is the sum of three builds sharing one field, eddy
transient, coil sensitivity and per-coil frequency set:

* the pure-GM truth, weighted point by point by the grey fraction;
* the pure-WM truth, weighted by the white fraction;
* optionally a subcortical-GM truth (the putamen study, 2026-10-23) on the
  subcortical-GM fraction, the GM truth then keeping only cortical GM;
* the CSF water pool on the CSF fraction (tissue water rides with GM and WM).

Coil-correlated noise (``multicoil.coil_noise``, the template's Ψ) is added once
to the sum, and the k-space is written onto an allowlist-rebuilt header
(:mod:`.header`) with ``sim/pfile_writer.write_pfile``.

**Grid conventions, measured (2026-10-16)** by writing a point object through
``write_pfile`` and reconstructing it with the real recon: fine-grid point
``(a, b)`` lands at ``volume[row = a / 2, col = b / 2]`` (zero-fill 2x of a 4x
object grid). So the phantom's first axis is the recon's row axis -- the
geometry's ``col_dir`` -- and its second is ``row_dir``; a fine point ``a`` sits
at ``(a - n/2) * spacing`` from the MRSI centre (DC at n/2). The PRESS box is
therefore passed as ``(press_size[1], press_size[0])`` and the FOV likewise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..imaging.pfile import read_mrsi_geometry
from ..recon.pfile_data import read_layout
from ..sim.multicoil import coil_model, coil_noise, coil_offsets
from ..sim.phantom import (EDDY_SPREAD_RAD, LOCALISATION_PPM, build_phantom, eddy_transient,
                           smooth_field)
from ..sim.pfile_writer import write_pfile
from ..sim.truth import GroundTruth, extend_composite
from .header import rebuild
from .labels import CLASSES, CORTICAL_GM, CSF, SUBCORTICAL_GM, WM
from .truth_model import TissueTruth

@dataclass
class SessionSpec:
    """The knobs of one session (all recorded in the study manifest)."""

    linewidth_ppm: float = 0.03       # metabolite Voigt target (basis route)
    sigma_rel: float = 0.0074         # noise SD relative to the metabolite k-space max
    seed: int = 1                     # noise seed
    shim_seed: int = 11               # B0 realisation
    b0_sd_hz: float = 2.21            # between-voxel B0 SD
    eddy_scale: float = 1.0
    coil_freq_sd_hz: float = 0.25
    suppression: str = "default"      # multicoil.SUPPRESSION key
    background_scale: float = 1.0     # x the non-metabolite composite
    same_chemistry: str = ""          # "gm" / "wm": both tissues get that truth (spill test)
    water_scale: float = 1.0          # x tissue residual water (knock-out ladder)
    csf_pool_scale: float = 1.0       # x the CSF water pool
    displacement: int = 1             # chemical-shift displacement on (1) / off (0)
    oversample: int = 4
    slab_samples: int = 5             # through-slab samples per fine cell
    inplane_samples: int = 3          # per axis, per fine cell


def to_ground_truth(t: TissueTruth, background_scale: float = 1.0) -> GroundTruth:
    """A tissue truth as a phantom truth, its composite (x ``background_scale``)
    continued past the window edges."""
    return extend_composite(GroundTruth(ppm=np.asarray(t.ppm), amplitudes=dict(t.mM),
                                        unit_curves=dict(t.unit_curves),
                                        composite=np.asarray(t.composite) * background_scale))


def fine_points(geom, factor: int, spec: SessionSpec) -> np.ndarray:
    """Scanner-RAS sample points ``(n0, n1, S, 3)`` of every fine-grid cell."""
    n0, n1 = geom.matrix[1] * factor, geom.matrix[0] * factor     # axis0: col_dir, axis1: row_dir
    d0, d1 = geom.fov[1] / n0, geom.fov[0] / n1
    q = (np.arange(spec.inplane_samples) + 0.5) / spec.inplane_samples - 0.5
    z = (np.arange(spec.slab_samples) + 0.5) / spec.slab_samples - 0.5
    a = (np.arange(n0) - n0 / 2)[:, None] + q[None, :]           # (n0, q)
    b = (np.arange(n1) - n1 / 2)[:, None] + q[None, :]
    A = a[:, None, :, None, None] * d0
    B = b[None, :, None, :, None] * d1
    Z = z[None, None, None, None, :] * geom.slice_thickness
    pts = (geom.center
           + A[..., None] * geom.col_dir + B[..., None] * geom.row_dir
           + Z[..., None] * geom.normal)
    return pts.reshape(n0, n1, -1, 3)


def tissue_fractions(classes: np.ndarray, affine: np.ndarray, points: np.ndarray
                     ) -> dict[str, np.ndarray]:
    """Fraction of each class at every fine cell, from the classified label volume."""
    inv = np.linalg.inv(affine)
    ijk = np.rint(points @ inv[:3, :3].T + inv[:3, 3]).astype(int)
    shape = np.array(classes.shape)
    ok = np.all((ijk >= 0) & (ijk < shape), axis=-1)
    idx = np.where(ok[..., None], ijk, 0)
    cls = np.where(ok, classes[idx[..., 0], idx[..., 1], idx[..., 2]],
                   CLASSES.index("non_brain"))
    return {name: (cls == i).mean(axis=-1) for i, name in enumerate(CLASSES)}


def session_kspace(template: Path, gm: GroundTruth, wm: GroundTruth,
                   fractions: dict[str, np.ndarray], spec: SessionSpec, *, basis,
                   coil_cache: Path | None = None, sub: GroundTruth | None = None
                   ) -> tuple[np.ndarray, dict]:
    """``(n_coils, nx, ny, points)`` k-space of one session, and its metadata.

    ``sub``: a subcortical-GM truth built on the subcortical-GM fraction; without
    it (every study before 2026-10-23) subcortical GM carries the GM truth.

    Residual water follows ``sim/calibration.build_setup``: tissue water at
    :data:`~mrsi_pipeline.sim.calibration.WATER_RATIO` (x the suppression's
    tissue dose) carried by each tissue build, plus the CSF pool
    (``multicoil.csf_pool_kspace``) on the CSF fraction. The noise reference is
    the single-coil, water-free object's k-space maximum, as the calibration's.
    """
    from ..sim.calibration import WATER_RATIO
    from ..sim.multicoil import SUPPRESSION, csf_pool_kspace
    from ..sim.phantom import shared_gaussian_hz

    lay, geom = read_layout(template), read_mrsi_geometry(template)
    f = spec.oversample
    matrix = (int(geom.matrix[1]), int(geom.matrix[0]))
    fov = (float(geom.fov[1]), float(geom.fov[0]))
    box = (float(geom.press_size[1]), float(geom.press_size[0]))
    grid = (matrix[0] * f, matrix[1] * f)
    dwell, hzppm, points = 1.0 / lay.spectral_width, float(lay.hzppm), lay.points
    coils = coil_model(template, cache=coil_cache)
    sens = coils.fine(f)
    offsets = smooth_field(grid, fov, between_voxel_sd_hz=spec.b0_sd_hz, acquired=matrix,
                           seed=spec.shim_seed)
    eddy = (eddy_transient(matrix, points, dwell, spread_rad=spec.eddy_scale * EDDY_SPREAD_RAD,
                           seed=11) if spec.eddy_scale else None)
    per_coil = (coil_offsets(coils.n_coils, grid, fov, matrix, sd_hz=spec.coil_freq_sd_hz,
                             seed=spec.shim_seed) if spec.coil_freq_sd_hz else None)
    common = dict(matrix=matrix, fov_mm=fov, box_mm=box, points=points, dwell=dwell,
                  hzppm=hzppm, metabolite_ppm=LOCALISATION_PPM, basis=basis,
                  target_ppm=spec.linewidth_ppm, b0_offsets=offsets, eddy_phase=eddy,
                  oversample=f, taper_ppm=0.0, displacement=bool(spec.displacement))
    if sub is None:
        builds = ((gm, fractions[CORTICAL_GM] + fractions[SUBCORTICAL_GM]), (wm, fractions[WM]))
    else:
        builds = ((gm, fractions[CORTICAL_GM]), (sub, fractions[SUBCORTICAL_GM]),
                  (wm, fractions[WM]))
    csf_frac = fractions[CSF]
    dose = SUPPRESSION[spec.suppression]
    # Water amplitude against the GM truth's metabolite peak, as build_setup.
    unit = build_phantom(gm, water_amplitude=1e6, **common).meta["water_ratio"]
    water_amp = WATER_RATIO * 1e6 / unit
    k = single = 0.0
    for truth, frac in builds:
        k = k + build_phantom(truth, water_amplitude=water_amp * dose["tissue"] * spec.water_scale,
                              tissue_fraction=frac, coil_sensitivity=sens,
                              coil_offsets_hz=per_coil, **common).kspace
        single = single + build_phantom(truth, tissue_fraction=frac, **common).kspace
    reference = float(np.abs(single).max())
    k = k + csf_pool_kspace(
        csf_frac, water_amplitude=water_amp, share=dose["csf_share"] * spec.csf_pool_scale, matrix=matrix,
        fov_mm=fov, box_mm=box, points=points, dwell=dwell,
        gaussian_hz=shared_gaussian_hz(gm, target_ppm=spec.linewidth_ppm, hzppm=hzppm,
                                       points=points, dwell=dwell, basis=basis),
        eddy_phase=eddy, b0_offsets=offsets, coil_sensitivity=sens, factor=f)
    if spec.sigma_rel:
        k = k + coil_noise(k.shape, coils.chol, reference * spec.sigma_rel, spec.seed)
    meta = dict(spec=asdict(spec), matrix=list(matrix), fov_mm=list(fov), box_mm=list(box),
                hzppm=hzppm, reference=reference, water_amplitude=water_amp,
                n_coils=int(coils.n_coils),
                mean_fraction={c: float(v.mean()) for c, v in fractions.items()})
    return k, meta


def ge_datetime(date: str, time: str) -> dict[str, str]:
    """``YYYYMMDD``/``HHMMSS`` as GE's ``mm/dd/yyy`` (years from 1900) and ``HH:MM``."""
    y, m, d = int(date[:4]), date[4:6], date[6:8]
    return {"rhr_rh_scan_date": f"{m}/{d}/{y - 1900}", "rhr_rh_scan_time": f"{time[:2]}:{time[2:4]}"}


def write_session_pfile(template: Path, out: Path, kspace: np.ndarray, *,
                        exam: int, series: int, date: str, time: str,
                        description: str | None = None) -> Path:
    """``kspace`` onto ``template``'s acquisition with a rebuilt, synthetic header.

    ``date``/``time`` are ``YYYYMMDD``/``HHMMSS``.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # The rebuilt header on a sparse file of the template's size: write_pfile
    # checks the layout against the size, then writes its own data block.
    tmp = out.with_suffix(".tmpl")
    with tmp.open("wb") as fh:
        extra = {"rhs_se_desc": description} if description else {}
        fh.write(rebuild(template, overrides={"rhe_ex_no": exam, "rhs_se_no": series,
                                              **ge_datetime(date, time), **extra}))
        fh.truncate(Path(template).stat().st_size)
    try:
        write_pfile(tmp, out, list(kspace))
    finally:
        tmp.unlink(missing_ok=True)
    return out
