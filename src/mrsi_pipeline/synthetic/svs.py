"""A synthetic single-voxel (SVS) series: the study's tCr anchor (RH, 2026-10-18).

The voxel is the template session's own SVS prescription (testcsi35 "SV ACC",
series 15: 28 x 30 x 11 mm at the ACC, 32 coils, 8 water + 64 averages, TE 30).
The phantom anatomy is placed in that session's scanner frame, so the box lands
on the phantom's ACC with no geometry editing.

Its content is the phantom's own truth over that box:

* tissue fractions from the placed labels on a 1 mm lattice through the box;
* metabolites and non-metabolite composite = the GM / WM truths mixed by the
  box's grey share of tissue (mM per tissue volume), scaled by (1 - CSF);
* water = tissue water + the CSF water pool (``sim.svs_voxel.build_voxel``),
  eight water frames in the template's +/- pairs, then the suppressed averages;
* identical coil copies with independent noise (coil sensitivity does not
  change a voxel's spectrum, only its weighting).

**The water amplitude is calibrated, not physical**: one pilot fit with
``mrsi-svs`` and a rescale so its water-scaled tCr equals the truth's. The
anchor is then exact by construction -- it carries the truth's mM scale into the
MRSI anchoring, and is not itself a test of water scaling.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..sim.svs_voxel import build_frames, build_voxel
from .labels import CLASSES, CORTICAL_GM, CSF, NON_BRAIN, SUBCORTICAL_GM, WM, classify
from .mrsi import ge_datetime, to_ground_truth
from .truth_model import remix, remix_parts


@dataclass
class SVSSpec:
    linewidth_ppm: float = 0.03       # Voigt target (basis route)
    sigma: float = 0.0                # per-coil, per-frame noise SD (absolute)
    water_scale: float = 40.0         # water amplitude / |metabolite FID[0]|
    seed: int = 1


def box_fractions(geom, classes: np.ndarray, affine: np.ndarray, step_mm: float = 1.0
                  ) -> dict[str, float]:
    """Class fractions of the SVS box (``press_center`` / ``press_size`` along the
    geometry's row / column / normal axes), on a ``step_mm`` lattice."""
    axes = (geom.row_dir, geom.col_dir, geom.normal)
    grids = [np.arange(-0.5, 0.5, step_mm / max(s, step_mm)) + 0.5 * step_mm / max(s, step_mm)
             for s in geom.press_size]
    a, b, c = np.meshgrid(*grids, indexing="ij")
    pts = (geom.press_center
           + (a[..., None] * geom.press_size[0] * axes[0]
              + b[..., None] * geom.press_size[1] * axes[1]
              + c[..., None] * geom.press_size[2] * axes[2])).reshape(-1, 3)
    inv = np.linalg.inv(affine)
    ijk = np.rint(pts @ inv[:3, :3].T + inv[:3, 3]).astype(int)
    ok = np.all((ijk >= 0) & (ijk < np.array(classes.shape)), axis=-1)
    cls = np.full(len(pts), CLASSES.index(NON_BRAIN))
    cls[ok] = classes[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
    return {name: float((cls == i).mean()) for i, name in enumerate(CLASSES)}


def voxel_frames(template: Path, gm, wm, fractions: dict[str, float], spec: SVSSpec, *, basis,
                 sub=None):
    """Per-coil ``(water, metab)`` frames for the template's SVS layout, and metadata.

    ``sub``: a subcortical-GM truth for the box's subcortical-GM share (else GM's)."""
    from ..svs.pfile import read_svs_layout

    lay = read_svs_layout(template)
    g = fractions[CORTICAL_GM] + fractions[SUBCORTICAL_GM]
    w, csf = fractions[WM], fractions[CSF]
    tissue = g + w
    if sub is None:
        mix = remix(gm, wm, g / tissue)                # mM per tissue volume
    else:
        mix = remix_parts([(gm, fractions[CORTICAL_GM]), (sub, fractions[SUBCORTICAL_GM]),
                           (wm, w)])
    csf_frac = csf / (tissue + csf)                    # non-brain carries nothing
    vox = build_voxel(to_ground_truth(mix), points=lay.points, dwell=1.0 / lay.spectral_width,
                      hzppm=lay.hzppm, csf_fraction=csf_frac, target_ppm=spec.linewidth_ppm,
                      water_scale=spec.water_scale, basis=basis)
    frames = [build_frames(vox, n_water=lay.n_water, n_average=lay.n_average, sigma=spec.sigma,
                           seed=spec.seed * 1000 + c) for c in range(lay.n_coils)]
    tcr = mix.mM.get("Cre", 0.0) + mix.mM.get("PCr", 0.0)
    meta = dict(spec=asdict(spec), fractions=fractions, grey_share=g / tissue,
                csf_fraction_of_brain=csf_frac, truth_tcr_mM_per_tissue=tcr,
                truth_mM_per_tissue=mix.mM, n_coils=lay.n_coils, n_water=lay.n_water,
                n_average=lay.n_average)
    return frames, meta


def write_svs(template: Path, out: Path, frames, *, exam: int, series: int, date: str,
              time: str, description: str | None = None) -> Path:
    """The frames onto ``template``'s SVS acquisition with a rebuilt, synthetic header."""
    from ..sim.pfile_writer import write_svs_pfile
    from .header import rebuild

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmpl")
    extra = {"rhs_se_desc": description} if description else {}
    with tmp.open("wb") as fh:
        fh.write(rebuild(template, overrides={"rhe_ex_no": exam, "rhs_se_no": series,
                                              **ge_datetime(date, time), **extra}))
        fh.truncate(Path(template).stat().st_size)
    try:
        write_svs_pfile(tmp, out, frames)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def build_svs(out: Path, study: str, template: Path, spec: SVSSpec, *, exam: int,
              series: int, date: str = "20260101", basis_path: Path | None = None,
              truth_set: str = "cortical", description: str | None = None) -> Path:
    """Write the SVS series into ``<out>/<study>`` and its truth manifest.

    ``description`` replaces the template's series description (the subcortical
    study marks its voxel ``sim`` for the anchor; :func:`quant.anchor.simulated`)."""
    from ..imaging.pfile import read_mrsi_geometry
    from ..recon.cli import _default_basis
    from ..sim.basis import read_basis
    from . import phi
    from .study import PLACEMENT, _labels_and_mask, load_truth_set

    truths = load_truth_set(truth_set)
    gm_t, wm_t = truths["gm"], truths["wm"]
    labels, lab_aff, mask = _labels_and_mask()
    move = np.load(PLACEMENT)
    fr = box_fractions(read_mrsi_geometry(template), classify(labels, mask), move @ lab_aff)
    basis_path = Path(basis_path or _default_basis()).expanduser()
    frames, meta = voxel_frames(template, gm_t, wm_t, fr, spec, basis=read_basis(basis_path),
                                sub=truths["sub"])
    root = Path(out) / study
    pfile = write_svs(template, root / f"{exam}_{series}_1_pfile.7" / f"P{series:05d}.7", frames,
                      exam=exam, series=series, date=date, time="080000",
                      description=description)
    truth = Path(out) / "truth" / study
    truth.mkdir(parents=True, exist_ok=True)
    (truth / f"{study}_svs{series}_manifest.json").write_text(json.dumps(
        dict(series=series, template_role="SVS acquisition parameters (allowlist header)",
             basis=basis_path.name, truth_set=truth_set, **meta), indent=1))
    hits = phi.scan([pfile, truth], phi.template_identifiers(template))
    if hits:
        raise RuntimeError(f"template identifiers in the SVS output: {hits[:3]}")
    return pfile
