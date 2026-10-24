"""``mrsi-synth-study``: write a synthetic study in the standard study layout.

A session is a T1 (the placed MNI152 template as DICOM) and a 32-coil cortical
MRSI P-file on an allowlist-rebuilt header, in the layout ``mrsi-segment`` and
``mrsi-recon`` read; the truth sits beside the sessions, never inside them::

    <study>/V01S1/9901_2_1.dicom/          T1w 1mm, synthetic DICOM
    <study>/V01S1/9901_8_1_pfile.7/P00001.7
    <study>/V01S1/session_manifest.json    every knob, the truths, the fractions
    <study>/truth/V01S1/labels.nii.gz      the phantom's own labels, placed,
    <study>/truth/V01S1/mask.mgz           and its brain mask (sulcal CSF)
    <study>/study_manifest.json            pairs, variation, S/N calibration

Subcommands:

* ``session`` -- one session.
* ``retest`` -- N subjects x 2 sessions. Subjects differ by placement; the two
  sessions of a subject by repositioning (``--rx-sd-mm/--rx-sd-deg``), shim
  realisation and noise, and optionally by linewidth, S/N or background
  (``--fwhm-retest``, ``--snr-retest``, ``--background-retest``), so a
  test-retest difference can be decomposed by cause. ``--snr`` sets the noise
  from a target regional LCModel S/N by pilot recon (:func:`calibrate_sigma`).
* ``process`` -- segment (the phantom's labels: identity mode; or FastSurfer on
  the T1 with ``--fastsurfer``: independent mode) and reconstruct every session.

Every output is byte-scanned for the template's identifiers (:mod:`.phi`).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

from . import phi
from .anatomy import rigid_offset
from .dicom import write_series
from .labels import classify, flagged_present
from .mrsi import SessionSpec, fine_points, session_kspace, tissue_fractions, to_ground_truth
from .mrsi import write_session_pfile
from .truth_model import region_truth, tissue_tcr_check, unmix

ASSETS = Path("~/Desktop/synthetic_assets").expanduser()
MNI_DIR = ASSETS / "templateflow" / "tpl-MNI152NLin2009cAsym"
MNI_T1 = MNI_DIR / "tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz"
MNI_MASK = MNI_DIR / "tpl-MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz"
MNI_LABELS = ASSETS / "fastsurfer" / "mni152_seg" / "mni152" / "mri" / "aparc.DKTatlas+aseg.deep.mgz"
#: Template session testcsi35 series 8 (RH, 2026-10-16): of the five ideal-
#: reference sessions checked (26, 35, 36), its PRESS box holds the least
#: non-brain (2.2 %, vs 4.1 % and 11 %) -- the study should not model a
#: prescription that takes in scalp.
TEMPLATE_SESSION = "testcsi35"
PLACEMENT = ASSETS / f"mni_to_{TEMPLATE_SESSION}.npy"
#: Where the ideal truths (``ideal_acc.COORD``, ``ideal_wm75.COORD``) are looked
#: for: the Mac keeps them in ~/Desktop/truth, a server beside the simulated
#: studies (``MRS_data/mrsi_sims/truth/ideal``). ``$MRSI_TRUTH_DIR`` overrides.
TRUTH_DIR_CANDIDATES = (Path("~/Desktop/truth").expanduser(),
                        Path("~/MRS_data/mrsi_sims/truth/ideal").expanduser())


def default_truth_dir() -> Path:
    """``$MRSI_TRUTH_DIR``, else the first candidate holding the ideal truths."""
    import os

    env = os.environ.get("MRSI_TRUTH_DIR")
    if env:
        return Path(env).expanduser()
    for d in TRUTH_DIR_CANDIDATES:
        if (d / "ideal_acc.COORD").is_file():
            return d
    return TRUTH_DIR_CANDIDATES[0]


TRUTH_DIR = default_truth_dir()

#: The ideal truths' regions (five-session means, ``scripts/ideal_ref``): grey
#: share of tissue gm / (gm + wm), and tCr in mM per tissue volume.
REGIONS = {"acc": dict(grey_share=0.704, tcr_mm=9.89),
           "wm75": dict(grey_share=0.060, tcr_mm=8.36)}

#: The subcortical (left basal-ganglia slab) truths, RH 2026-10-23: putamen and the
#: slab's own wm75, five-session means (``scripts/ideal_ref/ideal_reference.py --set
#: subcort``; tCr from ``scripts/ideal_ref/subcort_tcr.py``, anchor style).
#: Grey shares gm / (gm + wm) are the five sessions' regional means. tCr: the
#: three water-referenced L-BG voxels' WM-equivalent mean (GM/WM 1.3) carried to
#: each region's mix -- 10.61 mM put, 8.82 mM slab wm75 -- then corrected for the
#: putamen's shorter water T2, bounded by its R2* excess over ACC (RH, 2026-10-23:
#: 10.0 mM, the k = 0.5 middle of the 9.4-10.2 band; ``subcort_tcr.py``), the
#: same factor (10.0 / 10.61) for the slab wm75, which comes from the same voxels:
#: 8.31 mM (the cortical wm75: 8.36).
SUBCORT_REGIONS = {"put": dict(grey_share=0.835, tcr_mm=10.0, coord="ideal_put.COORD"),
                   "wm75": dict(grey_share=0.132, tcr_mm=8.31, coord="ideal_wm75_subslab.COORD")}
#: Truth sets: ``cortical`` (GM, WM) and ``subcort`` (cortical GM from the ACC set;
#: subcortical GM and WM unmixed from the slab's putamen and wm75).
TRUTH_SETS = ("cortical", "subcort")

EXAM, T1_SERIES, MRSI_SERIES = 9901, 2, 8


def load_truths(truth_dir: Path | None = None):
    """Unmixed pure-GM and pure-WM truths from the ideal ACC and wm75 truths."""
    truth_dir = Path(truth_dir) if truth_dir is not None else default_truth_dir()
    acc = region_truth(truth_dir / "ideal_acc.COORD", REGIONS["acc"]["tcr_mm"])
    wm75 = region_truth(truth_dir / "ideal_wm75.COORD", REGIONS["wm75"]["tcr_mm"])
    return unmix(acc, REGIONS["acc"]["grey_share"], wm75, REGIONS["wm75"]["grey_share"])


def load_truth_set(name: str = "cortical", truth_dir: Path | None = None) -> dict:
    """``{"gm", "wm", "sub"}`` tissue truths of a set (``sub`` None for ``cortical``).

    ``subcort``: GM is the cortical set's (the slab's insula and any cortex), and
    the putamen and slab-wm75 truths unmix into subcortical GM and the slab's WM,
    which replaces the cortical slab's WM throughout the study."""
    gm, wm = load_truths(truth_dir)
    if name == "cortical":
        return dict(gm=gm, wm=wm, sub=None)
    if name != "subcort":
        raise ValueError(f"truth set must be one of {TRUTH_SETS}, not {name!r}")
    truth_dir = Path(truth_dir) if truth_dir is not None else default_truth_dir()
    put, w75 = SUBCORT_REGIONS["put"], SUBCORT_REGIONS["wm75"]
    if None in (put["grey_share"], put["tcr_mm"], w75["grey_share"], w75["tcr_mm"]):
        raise ValueError("SUBCORT_REGIONS is not filled in (run scripts/ideal_ref first)")
    sub, wm_slab = unmix(region_truth(truth_dir / put["coord"], put["tcr_mm"]), put["grey_share"],
                         region_truth(truth_dir / w75["coord"], w75["tcr_mm"]), w75["grey_share"])
    return dict(gm=gm, wm=wm_slab, sub=sub)


def set_regions(name: str) -> dict:
    """The regions (grey share, tCr) behind a truth set, for the manifests."""
    if name == "cortical":
        return REGIONS
    return {**REGIONS, "put": SUBCORT_REGIONS["put"], "wm75_subslab": SUBCORT_REGIONS["wm75"]}


def _load_nifti(path: Path):
    import nibabel as nib
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj), img.affine


def _labels_and_mask():
    """MNI labels with the brain mask resampled onto the labels' grid (nearest)."""
    labels, lab_aff = _load_nifti(MNI_LABELS)
    mask, mask_aff = _load_nifti(MNI_MASK)
    ijk = np.indices(labels.shape).reshape(3, -1)
    ras = lab_aff[:3, :3] @ ijk + lab_aff[:3, 3:]
    inv = np.linalg.inv(mask_aff)
    m = np.rint(inv[:3, :3] @ ras + inv[:3, 3:]).astype(int)
    ok = np.all((m >= 0) & (m < np.array(mask.shape)[:, None]), axis=0)
    out = np.zeros(labels.size, bool)
    out[ok] = mask[m[0, ok], m[1, ok], m[2, ok]] > 0.5
    return labels.astype(np.int32), lab_aff, out.reshape(labels.shape)


def _date(index: int) -> str:
    """Synthetic scan dates, one week apart in session order."""
    from datetime import date, timedelta
    return (date(2026, 1, 1) + timedelta(weeks=index)).strftime("%Y%m%d")


def build_session(out: Path, session: str, template: Path, spec: SessionSpec, *,
                  basis_path: Path | None = None, offset: np.ndarray | None = None,
                  date: str = "20260101", time: str = "090000",
                  coil_cache: Path | None = None, exam: int = EXAM,
                  truth_set: str = "cortical") -> Path:
    """Write one session (and its truth labels); returns its directory.

    ``exam`` sets the synthetic exam number -- distinct per session when several
    single-session studies sit side by side (the GUI names outputs by it)."""
    import nibabel as nib

    from ..imaging.pfile import read_mrsi_geometry
    from ..recon.cli import _default_basis
    from ..sim.basis import read_basis

    out = Path(out)
    root = out / session
    root.mkdir(parents=True, exist_ok=True)
    move = np.load(PLACEMENT)
    if offset is not None:
        move = offset @ move
    truths = load_truth_set(truth_set)
    gm_t, wm_t, sub_t = truths["gm"], truths["wm"], truths["sub"]
    if spec.same_chemistry:
        # The spill test: one chemistry everywhere, so mixing tissues (point
        # spread, displacement, fraction error) cannot bias a ratio.
        gm_t = wm_t = {"gm": gm_t, "wm": wm_t}[spec.same_chemistry]
    labels, lab_aff, mask = _labels_and_mask()
    classes = classify(labels, mask)
    geom = read_mrsi_geometry(template)
    fractions = tissue_fractions(classes, move @ lab_aff, fine_points(geom, spec.oversample, spec))

    basis_path = Path(basis_path or _default_basis()).expanduser()
    k, meta = session_kspace(template, to_ground_truth(gm_t, spec.background_scale),
                             to_ground_truth(wm_t, spec.background_scale), fractions, spec,
                             basis=read_basis(basis_path), coil_cache=coil_cache,
                             sub=(to_ground_truth(sub_t, spec.background_scale)
                                  if sub_t is not None and not spec.same_chemistry else None))
    pfile = write_session_pfile(template, root / f"{exam}_{MRSI_SERIES}_1_pfile.7" / "P00001.7",
                                k, exam=exam, series=MRSI_SERIES, date=date, time=time)
    t1, t1_aff = _load_nifti(MNI_T1)
    write_series(t1, move @ t1_aff, root / f"{exam}_{T1_SERIES}_1.dicom",
                 series_number=T1_SERIES, study_key=f"synthetic/{session}",
                 study_date=date, study_time=time)

    truth = write_truth(out, session, labels, mask, move @ lab_aff)
    np.savez_compressed(truth / "fine_fractions.npz", **fractions)
    manifest = dict(
        session=session, template_role="acquisition parameters only (allowlist header)",
        template_session=TEMPLATE_SESSION, placement=move.tolist(), basis=basis_path.name,
        regions=set_regions(truth_set), truth_set=truth_set,
        gm_wm_tcr=tissue_tcr_check(gm_t, wm_t),
        clipped=sorted(set(gm_t.clipped)), flagged_labels=flagged_present(labels),
        gm_mM=gm_t.mM, wm_mM=wm_t.mM,
        **({"sub_mM": sub_t.mM} if sub_t is not None and not spec.same_chemistry else {}),
        **meta)
    (root / "session_manifest.json").write_text(json.dumps(manifest, indent=1))

    files = [p for d in (root, truth) for p in d.rglob("*") if p.is_file()]
    hits = phi.scan(files, phi.template_identifiers(template))
    if hits:
        raise RuntimeError("template identifiers found in the output: "
                           + ", ".join(f"{p.name}:{n!r}" for p, n in hits[:5]))
    print(f"{session}: {pfile.relative_to(out)}  (PHI scan clean)", flush=True)
    return root


def write_truth(out: Path, session: str, labels: np.ndarray, mask: np.ndarray,
                affine: np.ndarray) -> Path:
    """The phantom's own labels and brain mask for ``session``, in its scanner frame:
    ``<out>/truth/<session>/labels.nii.gz`` and ``mask.mgz`` side by side, the name
    ``mrsi-segment --labels`` looks for, so unlabelled in-mask voxels count as
    sulcal CSF exactly as the phantom classed them (``labels.classify``)."""
    import nibabel as nib

    d = Path(out) / "truth" / session
    d.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(labels, np.int32), affine), str(d / "labels.nii.gz"))
    nib.save(nib.MGHImage(np.asarray(mask, np.uint8), affine), str(d / "mask.mgz"))
    return d


def truth_labels(study: Path, session: str) -> Path:
    """A session's truth labels: ``truth/<session>/labels.nii.gz``, or the flat
    ``truth/<session>_labels.nii.gz`` of studies built before 2026-10-18."""
    new = Path(study) / "truth" / session / "labels.nii.gz"
    return new if new.is_file() else Path(study) / "truth" / f"{session}_labels.nii.gz"


def rebuild_truth(study: Path) -> list[str]:
    """Rewrite every session's truth labels + mask from its manifest's placement
    (no k-space); for studies built before the mask existed."""
    labels, lab_aff, mask = _labels_and_mask()
    done = []
    for man in sorted(Path(study).glob("*/session_manifest.json")):
        m = json.loads(man.read_text())
        write_truth(study, m["session"], labels, mask, np.asarray(m["placement"]) @ lab_aff)
        done.append(m["session"])
    return done


def build_multiseries(out: Path, study: str, template: Path,
                      series: list[tuple[int, SessionSpec, str]], *, exam: int = EXAM,
                      basis_path: Path | None = None, coil_cache: Path | None = None,
                      date: str = "20260101", truth_set: str = "cortical") -> Path:
    """One study holding several MRSI series of the same anatomy, as a real exam.

    ``series`` is ``[(series_number, spec, label)]``; each becomes
    ``<exam>_<series>_1_pfile.7/P<series>.7`` with the template's description plus
    ``label``. One T1 (series 2), one set of truth labels + mask
    (``<out>/truth/<study>/``), and one manifest per scan
    (``truth/<study>/<study>_<series>_session_manifest.json``: the scan id the
    GUI gives a multi-series study), which ``mrsi-synth-score`` reads.
    ``truth_set`` picks the chemistry (:func:`load_truth_set`).
    """
    from ..imaging.pfile import read_mrsi_geometry
    from ..recon.cli import _default_basis
    from ..sim.basis import read_basis
    from .header import template_header

    out = Path(out)
    root = out / study
    root.mkdir(parents=True, exist_ok=True)
    move = np.load(PLACEMENT)
    truths = load_truth_set(truth_set)
    gm_t, wm_t, sub_t = truths["gm"], truths["wm"], truths["sub"]
    labels, lab_aff, mask = _labels_and_mask()
    classes = classify(labels, mask)
    geom = read_mrsi_geometry(template)
    basis_path = Path(basis_path or _default_basis()).expanduser()
    basis = read_basis(basis_path)
    truth = write_truth(out, study, labels, mask, move @ lab_aff)
    _, hdr = template_header(template)
    desc0 = bytes(hdr.rhs_se_desc).split(b"\0")[0].decode(errors="replace").strip()
    t1, t1_aff = _load_nifti(MNI_T1)
    write_series(t1, move @ t1_aff, root / f"{exam}_{T1_SERIES}_1.dicom", series_number=T1_SERIES,
                 study_key=f"synthetic/{study}", study_date=date)
    for number, spec, label in series:
        fractions = tissue_fractions(classes, move @ lab_aff,
                                     fine_points(geom, spec.oversample, spec))
        k, meta = session_kspace(template, to_ground_truth(gm_t, spec.background_scale),
                                 to_ground_truth(wm_t, spec.background_scale), fractions, spec,
                                 basis=basis, coil_cache=coil_cache,
                                 sub=(to_ground_truth(sub_t, spec.background_scale)
                                      if sub_t is not None else None))
        write_session_pfile(template, root / f"{exam}_{number}_1_pfile.7" / f"P{number:05d}.7", k,
                            exam=exam, series=number, date=date, time=f"{(9 + number) % 24:02d}0000",
                            description=f"{desc0} {label}")
        scan = f"{study}_{number}"
        (truth / f"{scan}_session_manifest.json").write_text(json.dumps(dict(
            session=scan, series=number, label=label, placement=move.tolist(),
            template_session=TEMPLATE_SESSION, basis=basis_path.name,
            regions=set_regions(truth_set), truth_set=truth_set,
            gm_wm_tcr=tissue_tcr_check(gm_t, wm_t), gm_mM=gm_t.mM, wm_mM=wm_t.mM,
            **({"sub_mM": sub_t.mM, "clipped": sorted(set(sub_t.clipped))}
               if sub_t is not None else {}), **meta),
            indent=1))
        print(f"{scan}: series {number} '{desc0} {label}'", flush=True)
    files = [p for d in (root, truth) for p in d.rglob("*") if p.is_file()]
    hits = phi.scan(files, phi.template_identifiers(template))
    if hits:
        raise RuntimeError("template identifiers found in the output: "
                           + ", ".join(f"{p.name}:{n!r}" for p, n in hits[:5]))
    print(f"{study}: {len(series)} MRSI series (PHI scan clean)", flush=True)
    return root


# --- processing ----------------------------------------------------------------

def process_session(study: Path, session: str, out: Path, *, recon_args=(),
                    fastsurfer: bool = False, workers: int | None = None) -> Path:
    """Segment and reconstruct one session into ``out``; returns its regional CSV."""
    from ..cli.segment import main as segment
    from ..recon.cli import main as recon

    data = Path(study) / session
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    common = ["--data-dir", str(data), "--scan-id", session, "--out-dir", str(out)]
    seg = common + ["--quiet", "--no-panel-e"]
    if not fastsurfer:
        seg += ["--labels", str(truth_labels(study, session))]
    if segment(seg):
        raise RuntimeError(f"{session}: mrsi-segment failed")
    extra = list(recon_args) + (["--workers", str(workers)] if workers else [])
    if recon(common + extra):
        raise RuntimeError(f"{session}: mrsi-recon failed")
    return out / f"{session}_regional_results_all.csv"


def regional_snr(csv_path: Path, roi: str) -> float:
    import csv
    for r in csv.DictReader(open(csv_path)):
        if r["structure"] == roi and r["metabolite"] == "NAA+NAAG":
            return float(r["snr_af"])
    raise KeyError(f"{roi} not in {csv_path}")


def calibrate_sigma(work: Path, template: Path, spec: SessionSpec, target: float, *,
                    roi: str = "acc", recon_args=(), rounds: int = 2, **kw) -> dict:
    """Noise ``sigma_rel`` giving regional LCModel S/N ``target`` in ``roi``.

    LCModel's S/N is close to, but not exactly, inverse in the noise (the
    residual carries misfit too), so: a pilot at ``spec.sigma_rel``, a step by
    the ratio, then secant steps on 1/S/N against sigma.
    """
    work = Path(work)
    trail = []
    sigma = spec.sigma_rel
    for i in range(rounds + 1):
        name = f"PILOT{i}"
        build_session(work / "study", name, template, replace(spec, sigma_rel=sigma), **kw)
        snr = regional_snr(process_session(work / "study", name, work / "out",
                                           recon_args=recon_args), roi)
        trail.append(dict(sigma_rel=sigma, snr=snr))
        print(f"# S/N pilot {i}: sigma_rel {sigma:.5f} -> {roi} S/N {snr:g} "
              f"(target {target:g})", flush=True)
        if i == rounds or abs(snr - target) <= 0.03 * target:
            break
        if len(trail) < 2:
            sigma = sigma * snr / target
        else:
            (s0, n0), (s1, n1) = [(t["sigma_rel"], 1 / t["snr"]) for t in trail[-2:]]
            slope = (n1 - n0) / (s1 - s0) if s1 != s0 else n1 / s1
            sigma = s1 + (1 / target - n1) / slope
    best = min(trail, key=lambda t: abs(t["snr"] - target))
    return dict(target=target, roi=roi, sigma_rel=best["sigma_rel"], achieved=best["snr"],
                trail=trail)


# --- test-retest ---------------------------------------------------------------

def retest_plan(n: int, base: SessionSpec, *, seed: int = 2026, subject_sd_mm: float = 2.0,
                subject_sd_deg: float = 2.0, rx_sd_mm: float = 2.0, rx_sd_deg: float = 1.5,
                vary_shim: bool = True, fwhm_retest: float | None = None,
                snr_ratio_retest: float | None = None,
                background_retest: float | None = None) -> list[dict]:
    """Per-session specs and rigid offsets (6 parameters each) for N x 2 sessions."""
    rng = np.random.default_rng(seed)
    plan = []
    for v in range(1, n + 1):
        subj = dict(shift_mm=rng.normal(0, subject_sd_mm, 3).tolist(),
                    rot_deg=rng.normal(0, subject_sd_deg, 3).tolist())
        for s in (1, 2):
            rx = dict(shift_mm=rng.normal(0, rx_sd_mm, 3).tolist(),
                      rot_deg=rng.normal(0, rx_sd_deg, 3).tolist())
            spec = replace(base, seed=1000 * v + s,
                           shim_seed=(100 * v + s) if vary_shim else base.shim_seed)
            if s == 2:
                if fwhm_retest:
                    spec = replace(spec, linewidth_ppm=fwhm_retest)
                if snr_ratio_retest:
                    spec = replace(spec, sigma_rel=spec.sigma_rel / snr_ratio_retest)
                if background_retest is not None:
                    spec = replace(spec, background_scale=background_retest)
            plan.append(dict(session=f"V{v:02d}S{s}", subject=f"V{v:02d}", visit=s,
                             subject_offset=subj, rx_offset=rx, spec=asdict(spec)))
    return plan


def _offset(entry: dict, centre) -> np.ndarray:
    a, b = entry["subject_offset"], entry["rx_offset"]
    return (rigid_offset(b["shift_mm"], b["rot_deg"], centre)
            @ rigid_offset(a["shift_mm"], a["rot_deg"], centre))


def build_retest(out: Path, template: Path, n: int, base: SessionSpec, *, snr: float | None,
                 snr_roi: str = "acc", recon_args=(), coil_cache=None, basis_path=None,
                 **plan_kw) -> dict:
    from ..imaging.pfile import read_mrsi_geometry

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    calibration = None
    if snr:
        work = out.parent / f"{out.name}_snr_pilot"
        calibration = calibrate_sigma(work, template, base, snr, roi=snr_roi,
                                      recon_args=recon_args, coil_cache=coil_cache,
                                      basis_path=basis_path)
        base = replace(base, sigma_rel=calibration["sigma_rel"])
        shutil.rmtree(work, ignore_errors=True)
    centre = read_mrsi_geometry(template).center
    plan = retest_plan(n, base, **plan_kw)
    for i, e in enumerate(plan):
        build_session(out, e["session"], template, SessionSpec(**e["spec"]),
                      offset=_offset(e, centre), date=_date(i), coil_cache=coil_cache,
                      basis_path=basis_path)
    manifest = dict(kind="synthetic cortical MRSI test-retest", n_subjects=n,
                    template_session=TEMPLATE_SESSION, base_spec=asdict(base),
                    variation=plan_kw, snr_calibration=calibration,
                    recon_args_for_calibration=list(recon_args), sessions=plan)
    (out / "study_manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# --- CLI -----------------------------------------------------------------------

def _spec_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("session knobs")
    for f in fields(SessionSpec):
        g.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)


def _spec(a) -> SessionSpec:
    return SessionSpec(**{f.name: getattr(a, f.name) for f in fields(SessionSpec)})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mrsi-synth-study", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("out", type=Path, help="study directory")
        q.add_argument("--template", type=Path, required=True,
                       help="a real cortical MRSI P-file (acquisition parameters, coils, Ψ)")
        q.add_argument("--basis", type=Path)
        q.add_argument("--coil-cache", type=Path)
        _spec_args(q)

    s = sub.add_parser("session", help="one session")
    common(s)
    s.add_argument("--session", default="V01S1")

    r = sub.add_parser("retest", help="N subjects x 2 sessions")
    common(r)
    r.add_argument("--subjects", type=int, default=8)
    r.add_argument("--snr", type=float, help="target regional LCModel S/N (sets --sigma-rel)")
    r.add_argument("--snr-roi", default="acc")
    r.add_argument("--recon-args", default="--no-ecc-per-coil",
                   help="mrsi-recon arguments for the S/N pilot, one quoted string "
                        "(write --recon-args='...' with '=')")
    r.add_argument("--plan-seed", type=int, default=2026)
    r.add_argument("--subject-sd-mm", type=float, default=2.0)
    r.add_argument("--subject-sd-deg", type=float, default=2.0)
    r.add_argument("--rx-sd-mm", type=float, default=2.0)
    r.add_argument("--rx-sd-deg", type=float, default=1.5)
    r.add_argument("--same-shim", action="store_true", help="one shim realisation for all")
    r.add_argument("--fwhm-retest", type=float, help="session-2 metabolite linewidth, ppm")
    r.add_argument("--snr-retest", type=float,
                   help="session-2 S/N as a fraction of session 1 (e.g. 0.5)")
    r.add_argument("--background-retest", type=float, help="session-2 background scale")

    q = sub.add_parser("process", help="segment and reconstruct every session")
    q.add_argument("study", type=Path)
    q.add_argument("out", type=Path, help="output directory (mrsi-recon --out-dir)")
    q.add_argument("--recon-args", default="--no-ecc-per-coil",
                   help="mrsi-recon arguments, one quoted string; write it as "
                        "--recon-args='--no-ecc-zf ...' (with '=') or a single option is "
                        "taken for one of ours")
    q.add_argument("--fastsurfer", action="store_true",
                   help="segment the T1 with FastSurfer (independent mode) instead of "
                        "using the phantom's own labels (identity mode)")
    q.add_argument("--workers", type=int)

    a = p.parse_args(argv)
    if a.cmd == "session":
        build_session(a.out.expanduser(), a.session, a.template.expanduser(), _spec(a),
                      basis_path=a.basis, coil_cache=a.coil_cache)
    elif a.cmd == "retest":
        build_retest(a.out.expanduser(), a.template.expanduser(), a.subjects, _spec(a),
                     snr=a.snr, snr_roi=a.snr_roi, recon_args=a.recon_args.split(),
                     coil_cache=a.coil_cache, basis_path=a.basis, seed=a.plan_seed,
                     subject_sd_mm=a.subject_sd_mm, subject_sd_deg=a.subject_sd_deg,
                     rx_sd_mm=a.rx_sd_mm, rx_sd_deg=a.rx_sd_deg, vary_shim=not a.same_shim,
                     fwhm_retest=a.fwhm_retest, snr_ratio_retest=a.snr_retest,
                     background_retest=a.background_retest)
    else:
        study = a.study.expanduser()
        sessions = sorted(d.name for d in study.iterdir() if (d / "session_manifest.json").exists())
        for name in sessions:
            if (a.out.expanduser() / f"{name}_regional_results_all.csv").exists():
                print(f"{name}: done", flush=True)
                continue
            process_session(study, name, a.out.expanduser(), recon_args=a.recon_args.split(),
                            fastsurfer=a.fastsurfer, workers=a.workers)
            print(f"{name}: processed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
