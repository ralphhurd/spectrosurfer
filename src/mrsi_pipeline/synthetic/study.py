"""``mrsi-synth-study``: write a synthetic session in the standard study layout.

One session is a T1 (the placed MNI152 template as DICOM) and a 32-coil cortical
MRSI P-file on an allowlist-rebuilt header, in the layout ``mrsi-segment`` and
``mrsi-recon`` read::

    <out>/<session>/9901_2_1.dicom/        T1w 1mm, synthetic DICOM
    <out>/<session>/9901_8_1_pfile.7/P00001.7
    <out>/<session>/session_manifest.json  every knob, the truths, the fractions

Every output is byte-scanned for the template's identifiers before the command
returns (:mod:`.phi`); a hit deletes nothing but fails the build loudly.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np

from . import phi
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
TRUTH_DIR = Path("~/Desktop/truth").expanduser()

#: The ideal truths' regions (five-session means, ``scripts/ideal_ref``): grey
#: share of tissue gm / (gm + wm), and tCr in mM per tissue volume.
REGIONS = {"acc": dict(grey_share=0.704, tcr_mm=9.89),
           "wm75": dict(grey_share=0.060, tcr_mm=8.36)}

EXAM, T1_SERIES, MRSI_SERIES = 9901, 2, 8


def load_truths(truth_dir: Path = TRUTH_DIR):
    """Unmixed pure-GM and pure-WM truths from the ideal ACC and wm75 truths."""
    acc = region_truth(truth_dir / "ideal_acc.COORD", REGIONS["acc"]["tcr_mm"])
    wm75 = region_truth(truth_dir / "ideal_wm75.COORD", REGIONS["wm75"]["tcr_mm"])
    return unmix(acc, REGIONS["acc"]["grey_share"], wm75, REGIONS["wm75"]["grey_share"])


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


def build_session(out: Path, session: str, template: Path, spec: SessionSpec, *,
                  basis_path: Path | None = None, placement: np.ndarray | None = None,
                  offset: np.ndarray | None = None, date: str = "20260101",
                  time: str = "090000", coil_cache: Path | None = None) -> Path:
    """Write one session; returns its directory."""
    from ..recon.cli import _default_basis
    from ..sim.basis import read_basis
    from ..imaging.pfile import read_mrsi_geometry

    root = Path(out) / session
    root.mkdir(parents=True, exist_ok=True)
    move = np.load(PLACEMENT) if placement is None else placement
    if offset is not None:
        move = offset @ move
    gm_t, wm_t = load_truths()
    labels, lab_aff, mask = _labels_and_mask()
    classes = classify(labels, mask)
    geom = read_mrsi_geometry(template)
    pts = fine_points(geom, spec.oversample, spec)
    fractions = tissue_fractions(classes, move @ lab_aff, pts)

    basis_path = Path(basis_path or _default_basis()).expanduser()
    k, meta = session_kspace(template, to_ground_truth(gm_t), to_ground_truth(wm_t),
                             fractions, spec, basis=read_basis(basis_path),
                             coil_cache=coil_cache)
    pfile = write_session_pfile(template, root / f"{EXAM}_{MRSI_SERIES}_1_pfile.7" / "P00001.7",
                                k, exam=EXAM, series=MRSI_SERIES, date=date, time=time)

    t1, t1_aff = _load_nifti(MNI_T1)
    write_series(t1, move @ t1_aff, root / f"{EXAM}_{T1_SERIES}_1.dicom",
                 series_number=T1_SERIES, study_key=f"synthetic/{session}",
                 study_date=date, study_time=time)

    np.savez_compressed(root / "fine_fractions.npz", **fractions)
    manifest = dict(
        session=session, template_role="acquisition parameters only (allowlist header)",
        placement=move.tolist(), basis=basis_path.name,
        regions=REGIONS, gm_wm_tcr=tissue_tcr_check(gm_t, wm_t),
        clipped=sorted(set(gm_t.clipped)), flagged_labels=flagged_present(labels),
        gm_mM=gm_t.mM, wm_mM=wm_t.mM, **meta)
    (root / "session_manifest.json").write_text(json.dumps(manifest, indent=1))

    hits = phi.scan([p for p in root.rglob("*") if p.is_file()],
                    phi.template_identifiers(template))
    if hits:
        raise RuntimeError("template identifiers found in the output: "
                           + ", ".join(f"{p.name}:{n!r}" for p, n in hits[:5]))
    print(f"{session}: {pfile.relative_to(out)}  (PHI scan clean)")
    return root


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mrsi-synth-study", description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--template", type=Path, required=True,
                   help="a real cortical MRSI P-file (acquisition parameters, coils, Ψ)")
    p.add_argument("--session", default="V01S1")
    p.add_argument("--basis", type=Path)
    p.add_argument("--coil-cache", type=Path)
    for f in fields(SessionSpec):
        p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    a = p.parse_args(argv)
    spec = SessionSpec(**{f.name: getattr(a, f.name) for f in fields(SessionSpec)})
    build_session(a.out.expanduser(), a.session, a.template.expanduser(), spec,
                  basis_path=a.basis, coil_cache=a.coil_cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
