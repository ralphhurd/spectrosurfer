"""Run FastSurfer's segmentation module on a study's T1.

**This is the step that makes a study self-contained.** With it, a study needs
only the T1, the phase map and the P-file; the tissue fractions the ROI analysis
consumes are produced here rather than waiting on another site.

Only the *segmentation* module is used (``run_prediction.py``), never the surface
stream:

* it needs **no FreeSurfer licence** — the licence covers surface reconstruction,
  which we do not run;
* it produces a **DKT parcellation**, so cortical insula comes out of the same
  pass as the five subcortical structures. ``aseg``-only tools (SynthSeg, FSL
  FIRST) cannot supply insula;
* it takes **about two minutes on CPU** for a 1 mm T1 (three planes, ~36 s each).

⚠️ **FastSurfer is not vendored**, exactly as LCModel is not: it is ~1 GB plus a
PyTorch install, and pinning it inside this package would make every install pay
for it. It is located the same way the LCModel binary is — ``$FASTSURFER_HOME``,
else a conventional path — so the two external tools behave alike.

⚠️ **Feed it the RAW T1, never a resliced one.** FreeSurfer conforms internally,
so a resliced input is interpolated *twice*, and interpolation costs small
structures most. It is also unnecessary here: :mod:`~mrsi_pipeline.segmentation.project`
samples in the MRSI frame and handles obliquity by construction. Reslicing to
suit a projection would degrade the segmentation to solve a problem we do not
have — and doing so is the most likely explanation for the other site's files
disagreeing with ours on the oblique study but not the non-oblique one. See
``docs/segmentation-local.md``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Where to look for the FastSurfer checkout, in order.
HOME_ENV_VAR = "FASTSURFER_HOME"
DEFAULT_HOME = Path.home() / "Desktop" / "FastSurfer"

#: The segmentation-only entry point, relative to the checkout.
PREDICT = Path("FastSurferCNN") / "run_prediction.py"

#: What that entry point writes, relative to ``<sd>/<sid>``. This is the DKT
#: parcellation plus aseg -- the volume :mod:`project` consumes.
SEG_RELPATH = Path("mri") / "aparc.DKTatlas+aseg.deep.mgz"

#: Generous: ~2 min on 18 CPU threads, but a small machine is much slower.
DEFAULT_TIMEOUT_S = 3600


class FastSurferError(RuntimeError):
    """FastSurfer is missing, or failed."""


@dataclass
class SegmentationResult:
    """Where the labels landed, and whether this run actually did the work."""

    labels: Path
    reused: bool
    t1_nifti: Path


def default_home() -> Path:
    env = os.environ.get(HOME_ENV_VAR)
    return Path(env).expanduser() if env else DEFAULT_HOME


def find_python(home: Path) -> Path:
    """The interpreter to run FastSurfer with.

    Prefers a virtualenv inside the checkout, because FastSurfer pins versions
    (torch, numpy) that need not match this package's environment.
    """
    for candidate in (home / ".venv" / "bin" / "python", home / "venv" / "bin" / "python"):
        if candidate.exists():
            return candidate
    return Path(sys.executable)


def write_t1_nifti(t1_dir: Path, out: Path) -> Path:
    """DICOM series -> NIfTI, using our own loader rather than ``dcm2niix``.

    We already parse the series into a volume with a RAS affine, so there is no
    reason to add an external converter. ⚠️ The affine is what everything
    downstream depends on: an error here displaces the segmentation silently, so
    it is verified by round-trip rather than assumed.
    """
    import nibabel as nib

    from ..imaging.dicom import load_dicom_series

    vol = load_dicom_series(t1_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(vol.data, dtype=np.float32), vol.affine), out)
    written = nib.load(out)
    if not np.allclose(written.affine, vol.affine):
        raise FastSurferError(
            f"{out.name}: affine did not round-trip through NIfTI; refusing to "
            f"segment a volume whose geometry we cannot reproduce"
        )
    return out


def segment(
    t1_dir: Path,
    out_dir: Path,
    scan_id: str,
    *,
    home: Path | None = None,
    device: str = "cpu",
    threads: int = 0,
    reuse: bool = True,
    timeout: float = DEFAULT_TIMEOUT_S,
    progress=None,
) -> SegmentationResult:
    """Segment ``t1_dir`` into ``out_dir/<scan_id>_seg``. Idempotent.

    ``device`` is passed straight through: ``cpu`` today, ``cuda`` on a host that
    has one. It is a parameter and not a constant so a GPU host can be adopted
    with no code change and no revalidation. ⚠️ Metal/``mps`` is **not** a
    supported FastSurfer device — do not pass it hoping for acceleration.
    """
    home = Path(home) if home else default_home()
    predict = home / PREDICT
    sd = Path(out_dir) / f"{scan_id}_seg"
    labels = sd / scan_id / SEG_RELPATH

    if reuse and labels.exists():
        return SegmentationResult(labels=labels, reused=True,
                                  t1_nifti=sd / f"{scan_id}_T1.nii.gz")

    if not predict.exists():
        raise FastSurferError(
            f"FastSurfer not found at {home}. Clone it "
            f"(https://github.com/Deep-MI/FastSurfer) and set ${HOME_ENV_VAR}, "
            f"or pass --fastsurfer. No FreeSurfer licence is required for the "
            f"segmentation module."
        )

    nifti = write_t1_nifti(Path(t1_dir), sd / f"{scan_id}_T1.nii.gz")
    cmd = [
        str(find_python(home)), str(predict),
        "--t1", str(nifti), "--sid", scan_id, "--sd", str(sd),
        "--device", device,
    ]
    if threads:
        cmd += ["--threads", str(threads)]
    if progress:
        progress(f"segmenting {scan_id} on {device} — a few minutes")

    env = dict(os.environ, PYTHONPATH=str(home))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          cwd=str(home), env=env)
    if proc.returncode != 0 or not labels.exists():
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-15:])
        raise FastSurferError(
            f"FastSurfer failed on {scan_id} (exit {proc.returncode}).\n{tail}"
        )
    return SegmentationResult(labels=labels, reused=False, t1_nifti=nifti)
