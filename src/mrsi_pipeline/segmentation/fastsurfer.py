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
have.

This is not a precaution: the other site's files *were* produced from a resliced
T1 (confirmed with them 2026-08-13), which is why they disagreed with ours on the
oblique study and not on the orthogonal one. See ``docs/segmentation-local.md``.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Where to look for the FastSurfer checkout, in order.
HOME_ENV_VAR = "FASTSURFER_HOME"
DEFAULT_HOME = Path.home() / "Desktop" / "FastSurfer"

#: Fallbacks tried when ``$FASTSURFER_HOME`` is unset, in order. ``~/FastSurfer``
#: comes first because it is the conventional place on a **server**: a headless
#: Linux host has no ``Desktop``, so a Desktop-only default made every server
#: install depend on an environment variable that non-interactive ssh does not
#: even source. That cost a 36-minute segmentation its panel E.
DEFAULT_HOMES = (Path.home() / "FastSurfer", DEFAULT_HOME)

#: The segmentation-only entry point, relative to the checkout.
PREDICT = Path("FastSurferCNN") / "run_prediction.py"

#: What that entry point writes, relative to ``<sd>/<sid>``. This is the DKT
#: parcellation plus aseg -- the volume :mod:`project` consumes.
SEG_RELPATH = Path("mri") / "aparc.DKTatlas+aseg.deep.mgz"

#: Generous: ~2 min on 18 CPU threads, but a small machine is much slower.
DEFAULT_TIMEOUT_S = 3600

#: FastSurfer predicts each of three orthogonal planes in turn, and those three
#: passes are most of the runtime (~36 s each of ~2 min). Everything before them
#: (load, conform) is seconds; everything after (view aggregation, mapping to
#: FreeSurfer labels, saving) is the remainder. These bounds turn its log into a
#: progress fraction — approximate by construction, but far better than a
#: barber's pole on a job the user is told to wait minutes for.
PLANES_START, PLANES_END = 0.05, 0.80

#: ``[INFO: run_prediction.py:  385]: Run axial prediction`` — the per-plane
#: milestone, on stdout.
_PLANE_RE = re.compile(r"Run (\w+) prediction")
#: tqdm's per-batch bar within a plane, on stderr: ``... 12/34 [00:04<00:10 ...``.
#: Gives movement *inside* a plane, so the bar does not sit still for 36 s.
_BATCH_RE = re.compile(r"(\d+)/(\d+)\s*\[")
#: The tail: aggregation, label mapping, writing.
#:
#: ⚠️ Both of these also appear during **setup**, before any prediction runs:
#: FastSurfer announces its view-aggregation device up front, and saves the
#: *conformed* image long before it saves a segmentation. They are therefore
#: only honoured once all three planes are done — see ``_run_streaming``. Taken
#: at face value they drive the bar to 85 % in the first second and then it
#: falls back to 4 %, which is worse than no bar at all.
_AGGREGATION_RE = re.compile(r"view aggregation", re.I)
_SAVING_RE = re.compile(r"Saving|Successfully saved", re.I)

#: How many planes FastSurfer predicts before aggregating them.
N_PLANES = 3


class FastSurferError(RuntimeError):
    """FastSurfer is missing, or failed."""


@dataclass
class SegmentationResult:
    """Where the labels landed, and whether this run actually did the work."""

    labels: Path
    reused: bool
    t1_nifti: Path


def cuda_available() -> bool:
    """Is an NVIDIA GPU visible (``nvidia-smi -L`` lists one)?

    A driver check only. FastSurfer also needs a PyTorch build for that GPU's
    architecture -- Blackwell (RTX PRO 2000) needs CUDA 12.8 or later -- which
    this cannot see; a mismatch shows up as FastSurfer's own error.
    """
    import shutil
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        out = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and "GPU" in out.stdout


def resolve_device(device: str) -> str:
    """``cpu`` / ``cuda`` as given; ``auto`` -> cuda when a GPU is visible, else cpu."""
    if device == "auto":
        return "cuda" if cuda_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError(f"unknown FastSurfer device {device!r} (cpu, cuda or auto)")
    return device


def default_home() -> Path:
    """The FastSurfer checkout: ``$FASTSURFER_HOME``, else the first that exists.

    Falls back to :data:`DEFAULT_HOME` when none is present, so the error message
    names a concrete path rather than a list.
    """
    env = os.environ.get(HOME_ENV_VAR)
    if env:
        return Path(env).expanduser()
    for candidate in DEFAULT_HOMES:
        if candidate.is_dir():
            return candidate
    return DEFAULT_HOME


def find_python(home: Path) -> Path:
    """The interpreter to run FastSurfer with.

    Prefers a virtualenv inside the checkout, because FastSurfer pins versions
    (torch, numpy) that need not match this package's environment.
    """
    for candidate in (home / ".venv" / "bin" / "python", home / "venv" / "bin" / "python"):
        if candidate.exists():
            return candidate
    return Path(sys.executable)


def is_nifti(path: Path) -> bool:
    return Path(path).is_file() and Path(path).name.endswith((".nii", ".nii.gz"))


def stage_t1(t1: Path, out: Path) -> Path:
    """The T1 FastSurfer reads: a DICOM series converted (:func:`write_t1_nifti`),
    or a NIfTI file copied as is (the synthetic study's MNI152 T1, or any T1
    already converted). The copy keeps the file's own affine untouched."""
    t1 = Path(t1)
    if is_nifti(t1):
        import shutil

        out.parent.mkdir(parents=True, exist_ok=True)
        if t1.name.endswith(".nii"):
            import nibabel as nib
            nib.save(nib.load(t1), out)
        else:
            shutil.copyfile(t1, out)
        return out
    return write_t1_nifti(t1, out)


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


def _run_streaming(cmd, cwd, env, timeout: float, progress) -> tuple[int, str]:
    """Run FastSurfer, reporting progress from its log as it goes.

    Streamed rather than captured because the whole point is watching a job that
    takes minutes. ⚠️ stdout and stderr are **merged**: the milestones are on one
    and tqdm's bar on the other, and reading two pipes in one thread deadlocks
    when either fills. tqdm also ends its lines with ``\r``, not ``\n``, so the
    split has to cover both or the bar arrives as one line at the very end.
    """
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines: list[str] = []
    plane, batch = 0, 0.0
    deadline = time.monotonic() + timeout
    last_percent = -1
    last_fraction = 0.0

    def report(fraction: float, stage: str, *, milestone: bool = False) -> None:
        """Report, throttled to whole percent — except for milestones.

        A real run emits ~256 tqdm redraws per plane. Forwarding every one of
        them would put ~770 updates through a Qt signal to move a bar 75 %, so
        batch progress is dropped when the percent has not changed.

        ⚠️ Milestones bypass the throttle. A plane can begin at the same percent
        the previous plane ended on, and there the *label* is the information —
        throttling on the number alone silently loses "predicting sagittal
        plane" and leaves the user reading a stale stage.
        """
        nonlocal last_percent, last_fraction
        if not progress:
            return
        # Never go backwards. The gating below is what keeps the fraction
        # honest; this is the backstop, so an unanticipated log line can cost a
        # stale label but can never make the bar retreat.
        fraction = max(last_fraction, max(0.0, min(1.0, fraction)))
        percent = int(round(100 * fraction))
        if percent == last_percent and not milestone:
            return
        last_percent, last_fraction = percent, fraction
        progress(fraction, stage)

    report(0.01, "loading and conforming the T1", milestone=True)
    try:
        for chunk in proc.stdout:
            if time.monotonic() > deadline:
                proc.kill()
                raise FastSurferError(
                    f"FastSurfer exceeded its {timeout:.0f}s timeout"
                )
            for line in re.split(r"[\r\n]", chunk):
                line = line.strip()
                if not line:
                    continue
                span = (PLANES_END - PLANES_START) / N_PLANES
                # ⚠️ tqdm redraws are kept OUT of the log. They are one bar
                # rewritten in place ~770 times, and appending them buries the
                # milestones — which are what a failure is actually read from.
                if not _BATCH_RE.search(line):
                    lines.append(line)
                if (m := _PLANE_RE.search(line)):
                    plane, batch = min(plane + 1, N_PLANES), 0.0
                    report(PLANES_START + span * (plane - 1),
                           f"predicting {m.group(1)} plane "
                           f"({plane} of {N_PLANES})",
                           milestone=True)
                elif plane and (m := _BATCH_RE.search(line)):
                    done, total = int(m.group(1)), int(m.group(2))
                    if total:
                        batch = done / total
                        report(PLANES_START + span * (plane - 1 + batch),
                               f"predicting plane {plane} of {N_PLANES} — "
                               f"{done}/{total}")
                elif plane >= N_PLANES and _AGGREGATION_RE.search(line):
                    report(PLANES_END, "aggregating the three views", milestone=True)
                elif plane >= N_PLANES and _SAVING_RE.search(line):
                    report(0.95, "writing the labelled volume", milestone=True)
    finally:
        proc.stdout.close()
        proc.wait()
    return proc.returncode, "\n".join(lines)


#: A machine-wide lock so only one FastSurfer uses the GPU at a time, across every
#: user's app (CNI admin review, 2026-12-03: two at once can run the 16 GB card out
#: of memory). An admin creates it at boot, owned by root and world-readable
#: (``/etc/tmpfiles.d/spectrosurfer.conf``: ``f /run/lock/spectrosurfer-gpu.lock 0644
#: root root -``); it is opened read-only, which is enough for ``flock`` and works
#: under ``fs.protected_regular``. Without the file (the Mac, svid3) nothing waits.
GPU_LOCK_ENV = "SPECTROSURFER_GPU_LOCK"
GPU_LOCK = Path("/run/lock/spectrosurfer-gpu.lock")


@contextlib.contextmanager
def gpu_turn(device: str, progress=None):
    """Hold the machine's GPU lock while a ``cuda`` segmentation runs."""
    lock = Path(os.environ.get(GPU_LOCK_ENV) or GPU_LOCK)
    if not str(device).startswith("cuda") or not lock.is_file():
        yield
        return
    import fcntl
    with open(lock, "rb") as fh:                 # read-only, never O_CREAT
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for the GPU: another segmentation is running ...", flush=True)
            if progress:
                progress(0.0, "waiting for the GPU")
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield                                    # released when fh closes, or the process dies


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
    """Segment ``t1_dir`` (a DICOM series, or a ``.nii``/``.nii.gz`` file) into
    ``out_dir/<scan_id>_seg``. Idempotent.

    ``progress`` is called as ``progress(fraction, stage)`` — the same shape the
    recon uses, so the GUI drives both with one bar.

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

    nifti = stage_t1(Path(t1_dir), sd / f"{scan_id}_T1.nii.gz")
    cmd = [
        str(find_python(home)), str(predict),
        "--t1", str(nifti), "--sid", scan_id, "--sd", str(sd),
        "--device", device,
    ]
    if threads:
        cmd += ["--threads", str(threads)]
    env = dict(os.environ, PYTHONPATH=str(home))
    with gpu_turn(device, progress):
        code, log = _run_streaming(cmd, str(home), env, timeout, progress)
    if code != 0 or not labels.exists():
        tail = "\n".join(log.strip().splitlines()[-15:])
        raise FastSurferError(
            f"FastSurfer failed on {scan_id} (exit {code}).\n{tail}"
        )
    if progress:
        progress(1.0, "segmented")
    return SegmentationResult(labels=labels, reused=False, t1_nifti=nifti)
