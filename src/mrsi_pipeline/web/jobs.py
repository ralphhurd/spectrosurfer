"""Run the pipeline CLIs from the web app, one job at a time, with a live log.

A job is a high-level task (segment a study, fit an acquisition set) that expands
into a sequence of CLI **subprocess** steps -- the same console scripts the
desktop GUI drives (``mrsi-segment``/``mrsi-recon``/``mrsi-svs``), in the same
order (``ui/recon_tab.py:_run_acquisitions``). Subprocessing (rather than the
desktop's in-process ``_ReconWorker``) keeps a run isolated from the server and
lets its combined stdout/stderr stream to the browser line by line.

Config (LCModel/basis/FastSurfer) is inherited from the server's environment, so
the operator sets ``MRSI_BASIS`` / ``LCMODEL_BINARY`` / ``FASTSURFER_HOME`` once
before launching ``mrsi-web`` and every job sees them.
"""
from __future__ import annotations

import asyncio
import itertools
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..segmentation.fastsurfer import SEG_RELPATH


def truth_labels(study_dir: Path | None, base: str) -> Path | None:
    """A simulated study's ground-truth labels, if ``study_dir`` is one.

    The simulations keep their truth beside the studies, never inside them
    (``mrsi_sims/truth/<study>/labels.nii.gz``, with ``mask.mgz`` beside it for
    the sulcal CSF; see ``synthetic/study.py``). For a sim those labels ARE the
    segmentation -- FastSurfer on the synthetic T1 would only approximate them.
    """
    if study_dir is None:
        return None
    p = Path(study_dir).parent / "truth" / base / "labels.nii.gz"
    return p if p.is_file() else None


def labels_path(output_root: Path, base: str, study_dir: Path | None = None) -> Path | None:
    """The study's labelled volume: a sim's ground truth, else the cached
    FastSurfer segmentation, if either exists."""
    truth = truth_labels(study_dir, base)
    if truth is not None:
        return truth
    p = Path(output_root) / f"{base}_seg" / base / SEG_RELPATH
    return p if p.is_file() else None


def _resolve(program: str) -> str:
    """The console script next to the running interpreter (the app's venv), else PATH."""
    if Path(program).is_absolute() and Path(program).exists():
        return program
    cand = Path(sys.executable).with_name(program)
    if cand.exists():
        return str(cand)
    found = shutil.which(program)
    if found:
        return found
    raise FileNotFoundError(f"{program} not found next to {sys.executable} or on PATH")


def seed_svs_anchor(base: str, common_root: Path, out_root: Path) -> list[Path]:
    """Scratch: copy the common tree's single-voxel anchor files when scratch has none.

    The MRSI mM estimate (``conc_mM_est``) is anchored to the session's SVS tCr, read
    from the same output tree (quant/anchor.py). A scratch MRSI fit would otherwise
    have no mM, and so nothing to compare with the agreed fit. Only the small
    top-level ``<base>_svs*`` tables are copied, never over a scratch file.
    """
    common_root, out_root = Path(common_root), Path(out_root)
    if (out_root / f"{base}_svs_results.csv").is_file():
        return []
    copied = []
    for f in sorted(common_root.glob(f"{base}_svs*")):
        t = out_root / f.name
        if f.is_file() and not t.exists():
            out_root.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
            copied.append(t)
    return copied


@dataclass
class Step:
    label: str
    program: str
    argv: list[str]


def segment_steps(base: str, study_dir: Path, out_root: Path, *,
                  device: str = "cpu", fastsurfer: str | None = None,
                  resegment: bool = False) -> list[Step]:
    argv = ["--data-dir", str(study_dir), "--segment-only",
            "--out-dir", str(out_root), "--scan-id", base, "--device", device]
    if fastsurfer:
        argv += ["--fastsurfer", fastsurfer]
    # Without --resegment the CLI reuses an existing labelled volume and returns
    # at once; "Re-segment" must actually re-run FastSurfer, so force it.
    if resegment:
        argv.append("--resegment")
    return [Step("segment (FastSurfer)", "mrsi-segment", argv)]


def fit_steps(base: str, study_dir: Path, out_root: Path,
              idents: list[str], do_svs: bool, *, workers: int | None = None,
              baseline_root: Path | None = None) -> list[Step]:
    """Per ident: project the one segmentation onto its grid, then recon+fit.

    Mirrors ``ui/recon_tab.py:_run_acquisitions`` / ``_project_argv``. Staging is
    done here (Python) so the per-series subprocesses point at the staged tree,
    exactly as the desktop does.
    """
    steps: list[Step] = []
    labels = labels_path(out_root, base, study_dir)
    if labels is None and baseline_root is not None:
        # Scratch: reuse the common tree's segmentation (read only) rather than
        # re-running FastSurfer for every experiment.
        labels = labels_path(baseline_root, base, study_dir)
    if baseline_root is not None and idents and not do_svs:
        seed_svs_anchor(base, baseline_root, out_root)
    if idents:
        from ..io.sources import acquisition_scan_id, resolve_data_dir, staged_mrsi_pfiles

        _study, staged, _ = resolve_data_dir(study_dir)
        pmap = dict(staged_mrsi_pfiles(staged))
        for ident in idents:
            pfile = pmap.get(ident)
            if pfile is None:
                continue
            # The same rule as the desktop: series-less for a one-MRSI study, and
            # an acquisition already fitted keeps its name. (This always added the
            # suffix, so a browser fit and a desktop fit of one MRSI differed.)
            sid = acquisition_scan_id(base, ident, pfile, single=len(pmap) == 1,
                                      out_root=out_root)
            if labels is not None:
                steps.append(Step(
                    f"project {ident}", "mrsi-segment",
                    ["--data-dir", str(staged), "--pfile", str(pfile),
                     "--labels", str(labels), "--scan-id", sid, "--out-dir", str(out_root)]))
            steps.append(Step(
                f"recon + fit {ident}", "mrsi-recon",
                ["--data-dir", str(staged), "--pfile", str(pfile),
                 "--scan-id", sid, "--out-dir", str(out_root)]
                + (["--workers", str(workers)] if workers else [])))
    if do_svs:
        argv = ["--data-dir", str(study_dir), "--out-dir", str(out_root)]
        if labels is None:  # no tissue fractions → tCr ratios only
            argv.append("--no-water-scale")
        else:               # named explicitly: a sim's truth is not in the seg cache
            argv += ["--labels", str(labels)]
        steps.append(Step("single-voxel fit", "mrsi-svs", argv))
    return steps


@dataclass
class Job:
    id: str
    kind: str                       # "segment" | "fit"
    base: str
    title: str
    workspace: str = ""             # the workspace it writes into ("" = single app)
    #: The shared output tree it writes, when other people's apps write it too
    #: (Common on a multi-user server): the job holds that study's lock there.
    lock_root: Path | None = None
    state: str = "queued"           # queued | running | done | failed
    log: list[str] = field(default_factory=list)
    returncode: int | None = None
    created: float = field(default_factory=time.time)
    build: object = None            # callable() -> list[Step], run in the worker

    def snapshot(self) -> dict:
        return {"id": self.id, "kind": self.kind, "base": self.base, "workspace": self.workspace,
                "title": self.title, "state": self.state,
                "returncode": self.returncode, "lines": len(self.log)}


class JobManager:
    """In-memory FIFO queue with a single worker. One heavy job at a time."""

    def __init__(self, data_root: Path | None, output_root: Path) -> None:
        self.data_root = Path(data_root) if data_root else None
        self.output_root = Path(output_root)
        self.jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._ids = itertools.count(1)
        self._queue: asyncio.Queue[str] | None = None
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if self._task is None:
            self._queue = asyncio.Queue()
            self._task = asyncio.create_task(self._worker())

    def submit(self, job: Job) -> Job:
        self.jobs[job.id] = job
        self._order.append(job.id)
        assert self._queue is not None, "JobManager.start() not called"
        self._queue.put_nowait(job.id)
        return job

    def new_id(self) -> str:
        return f"job{next(self._ids)}"

    def recent(self, limit: int = 25) -> list[Job]:
        return [self.jobs[i] for i in reversed(self._order[-limit:])]

    def active(self) -> list[Job]:
        """Queued and running jobs, in the order they will run (running first)."""
        return [self.jobs[i] for i in self._order
                if self.jobs[i].state in ("queued", "running")]

    def ahead_of(self, job: Job) -> list[Job]:
        """The jobs that must finish before ``job`` starts (empty once it runs)."""
        if job.state != "queued":
            return []
        out = []
        for j in self.active():
            if j.id == job.id:
                break
            out.append(j)
        return out

    async def _worker(self) -> None:
        assert self._queue is not None
        while True:
            jid = await self._queue.get()
            await self._run(self.jobs[jid])

    async def _run(self, job: Job) -> None:
        job.state = "running"
        job.log.append(f"# {job.title}")
        lock = None
        if job.lock_root is not None:
            from ..workspaces import StudyBusy, lock_study
            try:
                lock = lock_study(job.lock_root, job.base, job.title)
            except StudyBusy as exc:
                job.log.append(f"not started: {exc}")
                job.state = "failed"
                job.returncode = -1
                return
        try:
            await self._run_steps(job)
        finally:
            if lock is not None:
                lock.close()

    async def _run_steps(self, job: Job) -> None:
        try:
            steps: list[Step] = await asyncio.to_thread(job.build)
        except Exception as exc:  # staging/discovery can fail on a bad source
            job.log.append(f"error: {exc}")
            job.state = "failed"
            job.returncode = -1
            return
        if not steps:
            job.log.append("nothing to do (no matching acquisitions).")
            job.state = "done"
            job.returncode = 0
            return
        for step in steps:
            job.log.append(f"$ {step.program} {' '.join(step.argv)}   # {step.label}")
            rc = await self._exec(job, step)
            if rc != 0:
                job.log.append(f"— {step.label} failed (exit {rc})")
                job.state = "failed"
                job.returncode = rc
                return
        job.state = "done"
        job.returncode = 0
        job.log.append("✓ done")

    async def _exec(self, job: Job, step: Step) -> int:
        try:
            exe = _resolve(step.program)
        except FileNotFoundError as exc:
            job.log.append(str(exc))
            return 127
        proc = await asyncio.create_subprocess_exec(
            exe, *step.argv, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT, env=os.environ.copy())
        assert proc.stdout is not None
        async for raw in proc.stdout:
            job.log.append(raw.decode(errors="replace").rstrip("\n"))
        await proc.wait()
        return proc.returncode or 0
