"""Workspaces: where a run reads raw studies and writes its outputs (RH, 2026-12-02).

Three, shared by the web app and the desktop GUI:

* **Common**  -- common raw data -> common outputs: the agreed fits everyone sees, the
  only trees that are ever synced;
* **Scratch** -- common raw data -> your private outputs: experiments with recon and
  fitting choices on the cohort, which never touch the agreed fits;
* **Private** -- your private raw data -> the same private outputs: your own studies.

The private root holds ``MRS_data/``, ``scratch/GUI_output/`` and ``private/GUI_output/``.
Scratch and Private have separate output folders (CNI admin review, 2026-12-03): a
study is keyed only by its folder name, so a Private study named like a Common one
would otherwise mix its fits, segmentation and SVS anchor with the Scratch
experiments on the Common data, and promotion could carry Private-data results into
the common tree. Nothing goes from Private input to the common outputs: others could
not open the raw data behind them.

A scratch result worth keeping is **promoted**. :func:`promote` copies one study's
outputs into the common tree, backing up whatever it replaces and logging who
promoted what and when. Nothing is ever deleted.
"""
from __future__ import annotations

import contextlib
import getpass
import json
import os
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

COMMON, SCRATCH, PRIVATE = "common", "scratch", "private"
LABELS = {COMMON: "Common", SCRATCH: "Scratch", PRIVATE: "Private"}
#: Where each workspace's jobs write, in words (the web header and the GUI say it).
WRITES_TO = {COMMON: "the common outputs (shared with everyone)",
             SCRATCH: "your scratch outputs", PRIVATE: "your private outputs"}
#: The desktop default private root: outside ~/Desktop/GUI_output, so no output sync
#: ever picks it up.
LOCAL_PRIVATE_ROOT = Path.home() / "Desktop" / "MRS_scratch"


@dataclass(frozen=True)
class Workspace:
    name: str                          # COMMON | SCRATCH | PRIVATE
    data_root: Path | None
    output_root: Path
    #: The common output tree, for Scratch: its fits are shown beside yours, its
    #: segmentations are reused, and promotion copies into it. None for Common.
    baseline_root: Path | None = None

    @property
    def label(self) -> str:
        return LABELS.get(self.name, self.name)

    @property
    def writes_to(self) -> str:
        return WRITES_TO.get(self.name, str(self.output_root))

    @property
    def can_promote(self) -> bool:
        return self.name == SCRATCH and self.baseline_root is not None


def private_dirs(private_root: Path) -> tuple[Path, Path, Path]:
    """``(MRS_data, scratch outputs, private outputs)`` under the private root."""
    root = Path(private_root).expanduser()
    return root / "MRS_data", root / "scratch" / "GUI_output", root / "private" / "GUI_output"


def _migrate_shared_output(root: Path) -> None:
    """Before 2026-12-03 Scratch and Private shared ``<root>/GUI_output``.

    An empty one is removed; one with results becomes the Scratch outputs (most of
    what was fitted there were experiments on the common data), unless Scratch
    already has outputs, when it is left where it is for the user to sort out.
    """
    old = root / "GUI_output"
    if not old.is_dir():
        return
    if not any(old.iterdir()):
        old.rmdir()
        return
    _data, scratch, _private = private_dirs(root)
    if not scratch.exists():
        scratch.parent.mkdir(exist_ok=True)
        old.rename(scratch)


def ensure_private(private_root: Path) -> Path:
    """Create the private root and its two folders; keep the root owner-only.

    On a shared server others could otherwise read someone's experiments (outputs
    include brain images). The root is created 0700 and refused if group or others
    can enter it, as for the web app's socket folder.
    """
    root = Path(private_root).expanduser().absolute()
    if not root.exists():
        root.mkdir(mode=0o700, parents=True)
        os.chmod(root, 0o700)
    mode = stat.S_IMODE(root.stat().st_mode)
    if mode & 0o077:
        raise SystemExit(
            f"error: {root} is accessible to other users (mode {mode:o}); a private "
            f"workspace must be private.\n  chmod 700 {root}")
    _migrate_shared_output(root)
    for d in private_dirs(root):
        d.mkdir(parents=True, exist_ok=True)
    return root


def workspaces(common_data: Path | None, common_out: Path,
               private_root: Path | None) -> list[Workspace]:
    """The workspaces to offer: Common alone without a private root, else all three."""
    common_out = Path(common_out).expanduser()
    common_data = Path(common_data).expanduser() if common_data else None
    out = [Workspace(COMMON, common_data, common_out)]
    if private_root is None:
        return out
    pdata, sout, pout = private_dirs(private_root)
    out.append(Workspace(SCRATCH, common_data, sout, baseline_root=common_out))
    out.append(Workspace(PRIVATE, pdata, pout))
    return out


def login_name() -> str:
    """The account running this process (not ``$USER``, which a service may not set)."""
    try:
        import pwd
        return pwd.getpwuid(os.getuid()).pw_name
    except (ImportError, KeyError):
        return getpass.getuser()


# --- one writer per common study ----------------------------------------------

class StudyBusy(RuntimeError):
    """Another user's job is writing this common study."""


LOCK_DIR = ".locks"


def lock_study(out_root: Path, base: str, what: str = ""):
    """Take ``<out_root>/.locks/<base>.lock`` for one job, or raise :class:`StudyBusy`.

    Each person's app runs one job at a time, but nothing stopped two people fitting
    the same common study together, both writing its ``<base>_*`` files (CNI admin
    review, 2026-12-03). Returns the open lock file: the lock is held until it is
    closed, or the process dies. Whoever holds it is written inside, so the second
    person is told who is fitting and since when.
    """
    import fcntl
    d = Path(out_root) / LOCK_DIR
    d.mkdir(exist_ok=True)
    path = d / f"{base}.lock"
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
        writable = True
    except PermissionError:                      # someone else's file, no write: lock only
        fd, writable = os.open(path, os.O_RDONLY), False
    fh = os.fdopen(fd, "r+b" if writable else "rb")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.seek(0)
        holder = fh.read().decode(errors="replace").strip() or "another user"
        fh.close()
        raise StudyBusy(f"{base} is being written by {holder}. Try again when that job "
                        f"is done.") from None
    if writable:
        fh.seek(0)
        fh.truncate()
        fh.write(f"{login_name()} (since {time.strftime('%Y-%m-%d %H:%M')}"
                 f"{': ' + what if what else ''})".encode())
        fh.flush()
    return fh


# --- promotion ---------------------------------------------------------------

def _owned(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name.startswith(p + "_") or name.startswith(p + ".") for p in prefixes)


def study_outputs(out_root: Path, base: str, figures_dir: str | None = None,
                  exam: str | None = None) -> list[Path]:
    """Every output of study ``base`` under ``out_root``, as files.

    Top-level files and folders named ``<base>_*`` (fits, regions, segmentation, SVS),
    and in ``<figures_dir>`` (and its ``editable/``) the files named for the study or
    its exam. The same naming the study page and the zip bundle rely on.
    """
    out_root = Path(out_root)
    files: list[Path] = []
    for p in sorted(out_root.glob(f"{base}_*")) + sorted(out_root.glob(f"{base}.*")):
        if p.name.startswith("_"):
            continue
        if p.is_dir():
            if p.name.endswith("_figures"):
                continue
            files += [f for f in sorted(p.rglob("*")) if f.is_file()]
        elif p.is_file():
            files.append(p)
    if figures_dir:
        prefixes = tuple(x for x in (base, exam) if x)
        fd = out_root / figures_dir
        for sub in (fd, fd / "editable"):
            if sub.is_dir():
                files += [f for f in sorted(sub.iterdir()) if f.is_file() and _owned(f.name, prefixes)]
    return list(dict.fromkeys(files))


@dataclass
class PromotionPlan:
    base: str
    copies: list[tuple[Path, Path]] = field(default_factory=list)   # (source, target)
    #: Scans whose scratch reference was the common fit itself: not copied (in the
    #: common tree it would compare the agreed fit with itself), and their delta
    #: columns are cleared in the promoted copy.
    skipped_references: list[str] = field(default_factory=list)

    @property
    def replaced(self) -> list[Path]:
        return [t for _s, t in self.copies if t.exists()]

    @property
    def new(self) -> list[Path]:
        return [t for _s, t in self.copies if not t.exists()]


def _points_at(f: Path, tree: Path) -> bool:
    """Is ``f`` a ``<scan>_reference.json`` whose reference lives in ``tree``?"""
    if not f.name.endswith("_reference.json"):
        return False
    try:
        root = json.loads(f.read_text()).get("root")
    except (OSError, ValueError):
        return False
    return bool(root) and Path(root).resolve() == Path(tree).resolve()


def plan_promotion(base: str, src_out: Path, dst_out: Path, figures_dir: str | None = None,
                   exam: str | None = None) -> PromotionPlan:
    """What promoting ``base`` from ``src_out`` into ``dst_out`` would copy and replace."""
    src_out, dst_out = Path(src_out), Path(dst_out)
    plan = PromotionPlan(base)
    for f in study_outputs(src_out, base, figures_dir, exam):
        if f.name == f"{base}_promotions.json":       # the common tree's own log
            continue
        if _points_at(f, dst_out):
            plan.skipped_references.append(f.name[: -len("_reference.json")])
            continue
        plan.copies.append((f, dst_out / f.relative_to(src_out)))
    return plan


def _replace_file(src: Path, dst: Path) -> None:
    """Put a copy of ``src`` at ``dst`` without needing to own ``dst``.

    On a shared tree the common file being replaced is often someone else's. Copying
    over it (``shutil.copy2``) writes the contents and then fails setting the times,
    which only the owner may do, so a promotion stopped half done (the CNI admins' review,
    2026-12-03). A temporary file beside the target, renamed over it, needs only
    write access to the folder; it is the promoter's own, so the source's times can
    be kept, and it picks up the folder's default ACL.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dst.name}.", dir=dst.parent)
    try:
        # mkstemp makes 0600; under a default ACL that would set the mask to ---
        # and shut the other users out, so open the group class first.
        os.fchmod(fd, 0o664)
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out)
        st = os.stat(src)
        os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(tmp, dst)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def promote(base: str, src_out: Path, dst_out: Path, figures_dir: str | None = None,
            exam: str | None = None, *, user: str | None = None, note: str = "") -> dict:
    """Copy study ``base``'s outputs into the common tree; back up what they replace.

    Replaced files go to ``<dst_out>/_backup_<date>_promote_<base>[_n]/`` at their own
    relative paths first. The promotion is appended to ``<dst_out>/<base>_promotions.json``.
    Nothing in ``dst_out`` is deleted. Returns the log entry.
    """
    from . import __version__
    src_out, dst_out = Path(src_out), Path(dst_out)
    plan = plan_promotion(base, src_out, dst_out, figures_dir, exam)
    if not plan.copies:
        raise ValueError(f"no outputs of {base} in {src_out}")
    stamp = time.strftime("%Y-%m-%d")
    backup = None
    replaced = plan.replaced            # before copying: afterwards every target exists
    if replaced:
        backup = dst_out / f"_backup_{stamp}_promote_{base}"
        n = 2
        while backup.exists():
            backup = dst_out / f"_backup_{stamp}_promote_{base}_{n}"
            n += 1
        for t in replaced:
            b = backup / t.relative_to(dst_out)
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(t, b)
    for s, t in plan.copies:
        _replace_file(s, t)
    if plan.skipped_references:
        from .quant.reference import clear_reference
        for scan in plan.skipped_references:
            clear_reference(dst_out, scan)
    entry = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "user": user or login_name(),
             "from": str(src_out), "files": len(plan.copies), "replaced": len(replaced),
             "backup": backup.name if backup else None, "pipeline_version": __version__,
             "note": note}
    log = dst_out / f"{base}_promotions.json"
    history = json.loads(log.read_text()) if log.is_file() else []
    history.append(entry)
    log.write_text(json.dumps(history, indent=1))
    return entry
