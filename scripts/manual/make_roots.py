"""Permitted-only data and output roots for the screenshots, under WORK.

* ``WORK/data/<study>``: symlinks to the raw studies (only read).
* ``WORK/out``: the permitted studies' outputs as **APFS clones** (``cp -c``).
  A clone costs no space, and writing into it never touches GUI_output.
  Do not swap this for ``rsync --link-dest``: hard links share the inode, so
  any in-place write into the copy rewrites the real output.

The GRE map folders (``<study>_megre/``) and backups are skipped.
"""
import shutil
import subprocess

from _common import DATA_ROOT, GUI_OUTPUT, PERMITTED, ROOT_DATA, ROOT_OUT, SIMS, SIMS_ROOT

for d in (ROOT_DATA, ROOT_OUT):
    if d.exists():
        shutil.rmtree(d)        # only ever our own scratch copy: symlinks and clones
    d.mkdir(parents=True)

for study, exam in PERMITTED.items():
    src = DATA_ROOT / study
    exams = [d for d in src.iterdir() if d.is_dir() and d.name.isdigit()]
    if len(exams) > 1:
        # Several exam folders (testcsi54: 34635 + 34636) make the study ambiguous at
        # its own level; mirror only the exam the outputs come from, as real folders
        # with linked files (Path.rglob does not follow a nested folder symlink).
        for f in (src / exam).rglob("*"):
            dst = ROOT_DATA / study / exam / f.relative_to(src / exam)
            if f.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(f)
    else:
        (ROOT_DATA / study).symlink_to(src)
# The sims keep their container layout (mrsi_sims/<study> beside truth/), which is
# how the browser finds them and their ground-truth labels.
(ROOT_DATA / SIMS_ROOT.name).mkdir()
for name in (*SIMS, "truth", "README.md"):
    (ROOT_DATA / SIMS_ROOT.name / name).symlink_to(SIMS_ROOT / name)

prefixes = ([f"{s}_" for s in (*PERMITTED, *SIMS)]
            + [f"{e}_figures" for e in (*PERMITTED.values(), *SIMS.values())])
n = 0
for entry in sorted(GUI_OUTPUT.iterdir()):
    name = entry.name
    if entry.is_dir() and name.endswith("_megre"):
        continue
    if not any(name.startswith(p) or name == p for p in prefixes):
        continue
    subprocess.run(["cp", "-c", "-R", str(entry), str(ROOT_OUT / name)], check=True)
    n += 1
print(f"{len(PERMITTED)} studies + {len(SIMS)} sim linked under {ROOT_DATA}; "
      f"{n} output entries cloned to {ROOT_OUT}")
