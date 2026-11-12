"""Fit every sub-voxel of a study and assemble the result.

This is the loop that turns an array of FIDs into the CSV the pipeline consumes:
for each sub-voxel write a ``.RAW``, run LCModel, then hand the per-voxel
``.csv``/``.tab`` to :mod:`mrsi_pipeline.lcmodel.assemble`.

**Ordering is the contract.** FIDs are taken to be in the pipeline's canonical
raster order — row-major with **columns as the inner loop**, the same convention
as ``mask_value`` (:mod:`mrsi_pipeline.grid.reconcile`) and as
``MRSIGeometry.analyzed_indices``. Position ``i`` in ``fids`` is therefore
``positions(grid)[i]``. Get this wrong and every metabolite lands on the wrong
anatomy, with no numerical symptom — so the count is checked here and the grid
shape is checked against the P-file in the pipeline.

Intermediate files are kept: the ``.RAW`` makes any single fit re-runnable
without repeating the recon, and the ``.CONTROL`` records exactly what produced
it (``docs/recon-plan.md`` §3.7).
"""

from __future__ import annotations

import dataclasses
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ..grid.reconcile import GridSpec
from .assemble import VoxelFit, write_assembled_csv
from .control import LCModelControl
from .raw import write_raw
from .runner import run_control
from .basis_names import read_tab as parse_tab
from .tab import NoConcentrations


def positions(grid: GridSpec) -> list[tuple[int, int]]:
    """``(col, row)`` for every sub-voxel, columns varying fastest."""
    return [
        (col, row)
        for row in range(grid.row_min, grid.row_max + 1)
        for col in range(grid.col_min, grid.col_max + 1)
    ]


def centered_grid(n_cols: int, n_rows: int, center: int) -> GridSpec:
    """A grid of ``n_cols x n_rows`` centred on ``(center, center)``.

    The analysed grid is symmetric about the isocenter, so both counts should be
    odd. Note the isocenter *label* is a recon convention: the 2026-07-24
    re-export moved this study's centre from 16 to 17 without moving any voxel.
    Pass the value matching the export being fitted.
    """
    if n_cols % 2 == 0 or n_rows % 2 == 0:
        raise ValueError(
            f"analysed grid should be odd in both axes to centre on {center}; "
            f"got {n_cols}x{n_rows}"
        )
    return GridSpec(
        col_min=center - n_cols // 2,
        col_max=center + n_cols // 2,
        row_min=center - n_rows // 2,
        row_max=center + n_rows // 2,
    )


@dataclass
class Progress:
    """Reported after each sub-voxel completes."""

    done: int
    total: int
    col: int
    row: int
    seconds: float
    reused: bool = False


def _voxel_stem(scan_id: str, col: int, row: int) -> str:
    return f"{scan_id}_c{col:02d}_r{row:02d}"


@dataclass(frozen=True)
class FailedFit:
    """A sub-voxel LCModel would not fit, and what it said about why.

    Recorded rather than raised. A study is ~99 independent fits, and the
    corner sub-voxels are the most point-spread-contaminated of them, so one
    refusing to converge is a voxel to exclude — not a reason to throw away the
    other 98. It is excluded from the assembled CSV and reported, so the
    exclusion is never silent.
    """

    col: int
    row: int
    reason: str


def _fit_one(
    fid: np.ndarray,
    col: int,
    row: int,
    *,
    scan_id: str,
    template: LCModelControl,
    fits_dir: Path,
    binary: str | Path | None,
    keep_ps: bool,
    reuse_existing: bool,
) -> tuple[VoxelFit | FailedFit, bool]:
    stem = _voxel_stem(scan_id, col, row)
    raw_path = fits_dir / f"{stem}.RAW"
    tab_path = fits_dir / f"{stem}.tab"
    csv_path = fits_dir / f"{stem}.csv"
    ps_path = fits_dir / f"{stem}.PS" if keep_ps else None

    def read(reused: bool) -> tuple[VoxelFit | FailedFit, bool]:
        try:
            return VoxelFit.from_outputs(col, row, csv_path,
                                         parse_tab(tab_path)), reused
        except NoConcentrations as exc:
            # LCModel abandoned this voxel. Every other ValueError still
            # propagates: an unparsable row means the format moved, which is a
            # bug and must not be demoted to one skipped sub-voxel.
            return FailedFit(col, row, str(exc)), reused

    if reuse_existing and tab_path.exists() and csv_path.exists():
        return read(True)

    write_raw(raw_path, fid, stem)
    control = dataclasses.replace(
        template,
        raw=raw_path,
        tab=tab_path,
        csv=csv_path,
        ps=ps_path,
        title=f"{scan_id} col={col} row={row}",
    )
    control.write(fits_dir / f"{stem}.CONTROL")
    run_control(control, binary=binary)
    return read(False)


def fit_grid(
    fids: np.ndarray,
    grid: GridSpec,
    template: LCModelControl,
    out_dir: str | Path,
    *,
    scan_id: str = "scan",
    binary: str | Path | None = None,
    workers: int = 1,
    reuse_existing: bool = False,
    keep_ps: bool = False,
    progress: Callable[[Progress], None] | None = None,
    failures: list[FailedFit] | None = None,
    skip: np.ndarray | None = None,
) -> list[VoxelFit]:
    """Fit every sub-voxel in ``fids`` and return the results.

    ``template`` supplies the basis and fit settings; its ``raw``/``tab``/``csv``
    /``ps``/``title`` are replaced per sub-voxel.

    ``reuse_existing`` skips sub-voxels whose ``.tab`` and ``.csv`` are already
    present, which makes an interrupted run resumable — at a few seconds per
    sub-voxel a full grid is minutes, and repeating it to recover from one
    failure is wasteful.

    ``workers`` > 1 fits sub-voxels concurrently. Each run already gets its own
    scratch directory (LCModel drops ``fort.*`` files in the working directory),
    and sub-voxels are independent, so results do not depend on the worker count.

    ``skip`` is a boolean mask of sub-voxels known to be unusable BEFORE any
    fitting -- residual water sitting on its suppression null, so ECC phased
    them against nothing. They are not fitted at all (there is nothing to
    learn) and come back as blank placeholders, exactly like a fit LCModel
    abandons. Same reasoning: the grid must stay a complete rectangle.

    Sub-voxels LCModel refuses to fit come back as **blank placeholders** and
    are appended to ``failures`` when a list is given. The grid stays a complete
    rectangle either way — that is a correctness requirement, not tidiness —
    while the blanks fail the gates and so leave the analysis. Pass ``failures``
    to find out which voxels those were, and report it: a dropped voxel nobody
    mentions is worse than the crash this replaced.
    """
    fids = np.asarray(fids)
    if fids.ndim != 2:
        raise ValueError(f"fids must be (n_voxels, n_points); got {fids.shape}")

    coords = positions(grid)
    if len(fids) != len(coords):
        raise ValueError(
            f"{len(fids)} FIDs but the grid holds {len(coords)} sub-voxels "
            f"({grid.n_cols}x{grid.n_rows}); refusing to guess the pairing"
        )

    out_dir = Path(out_dir)
    fits_dir = out_dir / f"{scan_id}_fits"
    fits_dir.mkdir(parents=True, exist_ok=True)

    total = len(coords)
    done = 0

    def work(item):
        index, (col, row) = item
        started = time.monotonic()
        if skip is not None and skip[index]:
            return (FailedFit(col, row, "residual water on its suppression "
                                        "null; ECC had no phase reference"),
                    Progress(0, total, col, row, 0.0, False))
        fit, reused = _fit_one(
            fids[index], col, row,
            scan_id=scan_id, template=template, fits_dir=fits_dir,
            binary=binary, keep_ps=keep_ps, reuse_existing=reuse_existing,
        )
        return fit, Progress(0, total, col, row, time.monotonic() - started, reused)

    results: list[VoxelFit] = []

    def record(fit: VoxelFit | FailedFit) -> None:
        if isinstance(fit, FailedFit):
            if failures is not None:
                failures.append(fit)
            # ⚠️ A BLANK ROW, not a missing one. Dropping the voxel from the
            # list leaves a hole in the grid, and derive_grid rightly refuses a
            # grid that is not a complete rectangle — position is what pairs a
            # row with its anatomy, so a hole would misalign everything after
            # it. The placeholder keeps the rectangle and fails the gates.
            results.append(VoxelFit.unfitted(fit.col, fit.row))
            return
        results.append(fit)

    items = list(enumerate(coords))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            iterator = pool.map(work, items)
            for fit, prog in iterator:
                done += 1
                record(fit)
                if progress:
                    progress(dataclasses.replace(prog, done=done))
    else:
        for item in items:
            fit, prog = work(item)
            done += 1
            record(fit)
            if progress:
                progress(dataclasses.replace(prog, done=done))

    return results


def fit_study(
    fids: np.ndarray,
    grid: GridSpec,
    template: LCModelControl,
    out_dir: str | Path,
    *,
    scan_id: str = "scan",
    csv_name: str | None = None,
    **kwargs,
) -> Path:
    """Fit a whole study and write the assembled CSV. Returns its path.

    The output is named ``<scan_id>_r_subcort.csv`` by default — the convention
    :func:`mrsi_pipeline.io.config.resolve_csv_path` already discovers, so the
    result drops into a study directory and the rest of the pipeline runs
    unchanged.
    """
    fits = fit_grid(fids, grid, template, out_dir, scan_id=scan_id, **kwargs)
    out_dir = Path(out_dir)
    name = csv_name or f"{scan_id}_r_subcort.csv"
    return write_assembled_csv(fits, out_dir / name)


def summarize(fits: Sequence[VoxelFit]) -> str:
    """One-line QC summary of a fitted grid.

    Counts sub-voxels that were actually fitted. Blank placeholders carry NaN
    FWHM and S/N by construction, so including them would both overstate the
    count and report them as "without $$MISC" — a real diagnostic for a fit
    that happened, and noise for one that did not.
    """
    fits = [f for f in fits if not f.failed]
    if not fits:
        return "no sub-voxels fitted"
    fwhm = np.array([f.fwhm_ppm for f in fits], dtype=float)
    snr = np.array([f.snr for f in fits], dtype=float)
    finite = np.isfinite(fwhm)
    return (
        f"{len(fits)} sub-voxels | "
        f"FWHM {np.nanmedian(fwhm):.3f} ppm "
        f"({np.nanmin(fwhm):.3f}-{np.nanmax(fwhm):.3f}) | "
        f"S/N {np.nanmedian(snr):.0f} "
        f"({np.nanmin(snr):.0f}-{np.nanmax(snr):.0f})"
        + ("" if finite.all() else f" | {(~finite).sum()} without $$MISC")
    )
