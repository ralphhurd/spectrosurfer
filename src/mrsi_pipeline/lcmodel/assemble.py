"""Assemble per-voxel LCModel fits into the study CSV the pipeline consumes.

LCModel writes one ``.csv`` per invocation, and it is **not** the file this
pipeline reads:

* its header starts ``Row, Col`` — the pipeline's parser requires ``Col , Row``
  (:mod:`mrsi_pipeline.io.lcmodel_csv`);
* every row reports position ``1, 1``, because the control file fits one voxel
  at a time (``NDCOLS=NDROWS=1``). **The grid position is not in LCModel's
  output at all** — the caller owns it;
* it carries no FWHM or S/N; those live in the ``.tab``'s ``$$MISC`` block.

So assembly means: take LCModel's metabolite triplets verbatim, discard its
``Row, Col``, prepend the *caller's* ``(col, row)``, and append FWHM/SNR from the
matching ``.tab``.

The MATLAB implementation did this by slicing ten characters off the front of
each line (``lcm1(11:end)``), assuming ``"Row, Col, "`` never changes width.
Here the header is parsed and validated instead.

**Why the column order is dangerous.** ``Col , Row`` and ``Row, Col`` transposed
on a *square* grid produce a mirrored map that is numerically plausible and
silently wrong — the 9×9 ACPC studies cannot detect it. Only a non-square grid
(9×11, ``testcsi_legacy``) fails loudly. Both shapes are therefore in the tests,
and :func:`write_assembled_csv` refuses to emit a header it did not build itself.
"""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..io.config import DENOMINATOR
from .tab import TabResult

#: What LCModel's own per-voxel CSV starts with, in this order.
LCMODEL_LEADING_COLUMNS = ("Row", "Col")

#: What the pipeline's parser requires, in this order. Not the same. See above.
PIPELINE_LEADING_COLUMNS = ("Col ", "Row ")

#: Trailing per-voxel scalars, appended from the .tab's $$MISC block.
FWHM_COLUMN = "FWHM (ppm)"
SNR_COLUMN = "SNR"


def read_voxel_csv(path: str | Path) -> tuple[list[str], list[str]]:
    """Read one LCModel ``.csv`` → ``(metabolite_columns, values)``.

    LCModel's leading ``Row, Col`` pair is validated and dropped: it always holds
    ``1, 1`` and would otherwise be mistaken for a grid position.
    """
    path = Path(path)
    with path.open(newline="") as fh:
        rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError(f"{path.name}: expected a header and one data row")

    header = [c.strip() for c in rows[0]]
    lead = tuple(header[:2])
    if lead != LCMODEL_LEADING_COLUMNS:
        raise ValueError(
            f"{path.name}: expected LCModel's header to start with "
            f"{LCMODEL_LEADING_COLUMNS}; got {lead}. If LCModel's column order "
            f"changed, the assembled Col/Row would be transposed."
        )
    if len(rows) > 2:
        raise ValueError(
            f"{path.name}: {len(rows) - 1} data rows; expected 1 "
            f"(the control file fits one voxel per invocation)"
        )

    values = [c.strip() for c in rows[1]]
    if len(values) != len(header):
        raise ValueError(
            f"{path.name}: {len(values)} values for {len(header)} columns"
        )
    return header[2:], values[2:]


@dataclass
class VoxelFit:
    """One fitted sub-voxel, positioned by the caller rather than by LCModel."""

    col: int
    row: int
    columns: list[str]  # metabolite triplet headers, LCModel's own order
    values: list[str]  # matching values, verbatim (precision preserved)
    fwhm_ppm: float
    snr: float
    #: LCModel's own version string, from the ``.tab`` header. Carried so a
    #: result can say which fitter produced it: versions differ between machines
    #: (6.3-1J, -1N and -1R were all in play across one laptop and one server)
    #: and numbers from different versions are not poolable without checking.
    version: str = ""
    #: LCModel produced no numbers for this sub-voxel. The row is still written
    #: — blank — because the grid must stay a complete rectangle: rows are paired
    #: with anatomy by position, so a missing cell shifts every later voxel onto
    #: the wrong structure with no numerical symptom. Blank values fail the
    #: gates, which is how the voxel actually leaves the analysis.
    failed: bool = False

    @classmethod
    def from_outputs(
        cls, col: int, row: int, csv_path: str | Path, tab: TabResult
    ) -> "VoxelFit":
        """Build from one voxel's ``.csv`` plus its parsed ``.tab``."""
        columns, values = read_voxel_csv(csv_path)
        from .basis_names import canonical_columns, naming_for_output
        naming = naming_for_output(csv_path)          # a foreign basis's names -> ours
        if naming is not None:
            columns = canonical_columns(columns, naming.rename)
        return cls(
            col=int(col), row=int(row), columns=columns, values=values,
            fwhm_ppm=tab.fwhm_ppm, snr=tab.snr, version=tab.version,
        )

    @classmethod
    def unfitted(cls, col: int, row: int) -> "VoxelFit":
        """A placeholder for a sub-voxel LCModel abandoned.

        Carries no columns of its own — the study header is not known until
        every voxel is in — so the blanks are filled against the reference in
        :func:`write_assembled_csv`.
        """
        return cls(col=int(col), row=int(row), columns=[], values=[],
                   fwhm_ppm=math.nan, snr=math.nan, failed=True)



def _metabolites_of(columns: Sequence[str]) -> list[str]:
    """Metabolite names from a header, ignoring the ratio reference.

    Columns arrive as ``<m>, <m> %SD, <m>/<reference>`` triplets. The reference
    is *not* fixed: when a voxel's Cre+PCr fit fails outright, LCModel forms
    ratios against something else and labels them accordingly (``/Cr``). The
    basis is unchanged — only the denominator is — so identity has to be judged
    on the metabolite names alone.
    """
    return [c for i, c in enumerate(columns) if i % 3 == 0]


def _reference_columns(fits: Sequence["VoxelFit"]) -> list[str]:
    """Header to write, preferring one whose ratios are against Cre+PCr.

    Abandoned sub-voxels are skipped: they have no columns, and one of them
    landing first would otherwise define the study header as empty.
    """
    fitted = [f for f in fits if not f.failed]
    if not fitted:
        raise ValueError("every sub-voxel failed to fit; nothing to assemble")
    for fit in fitted:
        if any(c.endswith(f"/{DENOMINATOR}") for c in fit.columns):
            return list(fit.columns)
    return list(fitted[0].columns)


def _harmonise(fit: "VoxelFit", reference: Sequence[str]) -> int:
    """Reconcile one voxel against the study header. Returns 1 if it was rescoped.

    A differing ratio *reference* means this voxel's ratios measure a different
    quantity, so they are blanked rather than written under a header that would
    misdescribe them. Concentrations and %SD are kept: they are still this
    voxel's own numbers, and the 999 %SD on the failed denominator is what makes
    the downstream gate exclude it.

    A differing metabolite *set* is a genuine basis mismatch and still raises.
    """
    if _metabolites_of(fit.columns) != _metabolites_of(reference):
        raise ValueError(
            f"voxel ({fit.col},{fit.row}) reports different metabolites than the "
            f"rest of the study; every voxel must be fitted against the same "
            f"basis set"
        )
    values = list(fit.values)
    for index in range(2, len(values), 3):  # the ratio slot of each triplet
        values[index] = ""
    fit.values = values
    fit.columns = list(reference)
    return 1


def write_assembled_csv(fits: Sequence[VoxelFit], path: str | Path) -> Path:
    """Write the study CSV that :func:`parse_lcmodel_csv` consumes.

    Rows are emitted in the pipeline's canonical raster order — **row-major with
    columns as the inner loop** — matching the ``mask_value`` convention in
    :mod:`mrsi_pipeline.grid.reconcile`.
    """
    path = Path(path)
    if not fits:
        raise ValueError("no fits to assemble")

    reference = _reference_columns(fits)
    rescaled = 0
    for fit in fits:
        if fit.failed:
            # Blank across the whole header rather than through _harmonise,
            # which compares metabolite sets and would read "no metabolites at
            # all" as a basis mismatch.
            fit.columns = list(reference)
            fit.values = [""] * len(reference)
            continue
        if list(fit.columns) != reference:
            rescaled += _harmonise(fit, reference)

    if rescaled:
        # Loud enough to notice, not an error: these voxels fail the denominator
        # gate anyway, but silently blanking numbers would be worse.
        print(f"note: {rescaled} sub-voxel(s) had no usable {DENOMINATOR} fit; "
              f"their ratio columns are blank", file=sys.stderr)

    seen = {(f.col, f.row) for f in fits}
    if len(seen) != len(fits):
        raise ValueError("duplicate (col, row) among the fits")

    # Columns are the inner loop: sort by row, then col.
    ordered = sorted(fits, key=lambda f: (f.row, f.col))

    header = [*PIPELINE_LEADING_COLUMNS, *reference, FWHM_COLUMN, SNR_COLUMN]
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for fit in ordered:
            writer.writerow([
                fit.col, fit.row, *fit.values,
                "" if fit.failed else f"{fit.fwhm_ppm:.6f}",
                "" if fit.failed else f"{fit.snr:.6f}",
            ])
    return path
