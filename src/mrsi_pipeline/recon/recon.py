"""End-to-end recon: GE P-file to per-sub-voxel FIDs.

Chain, in the MATLAB's order::

    per coil:  read k-space -> Fermi -> spatial FFT -> phase-align, weight
    combined:  -> back to k-space -> quadrant zerofill -> inverse FFT
    output:    -> extract the analysed grid, in raster order

Coils are streamed. The combination accumulates, so memory stays at roughly one
channel's image volume no matter how many channels the file holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..grid.reconcile import GridSpec
from ..imaging.pfile import MRSIGeometry, read_mrsi_geometry
from .combine import CoilAccumulator
from .fermi import apply_fermi
from .pfile_data import PfileLayout, iter_coil_kspace, read_layout
from .spatial import kspace_to_image, zerofill_image


@dataclass
class ReconResult:
    """Recon output plus the provenance needed to interpret it."""

    #: Full zero-filled volume, ``(size, size, points)``.
    volume: np.ndarray
    geometry: MRSIGeometry
    layout: PfileLayout
    fermi: bool
    fermi_legacy: bool

    @property
    def zerofill(self) -> int:
        return self.volume.shape[0]

    def analysed_grid(self, center: int | None = None) -> GridSpec:
        """The analysed sub-grid, sized from the PRESS box (``analyzed_shape``).

        ``center`` defaults to the geometry's own isocenter index. Note the
        *label* is a recon convention that has changed once already (16 -> 17 in
        the 2026-07-24 re-export); pass it explicitly to match a given export.
        """
        n_cols, n_rows = self.geometry.analyzed_shape()
        ci = self.geometry.center_index if center is None else center
        return GridSpec(
            col_min=ci - n_cols // 2, col_max=ci + n_cols // 2,
            row_min=ci - n_rows // 2, row_max=ci + n_rows // 2,
        )

    def voxel(self, ix: int, iy: int) -> np.ndarray:
        """One sub-voxel's FID, by 1-based grid index (as the labels read)."""
        return self.volume[ix - 1, iy - 1]

    def fids(self, grid: GridSpec | None = None) -> np.ndarray:
        """Analysed sub-voxel FIDs as ``(n_voxels, points)``, raster order.

        Columns vary fastest — the order
        :func:`mrsi_pipeline.lcmodel.study.fit_grid` expects, and the same
        convention as ``mask_value``.
        """
        grid = grid or self.analysed_grid()
        return np.array([
            self.voxel(col, row)
            for row in range(grid.row_min, grid.row_max + 1)
            for col in range(grid.col_min, grid.col_max + 1)
        ])


def reconstruct(
    pfile: str | Path,
    *,
    fermi: bool = False,
    fermi_legacy: bool = True,
    fermi_cutoff: float | None = None,
    zerofill: int | None = None,
) -> ReconResult:
    """Reconstruct a P-file into a zero-filled sub-voxel volume.

    ``fermi`` defaults **off** per ``docs/recon-plan.md`` §3.4 — it costs ~3.7x
    in effective independent samples. Enable it with ``fermi_legacy=True`` (the
    default) to reproduce a legacy study, which used the filter in its
    as-written, buggy form; see :mod:`mrsi_pipeline.recon.fermi`.
    """
    pfile = Path(pfile)
    layout = read_layout(pfile)
    geometry = read_mrsi_geometry(pfile)
    size = zerofill or geometry.zerofill

    accumulator: CoilAccumulator | None = None
    for _, kspace in iter_coil_kspace(pfile, layout):
        if fermi:
            kspace = apply_fermi(kspace, cutoff=fermi_cutoff, legacy=fermi_legacy)
        image = kspace_to_image(kspace)
        if accumulator is None:
            accumulator = CoilAccumulator(shape=image.shape, dtype=image.dtype)
        accumulator.add(image)

    if accumulator is None:
        raise ValueError(f"{pfile.name}: no coil data")

    volume = zerofill_image(accumulator.result(), size)
    return ReconResult(
        volume=volume, geometry=geometry, layout=layout,
        fermi=fermi, fermi_legacy=fermi_legacy,
    )
