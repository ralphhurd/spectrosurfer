"""Reconstruct MRSI sub-voxel FIDs from a GE P-file.

A port of the lab's MATLAB recon (``reference/matlab/``), which is the process
that produced every existing study. The chain is:

    read k-space -> Fermi -> spatial FFT -> combine coils -> back to k-space
    -> four-quadrant zerofill -> inverse FFT -> per-voxel FIDs

The output feeds :mod:`mrsi_pipeline.lcmodel.study`, so a study can be processed
from raw data instead of from an externally produced LCModel CSV
(``docs/recon-plan.md`` §1).
"""

from __future__ import annotations

from .pfile_data import PfileLayout, iter_coil_kspace, read_layout

__all__ = ["PfileLayout", "read_layout", "iter_coil_kspace"]
