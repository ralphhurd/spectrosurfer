"""Driving LCModel: writing its inputs and parsing its outputs.

The pipeline historically consumed an LCModel CSV produced elsewhere. This
subpackage produces that CSV instead, so a study can be fitted from FIDs without
depending on a derived file whose provenance cannot be checked.

The LCModel binary and ``.basis`` are treated as *configuration* (one per
platform / protocol), not as per-study inputs. See ``docs/recon-plan.md`` §3.6.
"""

from __future__ import annotations

from .assemble import VoxelFit, read_voxel_csv, write_assembled_csv
from .control import LCModelControl, ShiftDamping
from .raw import RawHeader, read_raw, write_raw
from .runner import LCModelError, default_binary, fit, run_control
from .tab import Concentration, TabResult, parse_tab

__all__ = [
    # inputs
    "RawHeader", "read_raw", "write_raw",
    "LCModelControl", "ShiftDamping",
    # running
    "run_control", "fit", "default_binary", "LCModelError",
    # outputs
    "parse_tab", "TabResult", "Concentration",
    "VoxelFit", "read_voxel_csv", "write_assembled_csv",
]
