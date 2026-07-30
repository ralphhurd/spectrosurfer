"""Driving LCModel: writing its inputs and parsing its outputs.

The pipeline historically consumed an LCModel CSV produced elsewhere. This
subpackage produces that CSV instead, so a study can be fitted from FIDs without
depending on a derived file whose provenance cannot be checked.

The LCModel binary and ``.basis`` are treated as *configuration* (one per
platform / protocol), not as per-study inputs. See ``docs/recon-plan.md`` §3.6.
"""

from __future__ import annotations

from .raw import RawHeader, read_raw, write_raw

__all__ = ["RawHeader", "read_raw", "write_raw"]
