"""Moved to :mod:`mrs_core.lcmodel.runner` (mrs-core 0.1.0, shared with bruker-mrs and cpb-mrs).

This alias keeps the old import path working: importing it returns the core
module itself, so private names and monkeypatches behave as before.
"""

import sys

import mrs_core.lcmodel.runner as _core

sys.modules[__name__] = _core
