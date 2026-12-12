"""scripts/basis_sim/strip_basis_metabolite.py: the standard (no GSSG) basis is the stock
one minus exactly one metabolite block, every other line byte for byte (RH 2026-12-12)."""
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "strip_basis_metabolite",
    Path(__file__).resolve().parents[1] / "scripts/basis_sim/strip_basis_metabolite.py")
strip_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(strip_mod)

HEADER = (" $SEQPAR\n HZPPPM = 127.765,\n $END\n $BASIS1\n IDBASI = 't',\n"
          " BADELT = 1.0E-04,\n NDATAB = 2\n $END\n")


def _block(name, nmused=True):
    head = (" $NMUSED\n FILRAW =\n '/x/" + name + ".RAW'\n ,\n XTRASH = 0.\n $END\n") if nmused else ""
    return (head + f" $BASIS\n ID = ' ',\n METABO = '{name}',\n CONC = 1.,\n $END\n"
            "  0.1E+01  0.2E+01\n  0.3E+01  0.4E+01\n")


@pytest.mark.parametrize("nmused", [True, False])
@pytest.mark.parametrize("drop", ["Ala", "GSSG", "Tau"])        # first, middle, last
def test_strip_removes_exactly_one_block(drop, nmused):
    names = ["Ala", "GSH", "GSSG", "Tau"]
    text = HEADER + "".join(_block(n, nmused) for n in names)
    out = strip_mod.strip(text, drop)
    assert out == HEADER + "".join(_block(n, nmused) for n in names if n != drop)


def test_strip_refuses_missing_or_duplicate():
    text = HEADER + _block("GSH") + _block("GSH")
    with pytest.raises(ValueError, match="no metabolite"):
        strip_mod.strip(text, "GSSG")
    with pytest.raises(ValueError, match="appears 2 times"):
        strip_mod.strip(text, "GSH")
