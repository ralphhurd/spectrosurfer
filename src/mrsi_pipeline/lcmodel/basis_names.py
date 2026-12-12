"""Foreign LCModel bases: their metabolite names mapped onto ours (RH, 2026-11-11).

Our basis names total creatine's parts ``Cre`` and ``PCr``, phosphocholine ``Pch`` and
myo-inositol ``MYO``, and every table, gate, Core set and anchor is keyed on the sums
built from them (``Cre+PCr``, ``GPC+Pch``, ``Gly+MYO``). Another lab's basis can name
them otherwise -- ``press_te35_3t_01a.basis`` (an outside PRESS TE 35 study) has one total
creatine ``Cre``, ``PCh``, ``mI`` and no glycine -- and then LCModel silently drops
the sums it cannot form and labels its ratios ``/Cre``.

So, for a basis that is not ours:

* :func:`naming_for_basis` builds the sums the basis *can* form (``GPC+PCh``;
  ``Gly+mI`` only if it has glycine) and the shift priors for names it has;
* :func:`read_tab` / :func:`canonical_columns` report LCModel's names under ours:
  ``Cre`` -> ``Cre+PCr`` (only when the basis has no ``PCr``, so it *is* the total),
  ``PCh`` -> ``Pch``, ``GPC+PCh`` -> ``GPC+Pch``, ``mI`` -> ``MYO``, and the ratio
  denominator the same way.

LCModel's own files are left as written. Our own basis maps to itself, so nothing
changes for it. Without glycine there is no ``Gly+MYO``; MYO alone is reported.
"""
from __future__ import annotations

import dataclasses
import functools
import re
from dataclasses import dataclass, field
from pathlib import Path

#: the names our default basis uses for the parts the sums are built from
OURS = {"Cre", "PCr", "GPC", "Pch", "MYO", "Gly"}
#: other spellings of the same metabolites
_MYO = ("MYO", "mI", "Ins", "mIns", "Myo", "Ins+Gly")
_PCH = ("Pch", "PCh", "PC", "PCho")
_TCR_SINGLE = ("Cre", "Cr", "tCr", "Cr+PCr")


@dataclass(frozen=True)
class BasisNaming:
    #: sums for CHCOMB (replacing DEFAULT_COMBINATIONS)
    combinations: tuple[str, ...]
    #: names for the Cre/PCr shift priors that exist in this basis
    damped: tuple[str, ...]
    #: LCModel output name -> our name
    rename: dict = field(default_factory=dict)

    @property
    def identity(self) -> bool:
        return not self.rename


def basis_metabolites(path: str | Path) -> list[str]:
    """The ``METABO`` names in a ``.basis`` file, in order ([] if unreadable)."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return []
    # names may be blank-padded inside the quotes ('Cr    ', GAMMA-made bases)
    return [m.strip() for m in re.findall(r"^\s*METABO\s*=\s*'([^']+)'", text, flags=re.M)]


@functools.lru_cache(maxsize=64)
def naming_for_basis(path: str | Path) -> BasisNaming:
    from .control import DEFAULT_COMBINATIONS, DEFAULT_SHIFT_DAMPING
    default = BasisNaming(DEFAULT_COMBINATIONS, tuple(d.name for d in DEFAULT_SHIFT_DAMPING))
    mets = basis_metabolites(path)
    if not mets or {"Cre", "PCr", "Pch", "MYO"} <= set(mets):
        return default                                   # ours, or unreadable: unchanged
    have = set(mets)
    combos: list[str] = []
    rename: dict[str, str] = {}
    myo = next((m for m in _MYO if m in have), None)
    pch = next((m for m in _PCH if m in have), None)
    for combo in DEFAULT_COMBINATIONS:
        parts = combo.split("+")
        # the lipid / MM components are LCModel's own simulations, not basis entries
        if all(p in have or p.startswith(("Lip", "MM")) for p in parts):
            combos.append(combo)
        elif combo == "Cre+PCr":
            if "Cr" in have and "PCr" in have:
                combos.append("Cr+PCr"); rename["Cr+PCr"] = combo
            else:
                tcr = next((m for m in _TCR_SINGLE if m in have), None)
                if tcr and "PCr" not in have:
                    rename[tcr] = combo                  # a single total creatine
        elif combo == "GPC+Pch" and "GPC" in have and pch:
            combos.append(f"GPC+{pch}"); rename[f"GPC+{pch}"] = combo
        elif combo == "Gly+MYO" and myo and "Gly" in have:
            combos.append(f"Gly+{myo}"); rename[f"Gly+{myo}"] = combo
        # any other sum whose parts are missing is simply not formed
    if pch and pch != "Pch":
        rename[pch] = "Pch"
    if myo and myo != "MYO":
        rename[myo] = "MYO"
    # the Cre/PCr shift priors, on whichever creatine name the basis uses
    cr = next((m for m in ("Cre", "Cr") if m in have), None)
    damped = tuple(n for n in (cr, "PCr") if n and n in have)
    return BasisNaming(tuple(combos), damped, rename)


def _basis_of_control(control: Path) -> Path | None:
    try:
        m = re.search(r"FILBAS\s*=\s*'([^']+)'", control.read_text(errors="replace"))
    except OSError:
        return None
    return Path(m.group(1)) if m else None


def naming_for_output(path: str | Path) -> BasisNaming | None:
    """The naming of the fit that wrote ``path`` (a ``.tab`` or ``.csv``), from the
    ``.CONTROL`` beside it; None when that is ours or cannot be told."""
    control = Path(path).with_suffix(".CONTROL")
    basis = _basis_of_control(control) if control.is_file() else None
    if basis is None:
        return None
    n = naming_for_basis(str(basis))
    return None if n.identity else n


def canonical_name(name: str, rename: dict) -> str:
    return rename.get(name, name)


def canonical_columns(columns, rename: dict) -> list[str]:
    """``<m>``, ``<m> %SD``, ``<m>/<ref>`` column names with both names mapped."""
    out = []
    for c in columns:
        s = c.strip()
        if s.endswith("%SD"):
            out.append(canonical_name(s[:-3].strip(), rename) + " %SD")
        elif "/" in s and not s.startswith("FWHM"):
            m, ref = s.rsplit("/", 1)
            out.append(f"{canonical_name(m, rename)}/{canonical_name(ref, rename)}")
        else:
            out.append(canonical_name(s, rename))
    return out


def read_tab(path: str | Path):
    """:func:`parse_tab`, with a foreign basis's names reported under ours."""
    from .tab import parse_tab
    tab = parse_tab(path)
    n = naming_for_output(path)
    if n is None:
        return tab
    tab.concentrations = [dataclasses.replace(c, metabolite=canonical_name(c.metabolite, n.rename))
                          for c in tab.concentrations]
    return tab


#: The glutathione sum reported whenever a basis fits both forms (RH, 2026-12-12).
GLUTATHIONE_SUM = "GSH+GSSG"


@functools.lru_cache(maxsize=64)
def extra_combinations(path: str | Path) -> tuple[str, ...]:
    """Sums this basis adds to the default ones: ``GSH+GSSG`` when it has both.

    GSSG cannot be told apart from GSH at 3 T, so a fit with a ``+GSSG`` basis reports
    the sum beside the two parts, the same "good + nearly empty" case as ``GPC+Pch``.
    """
    names = set(basis_metabolites(path))
    return (GLUTATHIONE_SUM,) if {"GSH", "GSSG"} <= names else ()


@functools.lru_cache(maxsize=64)
def basis_omits(path: str | Path) -> tuple[str, ...]:
    """LCModel components to omit for this basis: ``-CrCH2`` when the basis models the
    water-suppression stopband (its IDBASI says so).

    The basis decides which metabolites are fitted (RH, 2026-12-12, 0.12.0). The
    standard basis ``slaser_30ms_37c_no_mm_pol_Oct_22_std.basis`` has no GSSG; the
    ``_GSSG`` alternate does, and a fit with it reports GSH, GSSG and ``GSH+GSSG``
    (:func:`extra_combinations`). From 0.11.4 to 0.11.7 GSSG was instead omitted
    (``CHOMIT``) from any basis holding GSH as well: it collected the glutathione that
    LCModel's ``GSH/Gln+GSH`` prior pushed out (0.007-0.012 / tCr in simulations whose
    truth has none). The metabolite ratio priors have been off by default since 0.11.7.
    """
    try:
        head = Path(path).read_text(errors="replace")[:4000]
    except OSError:
        return ()
    m = re.search(r"IDBASI\s*=\s*'([^']*)'", head)
    return ("-CrCH2",) if m and "stopband" in m.group(1).lower() else ()
