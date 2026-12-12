"""Build an LCModel ``.CONTROL`` file (the ``$LCMODL`` Fortran namelist).

The defaults reproduce the lab's validated control file exactly, so a rendered
control is byte-identical to the reference apart from the paths and title. That
matters: the fit parameters below were tuned for TE30 sLASER and most of them
implement Table S2 of MRM 95:1896. They are defaults, not suggestions — change
them deliberately, per study, not by editing this module.

Two settings deserve attention (``docs/recon-plan.md`` §3.6):

* ``KEY`` — the licence key the reference control carries. Kept because the
  local build accepts it; set ``key=None`` if a build rejects it.
* ``ECCDON`` — **eddy-current correction inside LCModel**. The reference control
  sets it ``.TRUE.`` while specifying no ``FILH2O`` water reference, so it is
  either inert or unaudited. It defaults to ``True`` here only to reproduce
  existing results bit-for-bit. Once the recon applies its own ECC this must be
  set explicitly to ``False``, or LCModel may apply a second, different
  correction on top of ours.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: Licence key carried by the reference control file.
DEFAULT_KEY = 210387309

#: Simulated MM30 resonance and its ratio constraint (Table S2). The index is
#: the basis slot the constraint applies to, hence the awkward ``(n, text)`` form.
#:
#: **Not applied by default.** MM30 sits at 3.00 ppm, directly beneath Cre at
#: 3.03, so including it spends precision on exactly the separation the AC/DC
#: endpoints depend on. Measured on the reference voxel, removing it improves
#: Cre 29 → 28 %SD, PCr 20 → 19, Cre+PCr 5 → 4, and leaves FWHM and S/N
#: unchanged. Omitting it also yields the 40-component set the lab's own
#: analyses use, rather than 42.
#:
#: Pass all three explicitly to reproduce a run that did include it.
MM30_NSIMUL = 15
MM30_CHSIMU: tuple[int, str] = (
    15, "MM30 @ 3.00 +- .02 FWHM= .14 < .17 +- .015 AMP= 3."
)
MM30_CHRATO: tuple[int, str] = (14, "MM30/MM09= 0.5 +- 0.55")

#: Numerators of LCModel 6.3-1N/1R's built-in *metabolite* ratio priors (LCModel.f
#: CHRATO defaults: -CrCH2/totCr, Asp/Big3, GABA/Big3, Glc/Big3, Scyllo/Big3,
#: Tau/Big3, GSH/(Gln+GSH); NAAG/NAA under SPTYPE='tumor'). ``ratio_priors=False``
#: lists them in NORATO, which LCModel skips by numerator, so the six Lip/MM priors
#: (Lip09/Lip13*, Lip20/Lip13*, MM20/MM12/MM14/MM17 over MM09*) always stay on.
#: -CrCH2/totCr also always stays on (RH 2026-12-10): it is a lineshape correction,
#: not a metabolite, and a CH2 lost to the water stopband is handled by the
#: stopband basis (which omits -CrCH2), not by freeing this prior.
#: NOTE: the manual's CHRATO table is older than the code (no GSH prior, NRATIO=12).
METABOLITE_PRIORS: tuple[str, ...] = ("Asp", "GABA", "Glc", "Scyllo", "Tau", "GSH", "NAAG")

#: MHz/ppm of the lab's TE30 sLASER basis. A fallback only — the basis file
#: carries its own value and :func:`basis_hzpppm` reads it.
DEFAULT_HZPPPM = 127.765093


def basis_hzpppm(basis: "str | Path", default: float = DEFAULT_HZPPPM) -> float:
    """``HZPPPM`` from a ``.basis`` file's ``$SEQPAR`` header.

    **This is the basis' field, not the data's.** The lab's basis was collected
    on a different scanner, so its ``HZPPPM`` (127.765091) differs from the
    acquisition's (127.798625 on `testcsi53`). ``LCModelControl.hzpppm`` must
    carry the *data's* value — ppm is the link between the two frames, and that
    is what each ``HZPPPM`` exists to define. Use this function to record the
    basis' field for provenance, or to check the two are plausibly consistent.

    Beware how much rides on it: on `testcsi53`'s centre voxel the two values
    put LCModel in **different local optima** — FWHM 0.057 with NAA 9.15 versus
    FWHM 0.067 with NAA 9.80, a 7 % step. Sweeping HZPPPM shows plateaus with
    abrupt transitions rather than a gradient, and the spline knot count changes
    across them (29 vs 28). Concentrations are discretely sensitive to the
    baseline parameterisation, which is worth knowing before quoting any
    absolute number to better than ~10 %.

    Reads only the header, so it is cheap enough to call per run. Falls back to
    ``default`` if the file is unreadable or has no HZPPPM: a missing header
    field should not stop a study fitting.
    """
    try:
        with open(basis, errors="replace") as handle:
            for _ in range(40):  # $SEQPAR is the first block
                line = handle.readline()
                if not line:
                    break
                if "HZPPPM" in line.upper():
                    return float(line.split("=")[1].strip().rstrip(",").strip())
    except (OSError, ValueError, IndexError):
        return default
    return default


#: Minimum spline knot spacing (ppm) — constrains baseline flexibility.
DEFAULT_DKNTMN = 0.02

#: Prior SDs on zero- and first-order phase (degrees).
DEFAULT_SDDEGZ = 3.0
DEFAULT_SDDEGP = 3.0


#: Metabolite sums reported alongside the individual concentrations.
#:
#: These reproduce the LCModel defaults this basis actually resolves — the ones
#: already present in every CSV — **plus** ``GPC+Pch``, which the default list
#: misses on a spelling mismatch (see ``LCModelControl.combinations``).
#: ⚠️ Setting ``NCOMBI`` replaces the built-in list entirely, so dropping a name
#: from here removes that column from every future fit. The names are taken from
#: the reference ``.tab``, not from a CSV header — LCModel **truncates** display
#: names in the CSV (``MM14+Lip13a+L``), and a first attempt to reconstruct that
#: one from the CSV silently lost ``+MM12``.
DEFAULT_COMBINATIONS: tuple[str, ...] = (
    "NAA+NAAG",
    "Cre+PCr",
    "GPC+Pch",
    "Glu+Gln",
    "Lip13a+Lip13b",
    "MM14+Lip13a+Lip13b+MM12",
    "MM09+Lip09",
    "MM20+Lip20",
    # RH, 2026-10-18: Gly sits under the MYO singlet at 3.55 ppm and takes MYO
    # signal as S/N falls and lines broaden (ideal ACC six conditions: fitted
    # Gly 0.81 -> 1.63 mM against a truth of 0.54; MYO 7.19 -> 6.30 against
    # 7.94). The sum is stable (7.80-8.00) and more precise. A reported sum only:
    # the fit itself is unchanged (scripts/mm_basis/ideal_conditions_mm.py nogly).
    "Gly+MYO",
)


@dataclass(frozen=True)
class ShiftDamping:
    """One ``CHSDSH``/``ALSDSH`` pair: a tight shift prior on a metabolite.

    Cre and PCr are pinned together this way so the fit cannot trade one against
    the other by shifting them apart — the PCr/Cre separation is an endpoint.
    """

    name: str
    alpha: float = 0.001


DEFAULT_SHIFT_DAMPING: tuple[ShiftDamping, ...] = (
    ShiftDamping("Cre"),
    ShiftDamping("PCr"),
)


@dataclass
class LCModelControl:
    """Everything needed to render one ``.CONTROL`` file.

    One voxel (or one combined region) per invocation: ``NDCOLS``/``NDROWS`` are
    fixed at 1 and the index range at 1..1. The grid position of a fit is
    therefore *not* recorded by LCModel — the caller must track it. See
    :mod:`mrsi_pipeline.lcmodel.assemble`.
    """

    # --- inputs / outputs -------------------------------------------------
    basis: Path
    raw: Path
    title: str
    tab: Path | None = None
    csv: Path | None = None
    ps: Path | None = None
    #: ``.COORD`` output — the ppm axis, the phased data, LCModel's own fit and
    #: its baseline, as numbers rather than a picture. The bias study needs it
    #: to separate the modelled signal from the spline baseline; it is also the
    #: only way to check a phantom against what LCModel actually fitted.
    coord: Path | None = None

    # --- acquisition ------------------------------------------------------
    #: MHz/ppm of **this acquisition** — read it from the P-file header
    #: (``PfileLayout.hzppm``), not from the basis, which was collected on a
    #: different scanner and carries its own. See :func:`basis_hzpppm`.
    hzpppm: float = DEFAULT_HZPPPM
    deltat: float = 0.0002  # dwell time (s)
    nunfil: int = 4096  # points in the FID

    # --- fit range and baseline ------------------------------------------
    ppmst: float = 4.3
    ppmend: float = 0.1
    neach: int = 99
    dkntmn: float = DEFAULT_DKNTMN
    sddegz: float = DEFAULT_SDDEGZ
    sddegp: float = DEFAULT_SDDEGP

    # --- priors -----------------------------------------------------------
    #: Simulated components. Default: none — see MM30_CHSIMU above for why the
    #: MM30 resonance is not applied.
    #: Metabolite sums LCModel should report as extra rows. Declaring ANY
    #: replaces LCModel's whole built-in list, so this must repeat the defaults
    #: we rely on as well as the addition.
    #:
    #: 🔑 **Why it is declared at all: LCModel's default total-choline
    #: combination is ``GPC+PCh``, and this basis spells the metabolite
    #: ``Pch``.** The name does not resolve, so the default is silently dropped
    #: and no total-choline row is produced — which is why ``NAA+NAAG``,
    #: ``Cre+PCr`` and ``Glu+Gln`` appear in the CSVs and ``GPC+Pch`` does not.
    #:
    #: Total choline matters because ``Pch``'s truth is **zero** in the phantom
    #: (it fitted to zero in the reference), so anything LCModel puts there is
    #: GPC that has leaked. GPC alone reads −43 % on a broad-line 3×3 where
    #: GPC+Pch reads +2.9 %, and at zero noise the two are identical — so the
    #: sum never costs anything and protects against the split. Contrast Glx,
    #: where Gln's truth is **not** zero and the sum inherits a real error.
    combinations: tuple[str, ...] = DEFAULT_COMBINATIONS
    #: Components LCModel must leave out (``NOMIT``/``CHOMIT``). ``None``: decided by the
    #: basis -- one that models the water-suppression stopband (its IDBASI says
    #: "stopband", scripts/basis_sim/press_stopband_basis.py) drops LCModel's simulated
    #: ``-CrCH2``, the term that otherwise stands in for the saturated Cr CH2 at 3.93 ppm.
    #: GSSG is fitted whenever the basis has it (0.12.0; 0.11.4-0.11.7 omitted it when GSH
    #: was present): the standard basis has none, the ``_GSSG`` alternate adds it and the
    #: ``GSH+GSSG`` sum (:func:`~.basis_names.extra_combinations`). Pass ``omit=()`` to fit
    #: every basis component.
    omit: tuple[str, ...] | None = None

    #: LCModel's built-in metabolite soft constraints (GSH/(Gln+GSH), GABA/Big3, ...
    #: each a Gaussian prior on a concentration ratio). ``False`` writes
    #: ``NNORAT``/``NORATO`` = :data:`METABOLITE_PRIORS`, dropping only those; the
    #: Lip/MM priors are never turned off (2026-12-10; 0.11.5 wrote NRATIO=0, which
    #: also freed the Lip/MM terms and moved the baseline below 1.8 ppm). OFF by
    #: default since 0.11.7 (RH 2026-12-11): on, GSH follows Gln by +0.007-0.020 per
    #: Gln x0.5 -> x1.5; metabolite-only off removes that, and V3-V8 test-retest SD
    #: is unchanged except Gln 1.15x / Glx 1.08x (scripts/benchmark/priors_metab_off.py).
    ratio_priors: bool = False

    nsimul: int | None = None
    chsimu: tuple[int, str] | None = None
    chrato: tuple[int, str] | None = None
    shift_damping: tuple[ShiftDamping, ...] = DEFAULT_SHIFT_DAMPING

    # --- water scaling (absolute quantification) --------------------------
    #: Unsuppressed water reference ``.RAW``. When set, LCModel divides the
    #: metabolite fit by this water signal (``DOWS``) and reports water-scaled
    #: concentrations. ``WCONC`` is the assumed water concentration in the output
    #: units; ``ATTH2O``/``ATTMET`` are the water/metabolite attenuations (set
    #: both to 1.0 for fully-relaxed, uncorrected concentrations). The reference
    #: control sets ``DOWS`` without a ``FILH2O`` so its water scaling was inert;
    #: providing ``filh2o`` here makes it real.
    filh2o: Path | None = None
    wconc: float | None = None
    atth2o: float = 1.0
    attmet: float = 1.0

    # --- flags ------------------------------------------------------------
    key: int | None = DEFAULT_KEY
    #: See the module docstring — this is not a free choice.
    eccdon: bool = True

    def __post_init__(self) -> None:
        self.basis = Path(self.basis).expanduser()
        # A foreign basis (other names, no PCr / Gly ...): the sums and priors it can
        # form, left alone when the caller chose its own (lcmodel/basis_names.py).
        if self.omit is None:
            from .basis_names import basis_omits
            self.omit = basis_omits(self.basis) if self.basis.is_file() else ()
        if (self.combinations == DEFAULT_COMBINATIONS or self.shift_damping == DEFAULT_SHIFT_DAMPING) \
                and self.basis.is_file():
            from .basis_names import extra_combinations, naming_for_basis
            default_combinations = self.combinations == DEFAULT_COMBINATIONS
            n = naming_for_basis(str(self.basis))
            if not n.identity:
                if default_combinations:
                    self.combinations = n.combinations
                if self.shift_damping == DEFAULT_SHIFT_DAMPING:
                    self.shift_damping = tuple(ShiftDamping(m) for m in n.damped)
            if default_combinations:          # GSH+GSSG when the basis fits both
                self.combinations = tuple(self.combinations) + tuple(
                    c for c in extra_combinations(str(self.basis)) if c not in self.combinations)
        if (not self.ratio_priors and self.chrato is not None
                and self.chrato[1].split("/")[0].strip() in METABOLITE_PRIORS):
            raise ValueError("chrato sets a metabolite ratio prior; it cannot be combined "
                             "with ratio_priors=False")
        self.raw = Path(self.raw).expanduser()
        if self.filh2o is not None:
            self.filh2o = Path(self.filh2o).expanduser()
        for name in ("tab", "csv", "ps", "coord"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, Path(value).expanduser())
        if "'" in self.title:
            # The title is emitted inside single quotes in a Fortran namelist;
            # an embedded quote would terminate it early and corrupt the parse.
            raise ValueError(f"title must not contain a single quote: {self.title!r}")

    def render(self) -> str:
        """Return the ``.CONTROL`` text, matching the reference layout exactly."""
        out: list[str] = [" $LCMODL\n"]
        if self.key is not None:
            out.append(f" KEY= {self.key}\n")
        out.append(f" TITLE='{self.title}'\n")
        out.append(f" HZPPPM={self.hzpppm:15.6f}\n")
        out.append(f" PPMST={self.ppmst:11.4f}\n")
        out.append(f" PPMEND={self.ppmend:10.4f}\n")
        out.append(f" DELTAT={self.deltat:12.9f}\n")
        out.append(f" NUNFIL={self.nunfil:12d}\n")
        out.append(f" ECCDON=.{'TRUE' if self.eccdon else 'FALSE'}.\n")
        out.append(f" sddegz={self.sddegz:8.1f}\n")
        out.append(f" sddegp={self.sddegp:8.1f}\n")

        if self.combinations:
            out.append(f" NCOMBI = {len(self.combinations)}\n")
            for i, name in enumerate(self.combinations, start=1):
                out.append(f" CHCOMB({i}) = '{name}'\n")

        if self.omit:
            out.append(f" NOMIT = {len(self.omit)}\n")
            for i, name in enumerate(self.omit, start=1):
                out.append(f" CHOMIT({i}) = '{name}'\n")

        if self.nsimul is not None:
            out.append(f" NSIMUL = {self.nsimul}\n")
        if self.chsimu is not None:
            idx, text = self.chsimu
            # The reference file has a trailing space on these two lines.
            out.append(f" CHSIMU({idx}) = '{text}' \n")
        if self.chrato is not None:
            idx, text = self.chrato
            out.append(f" CHRATO({idx}) = '{text}' \n")

        if not self.ratio_priors:
            out.append(f" NNORAT={len(METABOLITE_PRIORS)}\n")
            for i, name in enumerate(METABOLITE_PRIORS, start=1):
                out.append(f" NORATO({i})='{name}'\n")
        out.append(f" DKNTMN={self.dkntmn:9.2f}\n")
        out.append(f" NSDSH={len(self.shift_damping):6d}\n")
        for i, sd in enumerate(self.shift_damping, start=1):
            out.append(f" CHSDSH({i})='{sd.name}'\n")
            out.append(f" ALSDSH({i})={sd.alpha:8.3f}\n")

        out.append(f" NEACH={self.neach:3d}\n")
        # One fit per invocation; the caller owns the grid position.
        for name in ("NDCOLS", "NDROWS", "ICOLST", "ICOLEN", "IROWST", "IROWEN"):
            out.append(f" {name}={1:2d}\n")

        if self.filh2o is not None:
            # Absolute water scaling: divide the metabolite fit by the
            # unsuppressed water reference (DOWS) and report scaled concentrations.
            out.append(" DOWS=.TRUE.\n")
            if self.wconc is not None:
                out.append(f" WCONC={self.wconc:12.1f}\n")
            out.append(f" ATTH2O={self.atth2o:10.4f}\n")
            out.append(f" ATTMET={self.attmet:10.4f}\n")

        out.append(f" FILBAS='{self.basis}'\n")
        out.append(f" FILRAW='{self.raw}'\n")
        if self.filh2o is not None:
            out.append(f" FILH2O='{self.filh2o}'\n")
        if self.ps is not None:
            out.append(f" FILPS='{self.ps}'\n")
        else:
            # Plotting is ON by default, and LCModel raises a fatal error if it
            # is on with no FILPS to write to (verified: 'FATAL ERROR MYCONT 3').
            # LPS is the unit number for the plot; <= 0 turns plotting off. This
            # is how per-voxel .PS output is suppressed — *not* by omitting FILPS.
            out.append(" LPS=0\n")
        if self.tab is not None:
            out.append(f" FILTAB='{self.tab}'\n")
        if self.csv is not None:
            out.append(f" FILCSV='{self.csv}'\n")
        if self.coord is not None:
            out.append(f" FILCOO='{self.coord}'\n")
        # Fortran unit numbers: these are what actually enable the outputs.
        if self.tab is not None:
            out.append(" LTABLE=7\n")
        if self.csv is not None:
            out.append(" LCSV=11\n")
        if self.coord is not None:
            out.append(" LCOORD=9\n")

        out.append(" $END\n")
        return "".join(out)

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.render())
        return path
