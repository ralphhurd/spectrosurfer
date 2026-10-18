"""Pipeline configuration: paths, structures, metabolite set, and gate thresholds.

Kept dependency-light (dataclasses + stdlib) so it can be imported by the core,
the CLI, and the GUI without pulling in pandas.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

# --- Canonical vocabulary -------------------------------------------------

#: Metabolite whose ``/Cre+PCr`` ratio is the reference denominator.
DENOMINATOR = "Cre+PCr"

#: Default (core) metabolites, matching the workbook's Overview tabs. Names are
#: the exact LCModel CSV column labels.
#:
#: ⚠️ **``Glu+Gln`` (Glx) was DROPPED as a reported endpoint on 2026-08-08**, at
#: RH's direction, on the phantom's evidence. It is not a precision problem that
#: better SNR or shim would fix:
#:
#: * **Gln fails the noiseless null** — +42 % (measured composite) or −26 %
#:   (analytic composite) with **zero noise**. A floor of order ±11 % is baked
#:   into Glx by the truth construction before any noise is added.
#: * **Glu beats Glx in this study's SNR regime**, on both slope and bias
#:   (+18.7 % vs +33.4 % at S/N <= 12), because there the two absolute errors
#:   share a sign and **add** rather than averaging away.
#:   ⚠️ **That is regime-specific and an earlier version of this note stated it
#:   unconditionally.** Measured on a noise ladder, single voxel, medians:
#:
#:   =========  =======  =======  ===========  =======
#:   S/N        Glu      Gln      same sign?   Glx
#:   =========  =======  =======  ===========  =======
#:   0-8        +33.8 %  +48.1 %  yes          +35.1 %
#:   8-15       +21.1 %  +49.7 %  yes          +25.7 %
#:   15-30      +13.0 %  +29.4 %  yes          +15.7 %
#:   30-80       +6.6 %   -3.8 %  **no**        +5.0 %
#:   80+         +9.4 %   -7.2 %  **no**        +7.3 %
#:   =========  =======  =======  ===========  =======
#:
#:   Above S/N ~30 the signs oppose and Glx is *better* than Glu. Noiseless,
#:   Glu +5.5 % and Gln -27.5 % cancel to Glx **+0.0 %**. So the reason to
#:   report Glu is that these studies run at S/N 3-8 per voxel; it is not a
#:   property of Glx in general.
#: * Gln is 43 %SD even in the well-determined n=81 truth fit.
#:
#: Glx is still parsed and still present in the CSVs, and ``Gln`` stays core so
#: the components remain visible; what changed is that it is no longer reported
#: by default. **Use Glu.** See ``docs/bias-study-summary.md`` §4 and §8.
#:
#: ✅ **``GPC`` and ``MYO`` added 2026-08-10** at RH's direction. Both are
#: well-conditioned where Gln is not, and the forward-model study measured them
#: throughout, so they were already reported endpoints everywhere except here:
#:
#: * **GPC** is inside ±3 % on the noiseless null and ~0 % bias at operating S/N
#:   — the best-behaved of the reported set. ⚠️ Its bias is **not monotone in
#:   S/N**: it crosses zero around S/N 4-7 and goes positive above, unlike Glu's,
#:   so do not read a GPC change as an SNR artefact by analogy with Glu.
#: * **MYO** is within ±1.5 % on the analytic-composite null. ⚠️ Its bias tracks
#:   **linewidth** almost alone, where Glu's tracks S/N almost alone — so the two
#:   respond to different things and a shim change moves them differently.
#:
#: 🔑 **Choline is reported as the SUM ``GPC+Pch``, and this is NOT the Glx
#: mistake.** The two cases are structurally different:
#:
#: * ``Pch``'s truth is **zero** — it fitted to zero in the reference — so it is
#:   not a quantity being measured but an empty bin the fit can spill GPC into.
#:   The sum therefore only re-absorbs leakage and can never inherit an
#:   independent error. Measured: identical to GPC alone at zero noise and at
#:   every S/N above ~8, and **-2.0 % against GPC's -7.2 % below S/N 8**; on a
#:   broad-line 3x3, +2.9 % against GPC's **-43.2 %**.
#: * ``Gln``'s truth is **not** zero, so Glx mixes a good estimate with an
#:   independently bad one and inherits its error.
#:
#: ⟹ **good + empty is safe; good + bad is not.** ⚠️ LCModel does not produce
#: this column by default: its built-in combination is ``GPC+PCh`` and this basis
#: spells the metabolite ``Pch``, so the name silently fails to resolve. It is
#: declared explicitly in ``lcmodel.control.DEFAULT_COMBINATIONS``; CSVs fitted
#: before that change lack the column and are reported without it, with a
#: warning.
#: ⚠️ The phantom cannot say whether a **genuinely non-zero** PCho would be
#: recovered — its truth never contains any. That limit is itself an argument
#: for the sum, and is why the field reports total choline.
#:
#: ✅ **``Gly+MYO`` added 2026-10-18** at RH's direction, beside ``MYO``. Gly sits
#: under the MYO singlet at 3.55 ppm and takes MYO signal as S/N falls and lines
#: broaden: ideal ACC six conditions, fitted Gly 0.81 -> 1.63 mM (truth 0.54)
#: while MYO fell 7.19 -> 6.30 (truth 7.94); with no Gly in the white-matter
#: truth, 0.20-0.68 mM appeared. The sum held at 7.80-8.00 (truth 8.48) with a
#: smaller SD. Gly's truth is small, so this is the GPC+Pch case (good + nearly
#: empty), not Glx. Fits made before 2026-10-18 lack the column (a reported sum,
#: ``lcmodel.control.DEFAULT_COMBINATIONS``) and are reported without it, with
#: the usual warning, until refitted.
CORE_METABOLITES = ["NAA", "Gln", "Glu", "GPC+Pch", "MYO", "Gly+MYO"]

#: Tissue-class segmentation files (used for gm/(gm+wm) and QC, not ROIs).
GM_TOKEN = "gm"
WM_TOKEN = "wm"
#: CSF/ventricle fraction (regional composition columns only, not an ROI).
CSF_TOKEN = "csf"
#: Union-of-subcortical-structures file (QC only).
SUBCORT_TOKEN = "subcort"

#: Tokens that are never treated as ROIs during auto-discovery.
RESERVED_TOKENS = frozenset({GM_TOKEN, WM_TOKEN, CSF_TOKEN, SUBCORT_TOKEN})

#: Normal LCModel CSV name: ``<scan>_r_subcort.csv``.
DEFAULT_CSV_SUFFIX = "_r_subcort.csv"
#: One-off name used only for testcsi53; still accepted as a fallback.
LEGACY_CSV_SUFFIX = "_r_subcort_fixed.csv"

#: Filename suffix of the reduced (non-zero sub-voxels only) selection files,
#: used as a fallback when a full ``_percentages_<token>.txt`` is unavailable:
#: ``<scan>_<token>_subvoxel_value_selection.txt``.
REDUCED_SUFFIX = "_subvoxel_value_selection.txt"

#: Preferred display order for the commonly-used ROIs. Any other discovered
#: region is appended alphabetically. Regions are labelled by their file token
#: (``put``, ``caud``, ``newlocation``, ...) rather than a canonical name.
KNOWN_ROI_ORDER = ["put", "caud", "pal", "thal", "ins", "nacc"]


def completed_fits(output_root: str | Path, base: str | None = None) -> list[str]:
    """Scan ids that have a study CSV under ``output_root``, sorted.

    The GUI's Results/Figure-2 pull-downs list only acquisitions that have
    actually been fitted — one ``<scan>_r_subcort.csv`` per acquisition. A
    multi-MRSI run writes ``<base>_<ident>_r_subcort.csv`` per acquisition, so
    each shows up here as its own entry.

    🔑 ``base`` restricts the result to ONE study — the scan ids equal to ``base``
    or beginning ``<base>_``. The output root is a single shared directory
    (``~/Desktop/GUI_output``), so without this the pickers would list every study
    ever fitted there, not the one on screen.
    """
    root = Path(output_root).expanduser()
    if not root.is_dir():
        return []
    ids = set()
    for suffix in (DEFAULT_CSV_SUFFIX, LEGACY_CSV_SUFFIX):
        for f in root.glob(f"*{suffix}"):
            ids.add(f.name[: -len(suffix)])
    if base:
        ids = {i for i in ids if i == base or i.startswith(f"{base}_")}
    return sorted(_drop_duplicate_fits(root, ids))


def _drop_duplicate_fits(root: Path, ids: set[str]) -> set[str]:
    """One entry per acquisition: drop an older fit of the same P-file.

    ⚠️ A study fitted once as ``testcsi53_5`` and again as ``testcsi53`` (the
    series list changed in between) listed the same acquisition twice. Only
    names of ONE study are compared -- ``X`` against ``X_*`` -- because GE
    P-file numbers repeat across studies, and the newer recon manifest wins.
    """
    from .sources import _manifest_acquisition

    drop = set()
    for short in ids:
        for long_ in ids:
            if long_ == short or not long_.startswith(f"{short}_"):
                continue
            acq = _manifest_acquisition(root, short)
            if acq is None or acq != _manifest_acquisition(root, long_):
                continue
            ages = {i: (root / f"{i}_recon_manifest.json").stat().st_mtime
                    for i in (short, long_)}
            drop.add(min(ages, key=ages.get))
    return ids - drop


class NoRegionFiles(ValueError):
    """A study has no tissue-fraction files yet.

    🔑 **Not a failure — a stage.** A freshly downloaded study has a T1, a phase
    map and P-files and nothing else, so this is its *normal* state until
    ``mrsi-segment`` runs. It gets its own type so callers can tell "you have not
    segmented this yet" from "something is wrong", which they could not do when
    it was a bare ``ValueError`` converted to ``SystemExit``: the recon reported
    a hard error over a completed 99-voxel fit whose CSV was already on disk.
    """


def detect_scan_id(data_dir: str | Path) -> str | None:
    """Infer the scan id for a study directory.

    Looks for ``<scan>_r_subcort*.csv``, then ``<scan>_percentages_*.txt``, then
    ``<scan>_<token>_subvoxel_value_selection.txt``, and finally falls back to
    the **directory's own name**.

    🔑 **The fallback is what makes a freshly downloaded study safe.** Every
    other source here is a *derived* file, so a study that has only been
    downloaded — a T1, a phase map and P-files, nothing analysed yet — matched
    none of them and returned ``None``. Callers then used the literal string
    ``"scan"``, so **every unsegmented study wrote `scan_r_subcort.csv`,
    `scan_fits/`, `scan_recon_manifest.json`**, and two of them sharing an output
    directory silently overwrote each other. That is the same collision this
    project has already been bitten by once, arriving from a different
    direction. The directory name is stable, study-specific and is what the user
    types into the GUI anyway.
    """
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        return None
    for f in sorted(data_dir.glob("*_r_subcort*.csv")):
        return f.name.split("_r_subcort")[0]
    for f in sorted(data_dir.glob("*_percentages_*.txt")):
        return f.name.split("_percentages_")[0]
    for f in sorted(data_dir.glob("*_subvoxel_value_selection.txt")):
        return f.name.replace("_subvoxel_value_selection.txt", "").rsplit("_", 1)[0]

    # ⚠️ Only fall back for a directory that actually holds an acquisition. An
    # empty or wrong directory must still return None so the caller can say so
    # plainly — naming it after itself would let a typo'd path run on and fail
    # later with something less obvious.
    looks_like_a_study = any(data_dir.glob("*pfile.7")) or any(data_dir.glob("*.dicom"))
    return data_dir.name or None if looks_like_a_study else None


def series_number(path: Path) -> tuple[int, str]:
    """Sort key for ``<exam>_<series>_*`` directories, **numeric on the series**.

    ⚠️ Plain lexical sorting puts ``32599_11_1_pfile.7`` before
    ``32599_5_1_pfile.7``. Once a study carries more than nine series that is not
    cosmetic: it changes which P-file discovery returns.
    """
    match = re.match(r"^(\d+)_(\d+)_", path.name)
    return (int(match.group(2)), path.name) if match else (1 << 30, path.name)


def all_pfiles(data_dir: str | Path) -> list[Path]:
    """Every ``P*.7`` under a ``*pfile.7/`` subdirectory, in series order."""
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        return []
    found = []
    for pdir in sorted((p for p in data_dir.glob("*pfile.7") if p.is_dir()),
                       key=series_number):
        p7 = sorted(pdir.glob("P*.7"))
        if p7:
            found.append(p7[0])
    return found


def series_of(path: Path) -> int | None:
    """The series number of a ``<exam>_<series>_*`` P-file, or None."""
    match = re.match(r"^(\d+)_(\d+)_", Path(path).parent.name)
    return int(match.group(2)) if match else None


def mrsi_pfiles(data_dir: str | Path) -> list[Path]:
    """Every MRSI (non single-voxel) P-file in a study, in series order.

    🔑 A study may hold MORE THAN ONE MRSI. testcsi51 has series 5 and 6, same
    16x16 matrix and same 78x59x10 box, and nothing in the filenames says which
    is which. :func:`discover_pfile` returns the first, so the second could only
    be reconstructed by copying it into a directory of its own -- which is
    exactly what was done, by hand, to make ``testcsi51_6``.
    """
    out = []
    try:
        from ..svs.pfile import is_single_voxel
    except Exception:
        return all_pfiles(data_dir)
    for path in all_pfiles(data_dir):
        if is_single_voxel(path) is not True:
            out.append(path)
    return out


def describe_pfiles(paths: Sequence[Path]) -> str:
    """``series 5, 6`` -- for telling the user what the choice was between."""
    nums = [series_of(p) for p in paths]
    return ", ".join(str(n) if n is not None else Path(p).parent.name
                     for n, p in zip(nums, paths))


def effective_scan_id(data_dir, series=None, base=None):
    """The scan id a run will ACTUALLY use, series suffix included.

    🔑 One place, because the suffix has to be identical in three: the recon,
    the segmentation, and whatever the GUI shows the user. It was not. Both
    tabs auto-filled the bare directory name and then passed it as
    ``--scan-id``, which defeats the CLIs' own "add the suffix when the study
    has several MRSI" rule -- that rule only fires when no id was given. So
    through the GUI, segmenting series 4 and then series 8 wrote the SAME
    ``<scan>_percentages_*.txt`` names, the second overwriting the first, and a
    99-row region file then met a 165-voxel grid.

    Returns ``base`` unchanged for a single-series study, so those keep exactly
    the filenames they have always had.
    """
    base = base or detect_scan_id(data_dir)
    if not base:
        return None
    pfiles = mrsi_pfiles(data_dir)
    if len(pfiles) < 2:
        return base
    if series is None:
        chosen = discover_pfile(data_dir)
        series = series_of(chosen) if chosen else None
    if series is None:
        return base
    return base if base.endswith(f"_{series}") else f"{base}_{series}"


def discover_pfile(data_dir: str | Path, series: int | None = None) -> Path | None:
    """Find the **MRSI** P-file in a study directory, if one is present.

    🔑 One study directory may hold the MRSI *and* its single-voxel series —
    ``<exam>_5_1_pfile.7`` beside ``<exam>_8_1``, ``_9_1``, ``_11_1``, ``_12_1``.
    Single-voxel files are skipped here, and ``mrsi-svs`` skips this one, so both
    tools can be pointed at the same folder.

    ⚠️ **This used to return the first match in lexical order**, which with more
    than nine series meant ``32599_11_1`` (single voxel) rather than
    ``32599_5_1`` (the MRSI) — the MRSI recon would then have silently
    reconstructed a single-voxel acquisition. Two things prevent that now:
    numeric ordering, and an actual check of the acquisition matrix.

    The matrix check needs the GE header parser, which lives behind the optional
    ``imaging`` extra. Without it the ordering still applies and a warning is
    issued — better a stated guess than a silent one.
    """
    candidates = all_pfiles(data_dir)
    if not candidates:
        return None
    if series is not None:
        wanted = [p for p in candidates if series_of(p) == series]
        if not wanted:
            raise ValueError(
                f"no P-file for series {series} in {Path(data_dir).name}; "
                f"found {describe_pfiles(candidates)}")
        return wanted[0]
    try:
        from ..svs.pfile import is_single_voxel
    except Exception:
        warnings.warn(
            "cannot check acquisition matrix (needs the 'imaging' extra); "
            f"assuming {candidates[0].parent.name} is the MRSI acquisition",
            RuntimeWarning, stacklevel=2)
        return candidates[0]

    unknown = []
    for path in candidates:
        single = is_single_voxel(path)
        if single is False:
            return path
        if single is None:
            unknown.append(path)
    if unknown:
        warnings.warn(
            f"no MRSI P-file identified in {Path(data_dir).name}; "
            f"{unknown[0].parent.name} could not be read, using it",
            RuntimeWarning, stacklevel=2)
        return unknown[0]
    return None  # every P-file here is single voxel


#: Marks a tissue file supplied by hand rather than generated here — typically
#: from a collaborating site. See :func:`resolve_structure_path` for how it is
#: chosen; the short version is that generated files win, and these are the
#: fallback when segmentation was never run.
EXTERNAL_SUFFIX = "_external"


def discover_structure_tokens(data_dir: str | Path, scan_id: str,
                              generated_dir: str | Path | None = None) -> list[str]:
    """Find every ROI region for ``scan_id``, across both trees.

    Regions are discovered from **both** layouts — a full
    ``<scan_id>_percentages_<token>.txt`` or a reduced
    ``<scan_id>_<token>_subvoxel_value_selection.txt`` — so a region that only
    ever got reduced is still reported. Reserved gm/wm/subcort files are skipped.
    Well-known regions come first, then any others alphabetically.
    """
    data_dir = Path(data_dir).expanduser()
    tokens = set()

    prefix = f"{scan_id}_percentages_"
    folders = [data_dir]
    if generated_dir is not None:
        folders.append(Path(generated_dir).expanduser())
    for path in [p for f in folders if f.is_dir() for p in f.glob(f"{prefix}*.txt")]:
        token = path.stem[len(prefix):]
        if token.endswith(EXTERNAL_SUFFIX):
            token = token[: -len(EXTERNAL_SUFFIX)]
        if token:
            tokens.add(token)

    reduced_stem = REDUCED_SUFFIX[: -len(".txt")]  # "_subvoxel_value_selection"
    for path in data_dir.glob(f"{scan_id}_*{REDUCED_SUFFIX}"):
        token = path.stem[len(f"{scan_id}_"): -len(reduced_stem)]
        if token:
            tokens.add(token)

    tokens -= RESERVED_TOKENS
    known = [t for t in KNOWN_ROI_ORDER if t in tokens]
    extra = sorted(tokens - set(KNOWN_ROI_ORDER))
    return known + extra


def resolve_structure_path(data_dir: Path, scan_id: str, token: str,
                           generated_dir: Path | None = None) -> Path:
    """Path to a region's tissue-fraction file, in order of preference.

    1. ``<scan_id>_percentages_<token>.txt`` in ``generated_dir`` — what
       ``mrsi-segment`` just produced. Generated files win, so a study that has
       been segmented here uses that segmentation.
    2. the same name in ``data_dir``.
    3. ``<scan_id>_percentages_<token>_external.txt`` in ``data_dir`` — supplied
       by hand, typically from a collaborating site. **The escape hatch for when
       segmentation is not run**, so a study can still be analysed with fractions
       somebody else produced.
    4. the reduced ``<scan_id>_<token>_subvoxel_value_selection.txt``.

    Returns the expected generated/full path if none exists, so the caller
    reports a missing-file error against a name the user recognises.

    ⚠️ **Generated beats external deliberately.** The alternative — external
    always wins — makes a stale hand-supplied file silently override a fresh
    segmentation, which is the failure that is hardest to notice.
    """
    names = []
    if generated_dir is not None:
        names.append(Path(generated_dir) / f"{scan_id}_percentages_{token}.txt")
    names += [
        data_dir / f"{scan_id}_percentages_{token}.txt",
        data_dir / f"{scan_id}_percentages_{token}{EXTERNAL_SUFFIX}.txt",
        data_dir / f"{scan_id}_{token}{REDUCED_SUFFIX}",
    ]
    for candidate in names:
        if candidate.exists():
            return candidate
    return names[0]


def looks_like_lcmodel_csv(path: Path) -> bool:
    """True if ``path``'s header is an LCModel export (``Col , Row , ...``).

    This is what distinguishes the input fit table from any CSV this program
    writes into the same directory (results/QC tables start with ``structure``).
    """
    try:
        with open(path, newline="") as fh:
            header = fh.readline()
    except OSError:
        return False
    cells = [c.strip().lower() for c in header.split(",")[:2]]
    return len(cells) >= 2 and cells[0] == "col" and cells[1] == "row"


def resolve_csv_path(data_dir: Path, scan_id: str, csv_suffix: str,
                     generated_dir: Path | None = None) -> Path:
    """Locate the LCModel CSV, preferring one this pipeline produced.

    The file may be named anything: it is identified by its ``Col , Row``
    header, so CSVs written by this program (results/QC) are ignored. An exact
    ``<scan_id><csv_suffix>`` match still wins if present.

    🔑 **``generated_dir`` is searched first.** ``mrsi-recon`` writes the CSV to
    its ``--out-dir`` while the study directory holds only acquisition inputs, so
    without this the results step cannot find a fit it just produced — the
    inconsistency that made a study need a hand-copied CSV to be analysable.
    """
    searched = [Path(generated_dir)] if generated_dir is not None else []
    searched.append(data_dir)

    for folder in searched:
        exact = folder / f"{scan_id}{csv_suffix}"
        if exact.exists():
            return exact

    candidates = []
    for folder in searched:
        if folder.is_dir():
            candidates += sorted(p for p in folder.glob("*.csv")
                                 if looks_like_lcmodel_csv(p))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        where = " or ".join(str(f) for f in searched)
        raise ValueError(
            f"no LCModel CSV found in {where} (expected a .csv whose header "
            f"starts with 'Col , Row'). Run mrsi-recon into the output "
            f"directory first."
        )

    # More than one: fall back to the conventional names, then a scan_id prefix.
    for suffix in (csv_suffix, DEFAULT_CSV_SUFFIX, LEGACY_CSV_SUFFIX):
        preferred = data_dir / f"{scan_id}{suffix}"
        if preferred in candidates:
            return preferred
    by_scan = [p for p in candidates if p.name.startswith(scan_id)]
    if len(by_scan) == 1:
        return by_scan[0]
    raise ValueError(
        f"multiple LCModel CSVs in {data_dir}: {[p.name for p in candidates]}; "
        f"pass --csv-suffix to choose"
    )


@dataclass
class Gates:
    """Sub-voxel selection and quality-gating thresholds.

    All comparisons follow the workbook conventions: a sub-voxel is included when
    ``tissue% > tissue_threshold`` and both CRLB (``%SD``) values are strictly
    below their limits. The ``999`` sentinel therefore fails the CRLB gate.
    """

    tissue_threshold: float = 0.1
    #: CRLB limit on the metabolite **under study**. ``None`` (the default since
    #: 2026-08-05) means no such gate.
    #:
    #: It was 30 %. Measured on both studies, it does not filter quality — it
    #: selects on the quantity being measured. ``%SD = SD/value``, so for a given
    #: absolute uncertainty a *larger* fitted value passes more easily:
    #: rho(ratio, %SD) runs −0.53 to −0.91, and the sub-voxels it keeps have mean
    #: ratios **94-205 % higher** than the ones it rejects. Removing it moves ROI
    #: means by up to −36 % (always downward) and recovers 24-38 % more
    #: reportable rows, while the median well-determined row does not move.
    #:
    #: This is §3.2's Kreis caveat, and the regional path already obeyed it —
    #: :func:`~mrsi_pipeline.lcmodel.regional.combine_regions` selects on tissue
    #: fraction and the *reference* CRLB only. The per-voxel path was the
    #: inconsistent one. Set a number to reproduce prior work.
    metab_crlb_limit: float | None = None
    #: Raised from the workbook's 7 to 10 on 2026-08-04. On `testcsi53` the
    #: reconned Cre+PCr %SD runs median 7.0 (min 3, max 21 at the grid edge), so
    #: a limit of 7 sat exactly on the median and excluded about half the grid —
    #: a threshold that decides that much should not be inherited by accident.
    #: The legacy CSV path still reproduces the workbook by passing
    #: ``--denom-crlb 7`` explicitly.
    denom_crlb_limit: float = 10.0
    # gm/(gm+wm) gate is off by default in the redesigned (tissue-weighted)
    # pipeline; enable to reproduce the workbook's gray-matter restriction.
    gm_gate_enabled: bool = False
    gm_min: float = 0.5
    #: Spectral-quality gate on FITTED SPECTRA (regional MRSI sums and single
    #: voxels -- not sub-voxels): a fit with FWHM >= max or S/N < min is flagged
    #: (quality_pass / quality_note); its values are kept. ``auto`` picks :data:`QUALITY_PRESETS` by the acquisition's
    #: class (from the P-file's series description); ``cortical`` /
    #: ``subcortical`` force one; ``off`` disables it. See
    #: :func:`mrsi_pipeline.analysis.gates.apply_spectrum_gate`.
    quality_gate: str = "auto"
    #: Overrides of the preset thresholds (either may be given alone).
    max_fwhm_ppm: float | None = None
    min_snr: float | None = None


#: ``class -> (max FWHM ppm, min S/N)``: a fitted spectrum FAILS at
#: ``fwhm >= max`` or ``snr < min``.
#:
#: *cortical*: from the 2026-09-25 SVS-vs-MRSI acc comparison
#: (``cortical22_acc_wm75`` report): the two poorest ACC spectra (FWHM 0.057 /
#: S/N 19 and 0.048 / 23) inflated GABA 2-3x in both methods; the other 11 sat
#: at their fitting error. High-order-shimmed cortical acquisitions pass easily
#: (15x11 grid: acc 4/22 fail, wm75 2/24, rmidfront 0/22).
#:
#: *subcortical*: lines run 0.06-0.10 ppm, so the cortical numbers would flag
#: nearly everything; Glu/NAA/mI are the targets there, not GABA. At these
#: thresholds 28 % of existing subcortical fits fail, and those have median Glu
#: %SD 26 vs 13 kept (mI 37 vs 13, NAA 8 vs 4).
#:
#: FWHM uses ``>=`` because LCModel quantises it (0.043, 0.048, 0.053 ...) and
#: 0.048 was a failing value in the evidence.
QUALITY_PRESETS: dict[str, tuple[float, float]] = {
    "cortical": (0.048, 25.0),
    "subcortical": (0.10, 8.0),
}
QUALITY_GATE_MODES = ("auto", "cortical", "subcortical", "off")


@dataclass
class PipelineConfig:
    """Everything needed to run one scan through the pipeline."""

    csv_path: Path
    structure_paths: dict[str, Path]  # canonical structure name -> .txt path
    gm_path: Path | None = None
    wm_path: Path | None = None
    csf_path: Path | None = None

    metabolite_set: str = "core"  # "core" | "alt" | "all"
    alt_metabolites: list[str] = field(default_factory=list)
    denominator: str = DENOMINATOR
    #: Recon sub-voxels per acquired voxel, per axis (``zerofill / matrix``, e.g.
    #: 32/16 = 2.0). Only used to estimate the effective ROI SNR; without it the
    #: ``snr_roi_effective`` column is left blank rather than assuming √N. When
    #: left ``None`` and a pfile is available, it is auto-derived from the header.
    interp_factor: float | None = None

    #: GE P-file, when one sits in the study directory. Used to auto-derive
    #: ``interp_factor`` and to cross-check the derived grid shape. ``None`` when
    #: absent (e.g. a scan delivered without raw data) — both are then skipped.
    pfile_path: Path | None = None

    #: The recon grid the CSV was fitted on (``None`` = the default, 32). Must be
    #: the fit's own -- from its manifest -- or the grid cross-check and the
    #: interp factor describe a different grid from the spectra.
    zerofill: int | None = None

    gates: Gates = field(default_factory=Gates)

    def __post_init__(self) -> None:
        self.csv_path = Path(self.csv_path).expanduser()
        self.structure_paths = {
            k: Path(v).expanduser() for k, v in self.structure_paths.items()
        }
        if self.gm_path is not None:
            self.gm_path = Path(self.gm_path).expanduser()
        if self.wm_path is not None:
            self.wm_path = Path(self.wm_path).expanduser()
        if self.csf_path is not None:
            self.csf_path = Path(self.csf_path).expanduser()
        if self.pfile_path is not None:
            self.pfile_path = Path(self.pfile_path).expanduser()
        if self.metabolite_set not in ("core", "alt", "all"):
            raise ValueError(
                f"metabolite_set must be 'core', 'alt', or 'all'; got {self.metabolite_set!r}"
            )

    @classmethod
    def from_scan_dir(
        cls,
        data_dir: str | Path,
        scan_id: str,
        *,
        csv_suffix: str = DEFAULT_CSV_SUFFIX,
        structures: list[str] | None = None,
        generated_dir: str | Path | None = None,
        **kwargs,
    ) -> "PipelineConfig":
        """Build a config from the files for ``scan_id`` in ``data_dir``.

        Expects ``<scan_id><csv_suffix>`` and one or more
        ``<scan_id>_percentages_<token>.txt`` files. If ``structures`` is not
        given, every non-reserved region file is discovered automatically and
        each ROI is labelled by its file token. gm/wm files are picked up when
        present (for the optional gm/(gm+wm) gate).
        """
        data_dir = Path(data_dir).expanduser()
        gen = Path(generated_dir).expanduser() if generated_dir is not None else None

        def seg(token: str) -> Path:
            return resolve_structure_path(data_dir, scan_id, token, gen)

        if structures is None:
            structures = discover_structure_tokens(data_dir, scan_id, gen)
            if not structures:
                # Show the absolute location searched so a relative-path mistake
                # (e.g. "testcsi_test" vs "~/Desktop/testcsi_test") is obvious.
                raise ValueError(
                    f"no '{scan_id}_percentages_*.txt' region files found in "
                    f"{data_dir.resolve()}"
                )

        structure_paths = {
            token: resolve_structure_path(data_dir, scan_id, token, gen)
            for token in structures
        }
        gm_path = seg(GM_TOKEN)
        wm_path = seg(WM_TOKEN)
        csf_path = seg(CSF_TOKEN)
        # A caller-supplied pfile_path wins; otherwise discover one in the folder.
        kwargs.setdefault("pfile_path", discover_pfile(data_dir))
        return cls(
            csv_path=resolve_csv_path(data_dir, scan_id, csv_suffix, gen),
            structure_paths=structure_paths,
            gm_path=gm_path if gm_path.exists() else None,
            wm_path=wm_path if wm_path.exists() else None,
            csf_path=csf_path if csf_path.exists() else None,
            **kwargs,
        )

    @classmethod
    def from_recon(
        cls,
        data_dir: str | Path,
        scan_id: str,
        csv_path: str | Path,
        *,
        pfile_path: str | Path | None = None,
        structures: list[str] | None = None,
        generated_dir: str | Path | None = None,
        **kwargs,
    ) -> "PipelineConfig":
        """Build a config around a CSV the recon just wrote.

        The two halves of a study live in different places once the fits are
        produced here rather than imported: the CSV lands in the output root, so
        it is passed in rather than discovered, and — unlike
        :meth:`from_scan_dir` — no ``.csv`` is looked for in ``data_dir``. That
        lookup is the reason a study holding only a P-file, a T1 and a phase map
        used to fail before it had been fitted at all.

        The regions come from **both** places, ``generated_dir`` winning. Local
        segmentation writes its ``.txt`` files beside the CSV, while regions
        that no segmentation can supply — ``middle3x3``, ``UR3x3``, and any
        hand-supplied ``_external`` list — stay with the study. Looking in only
        one tree would drop half of a normal study's ROIs.

        ``from_scan_dir`` remains for the legacy path, where an externally
        produced CSV *is* the input.
        """
        data_dir = Path(data_dir).expanduser()

        gen = Path(generated_dir).expanduser() if generated_dir is not None else None

        if structures is None:
            structures = discover_structure_tokens(data_dir, scan_id, gen)
            if not structures:
                where = f"{data_dir.resolve()}"
                if gen is not None:
                    where += f" or {gen.resolve()}"
                raise NoRegionFiles(
                    f"no '{scan_id}_percentages_*.txt' region files found in "
                    f"{where}"
                )

        def seg(token: str) -> Path:
            return resolve_structure_path(data_dir, scan_id, token, gen)

        gm_path = seg(GM_TOKEN)
        wm_path = seg(WM_TOKEN)
        csf_path = seg(CSF_TOKEN)
        kwargs.setdefault("pfile_path", pfile_path or discover_pfile(data_dir))
        return cls(
            csv_path=Path(csv_path).expanduser(),
            structure_paths={
                token: resolve_structure_path(data_dir, scan_id, token, gen)
                for token in structures
            },
            gm_path=gm_path if gm_path.exists() else None,
            wm_path=wm_path if wm_path.exists() else None,
            csf_path=csf_path if csf_path.exists() else None,
            **kwargs,
        )
