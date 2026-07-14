"""Pipeline configuration: paths, structures, metabolite set, and gate thresholds.

Kept dependency-light (dataclasses + stdlib) so it can be imported by the core,
the CLI, and the GUI without pulling in pandas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --- Canonical vocabulary -------------------------------------------------

#: Metabolite whose ``/Cre+PCr`` ratio is the reference denominator.
DENOMINATOR = "Cre+PCr"

#: Default (core) metabolites, matching the workbook's Overview tabs. Names are
#: the exact LCModel CSV column labels.
CORE_METABOLITES = ["NAA", "Gln", "Glu", "Glu+Gln"]

#: Canonical ROI structure name -> filename token used in
#: ``<scan>_percentages_<token>.txt``.
STRUCTURE_FILE_TOKENS = {
    "putamen": "put",
    "caudate": "caud",
    "globus_pallidus": "pal",
    "thalamus": "thal",
    "insula": "ins",
    "accumbens": "nacc",
}

#: Tissue-class segmentation files (used for gm/(gm+wm) and QC, not ROIs).
GM_TOKEN = "gm"
WM_TOKEN = "wm"
#: Union-of-subcortical-structures file (QC only).
SUBCORT_TOKEN = "subcort"


@dataclass
class Gates:
    """Sub-voxel selection and quality-gating thresholds.

    All comparisons follow the workbook conventions: a sub-voxel is included when
    ``tissue% > tissue_threshold`` and both CRLB (``%SD``) values are strictly
    below their limits. The ``999`` sentinel therefore fails the CRLB gate.
    """

    tissue_threshold: float = 0.1
    metab_crlb_limit: float = 30.0
    denom_crlb_limit: float = 7.0
    # gm/(gm+wm) gate is off by default in the redesigned (tissue-weighted)
    # pipeline; enable to reproduce the workbook's gray-matter restriction.
    gm_gate_enabled: bool = False
    gm_min: float = 0.5


@dataclass
class PipelineConfig:
    """Everything needed to run one scan through the pipeline."""

    csv_path: Path
    structure_paths: dict[str, Path]  # canonical structure name -> .txt path
    gm_path: Path | None = None
    wm_path: Path | None = None

    metabolite_set: str = "core"  # "core" | "alt" | "all"
    alt_metabolites: list[str] = field(default_factory=list)
    denominator: str = DENOMINATOR

    gates: Gates = field(default_factory=Gates)

    def __post_init__(self) -> None:
        self.csv_path = Path(self.csv_path)
        self.structure_paths = {k: Path(v) for k, v in self.structure_paths.items()}
        if self.gm_path is not None:
            self.gm_path = Path(self.gm_path)
        if self.wm_path is not None:
            self.wm_path = Path(self.wm_path)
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
        csv_suffix: str = "_r_subcort_fixed.csv",
        structures: list[str] | None = None,
        **kwargs,
    ) -> "PipelineConfig":
        """Build a config by discovering the standard files for ``scan_id``.

        Expects files named ``<scan_id>_percentages_<token>.txt`` and
        ``<scan_id><csv_suffix>`` inside ``data_dir``.
        """
        data_dir = Path(data_dir)
        structures = structures or list(STRUCTURE_FILE_TOKENS)

        def seg(token: str) -> Path:
            return data_dir / f"{scan_id}_percentages_{token}.txt"

        structure_paths = {
            name: seg(STRUCTURE_FILE_TOKENS[name]) for name in structures
        }
        return cls(
            csv_path=data_dir / f"{scan_id}{csv_suffix}",
            structure_paths=structure_paths,
            gm_path=seg(GM_TOKEN),
            wm_path=seg(WM_TOKEN),
            **kwargs,
        )
