"""Sessions, paths and shared readers for the CSF-null suppression analyses.

Everything is written under WORK, outside the repo. troy is not cleared for
figures: these numbers are for the method, not for publication images.
"""
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_ROOT = Path.home() / "Desktop/MRS_data"
GUI_OUTPUT = Path.home() / "Desktop/GUI_output"
WORK = Path(os.environ.get("CSF_NULL_WORK", Path.home() / "Desktop/csf_null_work")).expanduser()
#: Zero-filled sub-voxels are correlated: SE uses N_eff = N / f², f = 32 / 16.
F2 = 4.0


@dataclass(frozen=True)
class Session:
    study: str        # folder under DATA_ROOT, and the GUI_output prefix of its segmentation
    default: str      # P-file stem of the default-suppression run
    null: str         # P-file stem of the CSF-null run (acquired second in both sessions)
    note: str

    @property
    def data(self) -> Path:
        return DATA_ROOT / self.study

    def labels_dir(self) -> Path:
        return GUI_OUTPUT / f"{self.study}_seg" / self.study / "mri"


SESSIONS = {
    # Final CSF-null VAPOR: absolute CSF residual about halved. Oblique, ACC in the grid.
    "troy_9_18": Session("troy_3t2_csf_null_9_18_26", "P27648", "P28160",
                         "series 8_1 default / 8_2 final CSF-null train"),
    # Earlier train: CSF residual unchanged in absolute terms, its SHARE of the
    # residual halved by raising the tissue residual (RH). Axial, no ACC.
    "troy_9_14": Session("troy_3t2_csf_null_9_14_26", "P15360", "P15872",
                         "series 4_1 default / 4_2 earlier CSF-null train"),
}
RUNS = ("default", "null")
ECC = ("on", "off")
#: Recon variants beyond ECC on/off: name -> extra mrsi-recon arguments.
VARIANTS = {"on": [], "off": ["--no-ecc-zf", "--no-ecc-per-coil"],
            "kirchner": ["--spatial", "kirchner", "--b0-source", "water"],
            "ecc64": ["--spatial", "kirchner", "--b0-source", "ecc"]}


def session_from_argv() -> tuple[str, Session]:
    if len(sys.argv) < 2 or sys.argv[1] not in SESSIONS:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} SESSION [VARIANT ...]   "
                         f"({', '.join(SESSIONS)}; variants {', '.join(VARIANTS)})")
    return sys.argv[1], SESSIONS[sys.argv[1]]


def variants_from_argv(default=ECC) -> tuple[str, ...]:
    """Variants named after the session on the command line (default: ECC on/off)."""
    names = tuple(sys.argv[2:]) or tuple(default)
    unknown = [v for v in names if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variant(s) {unknown}; known: {list(VARIANTS)}")
    return names


def scan_id(name: str, run: str) -> str:
    return f"{name}_{run}"


def out_dir(name: str, ecc: str) -> Path:
    return WORK / name / f"ecc_{ecc}"


def manifest(name: str, run: str, ecc: str) -> dict:
    return json.loads((out_dir(name, ecc) / f"{scan_id(name, run)}_recon_manifest.json").read_text())


def mask_value(col: int, row: int, cols, rows) -> int:
    """``grid.reconcile`` order: columns are the inner loop, 1-based."""
    return (row - min(rows)) * len(cols) + (col - min(cols)) + 1


def subvoxel_fits(name: str, run: str, ecc: str) -> dict[int, dict]:
    """Per sub-voxel LCModel FWHM (Hz), Cre+PCr %SD and SNR, keyed by mask_value."""
    man = manifest(name, run, ecc)
    hz_per_ppm = man["acquisition"]["center_frequency_mhz"]
    rows = list(csv.reader(open(man["csv"])))
    h = [c.strip() for c in rows[0]]
    ic, ir = h.index("Col"), h.index("Row")
    iw, isn, isd = h.index("FWHM (ppm)"), h.index("SNR"), h.index("Cre+PCr") + 1
    d = [(int(r[ic]), int(r[ir]), r) for r in rows[1:]]
    cols, rws = {c for c, _, _ in d}, {r for _, r, _ in d}
    return {mask_value(c, r, cols, rws): {"fwhm_hz": float(x[iw]) * hz_per_ppm,
                                          "sd_tcr": float(x[isd]), "snr": float(x[isn])}
            for c, r, x in d}


def usable(v: dict) -> bool:
    return v["fwhm_hz"] > 0 and v["sd_tcr"] < 999


def fractions_of(name: str, token: str) -> np.ndarray | None:
    """``<scan>_percentages_<token>.txt`` in mask_value order, or ``None`` when the
    token is absent from this grid (e.g. no acc in the 9/14 axial slab)."""
    path = out_dir(name, "on") / f"{scan_id(name, 'default')}_percentages_{token}.txt"
    if not path.is_file():
        return None
    return np.array([float(l.split()[1]) for l in path.read_text().splitlines()[1:]])


def csf_split(name: str, s: Session) -> tuple[np.ndarray, np.ndarray]:
    """(ventricular, sulcal) CSF fraction per sub-voxel, from the same lattice the tokens use.

    Ventricular = FastSurfer's CSF labels; sulcal = unlabelled voxels inside the
    brain mask (``segmentation.project.mark_sulcal_csf``). They sum to the csf token.
    """
    from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
    from mrsi_pipeline.segmentation.project import (CSF_LABELS, SULCAL_CSF_LABEL, fractions,
                                                    load_label_volume, mark_sulcal_csf,
                                                    sample_labels)
    mri = s.labels_dir()
    lab, _ = mark_sulcal_csf(load_label_volume(mri / "aparc.DKTatlas+aseg.deep.mgz"),
                             load_label_volume(mri / "mask.mgz"))
    smp = sample_labels(lab, read_mrsi_geometry(s.data / f"{s.default}.7"))
    vent, sulc = fractions(smp, CSF_LABELS), fractions(smp, {SULCAL_CSF_LABEL})
    csf = fractions_of(name, "csf")
    assert np.allclose(vent + sulc, csf, atol=1e-3), "ventricular + sulcal != csf token"
    return vent, sulc
