"""All six simulated conditions as series of ONE study (RH, 2026-10-18).

``MRS_data/mrsi_sims/sim_cortical``: exam 9901, T1 series 2, MRSI series 8-13 (the
six conditions of ``build_mrsi_sims.py``, rebuilt from their calibrated knobs and
seeds, so the data are identical), plus an ACC single-voxel anchor (series 15,
``build_sim_svs``). Truth in ``mrsi_sims/truth/sim_cortical/``.

    uv run --extra imaging python scripts/synthetic/build_sim_cortical.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_mrsi_sims import COILS, OUT, template  # noqa: E402

from mrsi_pipeline.synthetic.mrsi import SessionSpec  # noqa: E402
from mrsi_pipeline.synthetic.study import build_multiseries  # noqa: E402

STUDY = "sim_cortical"
FIRST_SERIES = 8


def series_plan() -> list[tuple[int, SessionSpec, str]]:
    """The six calibrated conditions: from the one-study manifest, or from the
    one-study-per-condition manifest ``build_mrsi_sims.py`` writes."""
    m = json.loads((OUT / "study_manifest.json").read_text())
    entries = m.get("mrsi_series") or [dict(s, series=FIRST_SERIES + i)
                                       for i, s in enumerate(m["sessions"])]
    return [(e["series"], SessionSpec(**e["spec"]),
             f"sim fwhm{e['fwhm_condition']} snr{e['snr_fraction']}") for e in entries]


def main():
    build_multiseries(OUT, STUDY, template(), series_plan(), coil_cache=COILS)


if __name__ == "__main__":
    main()
