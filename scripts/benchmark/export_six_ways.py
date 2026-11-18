"""Export the ACC background six-ways simulation to NIfTI-MRS for Osprey (RH, 2026-11-01).

Reads ``~/Desktop/ideal_ref/background_six_ways/benchmark_manifest.json`` and, per
condition, writes into ``<set>/nifti_mrs/``:

* ``<condition>_draws.nii.gz``: the 100 noisy draws, ``[1, 1, 1, 4096, 100]``, DIM_DYN;
* ``<condition>_noiseless.nii.gz``: the noiseless FID.

Each file's header carries TE/TR, the spectrometer frequency of the data (the
control's HZPPPM), and a ``SpectroSurfer`` user key with the condition, LCModel FWHM
and S/N, the noise sigma and the truth ratios, so a file is self-describing. There is
no water reference: the set is scored as ratios to tCr. Data only, no subject data.

    uv run --extra imaging python scripts/benchmark/export_six_ways.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from mrs_core.lcmodel.raw import read_raw

from mrsi_pipeline.io.nifti_mrs import write_svs

#: the six-ways set; SIX_WAYS_SET selects another (e.g. background_six_ways_G3.85)
SET = Path(os.environ.get("SIX_WAYS_SET", "~/Desktop/ideal_ref/background_six_ways")).expanduser()
TE_S, TR_S = 0.030, 2.0
#: The simulated acquisition: the GE sLASER (testcsi35 template, psd slaser_cni).
SEQUENCE = "slaser_cni"


def control_value(control: Path, key: str) -> float:
    m = re.search(rf"^\s*{key}\s*=\s*(\S+)", control.read_text(), re.M | re.I)
    if not m:
        raise SystemExit(f"{key} missing from {control}")
    return float(m.group(1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", type=Path, default=SET)
    a = ap.parse_args()
    root = a.set.expanduser()
    man = json.loads((root / "benchmark_manifest.json").read_text())
    out = root / "nifti_mrs"
    written = []
    for c in man["conditions"]:
        folder = root / c["folder"]
        ctrl = folder / "r000.CONTROL"
        cf, dwell = control_value(ctrl, "HZPPPM"), control_value(ctrl, "DELTAT")
        draws = sorted(folder.glob("r[0-9][0-9][0-9].RAW"))
        fids = np.stack([read_raw(p)[0] for p in draws])
        clean = read_raw(folder / "noiseless.RAW")[0]
        info = {k: c[k] for k in ("condition", "background", "target_fwhm_ppm", "lcmodel_fwhm_ppm",
                                  "mean_lcmodel_snr", "noise_sigma_per_point", "noise_seeds")}
        user = {"SpectroSurfer": (dict(info, truth_ratio_to_tcr=man["truth_ratio_to_tcr"],
                                       truth_tcr_mM=man["truth_tcr_mM"]),
                                  "Simulation provenance and truth (background_six_ways.py)")}
        common = dict(dwell_s=dwell, spectrometer_frequency_mhz=cf, echo_time_s=TE_S,
                      repetition_time_s=TR_S, user=user, sequence=SEQUENCE)
        written.append(write_svs(out / f"{c['condition']}_draws", fids,
                                 original_file=[p.name for p in draws], **common))
        written.append(write_svs(out / f"{c['condition']}_noiseless", clean,
                                 original_file="noiseless.RAW", **common))
        print(f"{c['condition']}: {len(draws)} draws, cf {cf:.6f} MHz, dwell {dwell:g} s")
    print(f"wrote {len(written)} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
