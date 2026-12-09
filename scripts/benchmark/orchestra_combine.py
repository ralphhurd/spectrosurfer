"""Combine Orchestra's per-channel MRSI volumes with SpectroSurfer's coil combination.

Runs on cnivoxel after ``orchestra_recon.m``, with the deployed pipeline's Python, so the
~270 MB per-coil file never leaves the machine. The combination is
``mrsi_pipeline.recon.recon.combine_coils`` -- the same first-point phase alignment and
|s0|^2 weighting as ``mrsi-recon`` -- applied per voxel to Orchestra's images.

    python orchestra_combine.py <stem>      # reads <stem>_coils.bin + <stem>.json,
                                            # writes <stem>_combined.npy [x, y, points]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from mrsi_pipeline.recon.recon import combine_coils


def main(stem: str) -> int:
    meta = json.loads(Path(f"{stem}.json").read_text())
    n, nx, ny = (int(v) for v in meta["shape"])
    nch = int(meta["channels"])
    raw = np.memmap(f"{stem}_coils.bin", "<f4", "r")
    if raw.size != 2 * n * nx * ny * nch:
        raise ValueError(f"{stem}_coils.bin: {raw.size} floats, expected {2 * n * nx * ny * nch}")
    # MATLAB column-major (re/im, point, x, y, channel) == C order (channel, y, x, point, re/im)
    a = raw.reshape(nch, ny, nx, n, 2)

    def coils():
        for c in range(nch):
            z = (a[c, ..., 0] + 1j * a[c, ..., 1]).astype(np.complex64)   # [y, x, point]
            yield np.ascontiguousarray(z.transpose(1, 0, 2))              # [x, y, point]

    combined = combine_coils(coils(), what=stem)
    np.save(f"{stem}_combined.npy", combined)
    print(f"ORCHESTRA_COMBINE_OK {combined.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
