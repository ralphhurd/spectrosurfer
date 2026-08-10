"""Write a simulated study out as a **GE P-file**, readable by the whole pipeline.

Why bother, when :mod:`~mrsi_pipeline.sim.phantom` can already feed
``apply_spatial_path`` directly: a P-file exercises the code the *real* studies
enter through — ``read_layout``, ``iter_coil_kspace``, the frame ordering, the
coil loop, the geometry parser — none of which the in-memory phantom touches. A
simulated P-file sitting beside ``testcsi_test`` and ``testcsi_legacy`` can be
run through ``mrsi-recon`` exactly as a real study is, and its answer is known.

**The header is copied verbatim from a template P-file.** Nothing here parses or
synthesises GE header fields: geometry, prescription, frequency and coil count
all come from the template, so the simulated study inherits a real, consistent
prescription and the geometry parser sees what it expects. Only the data block
is replaced.

⚠️ **The output is therefore only as valid as its template.** It carries the
template's exam/series identifiers, so treat it as derived data: it is a
simulation wearing a real study's header, not a de-identified real scan.

Layout, mirroring :func:`~mrsi_pipeline.recon.pfile_data.read_coil_kspace`
exactly — this module is its inverse and must move with it:

* ``offset`` bytes of header, copied;
* per coil: **one padding frame**, then ``nx * ny`` acquired frames;
* each frame is ``points`` complex samples as little-endian **int32 pairs**;
* frames run **ky-major with kx fastest**, and the **ky axis is reversed**.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..recon.pfile_data import PfileLayout, read_layout

#: Bytes per complex sample: two int32. Must match ``pfile_data``.
_BYTES_PER_COMPLEX = 8

#: Peak |sample| the written int32 data is scaled to. GE stores raw ADC counts,
#: and the reader casts to float32 without rescaling, so the absolute value is
#: arbitrary — but it must be large enough that int32 rounding is negligible and
#: small enough not to clip. 2^28 leaves 3 bits of headroom against the int32
#: maximum while keeping quantisation ~9 orders below the peak.
DEFAULT_PEAK_COUNTS = float(2 ** 28)


@dataclass
class WrittenPfile:
    """What was written, for the caller to check rather than assume."""

    path: Path
    layout: PfileLayout
    n_coils: int
    scale: float
    clipped: int

    @property
    def size_matches(self) -> bool:
        return self.path.stat().st_size == self.layout.expected_size()


def frames_from_kspace(kspace: np.ndarray, layout: PfileLayout) -> np.ndarray:
    """``(nx, ny, points)`` k-space -> the file's frame order, complex.

    The exact inverse of the reshape/flip in ``read_coil_kspace``.
    """
    nx, ny = layout.matrix
    if kspace.shape != (nx, ny, layout.points):
        raise ValueError(
            f"k-space {kspace.shape} does not match this layout's "
            f"({nx}, {ny}, {layout.points})"
        )
    # read does: reshape(ny, nx, points).transpose(1, 0, 2) then [:, ::-1, :]
    return kspace[:, ::-1, :].transpose(1, 0, 2).reshape(-1, layout.points)


def write_pfile(
    template: str | Path,
    out_path: str | Path,
    coil_kspace,
    *,
    peak_counts: float = DEFAULT_PEAK_COUNTS,
    scale: float | None = None,
) -> WrittenPfile:
    """Write ``coil_kspace`` into a copy of ``template``'s header.

    ``coil_kspace`` is an iterable of ``(nx, ny, points)`` complex arrays, one
    per coil, in coil order. It must yield exactly ``layout.n_coils`` of them —
    a short iterable is an error rather than a silently truncated file.

    A single ``scale`` is applied to **every** coil, so relative coil amplitudes
    survive; it is chosen from the first coil unless given explicitly. Pass
    ``scale`` when writing several files that must stay comparable.
    """
    template, out_path = Path(template), Path(out_path)
    layout = read_layout(template)
    header = template.open("rb").read(layout.offset)
    if len(header) != layout.offset:
        raise ValueError(f"{template.name}: header short — file truncated?")

    pad = np.zeros(layout.points * 2, dtype="<i4")
    clipped = 0
    written = 0
    limit = np.iinfo(np.int32).max

    with out_path.open("wb") as fh:
        fh.write(header)
        for kspace in coil_kspace:
            k = np.asarray(kspace, dtype=np.complex128)
            if scale is None:
                peak = float(np.abs(k).max())
                scale = peak_counts / peak if peak else 1.0
            frames = frames_from_kspace(k, layout) * scale
            flat = np.empty(frames.size * 2, dtype=np.float64)
            flat[0::2] = frames.real.ravel()
            flat[1::2] = frames.imag.ravel()
            clipped += int(np.count_nonzero(np.abs(flat) > limit))
            np.clip(flat, -limit, limit, out=flat)
            fh.write(pad.tobytes())                     # the skipped frame
            fh.write(np.rint(flat).astype("<i4").tobytes())
            written += 1

    if written != layout.n_coils:
        out_path.unlink(missing_ok=True)
        raise ValueError(
            f"expected {layout.n_coils} coils to match the template header, "
            f"got {written} — the file would be unreadable, so nothing written"
        )
    return WrittenPfile(path=out_path, layout=layout, n_coils=written,
                        scale=float(scale or 1.0), clipped=clipped)
