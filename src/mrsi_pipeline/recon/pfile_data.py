"""Read multi-coil k-space out of a GE P-file.

``imaging/pfile.py`` reads the header only — it calls ``Pfile.__new__`` +
``read_header()`` specifically to bypass spec2nii's missing ``probe-sl3`` data
mapper. This module supplies the data path spec2nii cannot.

Layout, taken from the header rather than assumed:

* data begins at ``rdb_hdr_off_data``;
* samples are **int32** pairs (``point_size == 4``), real then imaginary — read
  as float32 and every value comes out NaN;
* each coil holds ``da_yres`` frames of ``frame_size`` complex points, where
  ``da_yres == matrix² + 1``;
* **frame 0 of every coil is zero padding** and is skipped. The MATLAB does the
  same, via a ``kx*frame_size`` offset that starts at 1. It is *not* a noise
  reference — verified all-zero — so coil-noise covariance has to come from
  somewhere else (``docs/recon-plan.md`` §3.10).

Coils are yielded one at a time. Combination is an accumulation, so streaming
keeps peak memory at one coil (~8 MB) rather than the whole file (~257 MB).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from ..imaging.pfile import _f, _read_header

#: Bytes per complex sample (two int32).
_BYTES_PER_COMPLEX = 8


def _first_present(hdr, *names: str) -> float:
    """Value of the first header field that exists, else raise."""
    for name in names:
        try:
            return _f(hdr, name)
        except (AttributeError, TypeError):
            continue
    raise ValueError(f"P-file header has none of: {names}")


def frames_per_coil(hdr, n_coils: int, points: int) -> int:
    """Frames per receiver (``da_yres``). spec2nii's map of the older headers
    (rdbm rev 20, software release 21) does not include ``da_yres``; there it comes
    from the header's raw data size (``raw_pass_size``) over coils x points x 8
    bytes. The callers still check the count against the matrix and file size."""
    try:
        return int(_first_present(hdr, "rhr_rh_da_yres", "rh_da_yres"))
    except ValueError:
        raw = int(_first_present(hdr, "rhr_rh_raw_pass_size", "rh_raw_pass_size"))
        per = n_coils * points * _BYTES_PER_COMPLEX
        if raw <= 0 or raw % per:
            raise ValueError(f"P-file header has no da_yres, and its raw data size {raw} "
                             f"is not a whole number of {n_coils}-coil x {points}-point frames")
        return raw // per


#: Nominal proton frequency at 3 T (MHz, hence MHz/ppm). Only a fallback for a
#: header that does not carry ``ps_mps_freq`` — prefer the measured value.
DEFAULT_HZPPM = 127.765093


@dataclass(frozen=True)
class PfileLayout:
    """Where the spectral data sits, and how it is shaped."""

    offset: int  # first data byte
    n_coils: int
    frames_per_coil: int  # includes the skipped padding frame
    points: int  # complex points per frame
    matrix: tuple[int, int]  # acquired CSI matrix (nx, ny)
    spectral_width: float = 5000.0  # Hz; dwell = 1 / spectral_width
    #: Proton resonance frequency, MHz — numerically also MHz/ppm, so it is the
    #: ppm<->Hz scale for every spectrum derived from this file. Read from the
    #: header rather than assumed: the nominal 3 T value 127.765093 was hardcoded
    #: throughout and is 0.026 % off this scanner's actual 127.798625.
    hzppm: float = DEFAULT_HZPPM
    #: ``rhi_freq_dir``, the operator's phase/frequency swap. 2 is the
    #: orientation every validated study was acquired in; 1 (testcsi54, 56)
    #: puts the image on the grid rotated by 90 deg, which the recon undoes
    #: (``spatial.reorient_freq_dir``; RH, 2026-11-28).
    freq_dir: int = 2

    @property
    def acquired_frames(self) -> int:
        """Frames holding real k-space, i.e. excluding the padding frame."""
        return self.matrix[0] * self.matrix[1]

    @property
    def bytes_per_coil(self) -> int:
        return self.frames_per_coil * self.points * _BYTES_PER_COMPLEX

    def expected_size(self) -> int:
        return self.offset + self.n_coils * self.bytes_per_coil


def _center_frequency_mhz(hdr) -> float:
    """Proton frequency in MHz from ``ps_mps_freq``, which GE stores in 0.1 Hz.

    Falls back to the nominal 3 T value rather than failing: a study whose
    header lacks the field still reconstructs, just on the old assumption.
    """
    try:
        raw = _first_present(hdr, "rhr_rh_ps_mps_freq", "rh_ps_mps_freq")
    except ValueError:
        return DEFAULT_HZPPM
    mhz = float(raw) / 1e7  # 0.1 Hz -> Hz -> MHz
    # A proton frequency far from the plausible 1.5-7 T range means the field is
    # not in the units assumed, and silently scaling every ppm axis by a wrong
    # constant is worse than keeping the nominal value.
    return mhz if 60.0 < mhz < 300.0 else DEFAULT_HZPPM


def read_layout(path: str | Path) -> PfileLayout:
    """Derive the data layout from the P-file header, and check it against size.

    Raises ``ValueError`` if the file size does not match what the header
    implies — that mismatch means the layout has been misread, and every voxel
    downstream would be built from the wrong bytes.
    """
    path = Path(path)
    if str(path).endswith((".nii", ".nii.gz")):
        from .nifti_grid import layout_from_nifti      # a NIfTI-MRS grid
        return layout_from_nifti(path)
    hdr = _read_header(path)

    offset = int(_first_present(hdr, "rhr_rdb_hdr_off_data", "rdb_hdr_off_data"))
    points = int(_first_present(hdr, "rhr_rh_frame_size", "rh_frame_size"))
    nx = int(_first_present(hdr, "rhr_xcsi", "rh_xcsi"))
    ny = int(_first_present(hdr, "rhr_ycsi", "rh_ycsi"))

    # Coil count from the receiver range, never hardcoded: the MATLAB variants
    # disagree (piglet_siam says 16, snr_fwhm says 32) and both study P-files
    # are 32.
    start = int(_first_present(hdr, "rhr_rh_dab[0]_start_rcv", "rh_dab[0]_start_rcv"))
    stop = int(_first_present(hdr, "rhr_rh_dab[0]_stop_rcv", "rh_dab[0]_stop_rcv"))
    n_coils = stop - start + 1
    if n_coils < 1:
        raise ValueError(f"{path.name}: receiver range {start}..{stop} is empty")
    frames = frames_per_coil(hdr, n_coils, points)

    layout = PfileLayout(
        offset=offset, n_coils=n_coils, frames_per_coil=frames,
        points=points, matrix=(nx, ny),
        spectral_width=_first_present(hdr, "rhr_spectral_width", "rhr_rh_user0"),
        hzppm=_center_frequency_mhz(hdr),
        freq_dir=int(getattr(hdr, "rhi_freq_dir", 2) or 2),
    )

    if frames != layout.acquired_frames + 1:
        raise ValueError(
            f"{path.name}: {frames} frames per coil but the {nx}x{ny} matrix "
            f"implies {layout.acquired_frames} + 1 padding"
        )
    actual = path.stat().st_size
    if actual != layout.expected_size():
        raise ValueError(
            f"{path.name}: file is {actual} bytes, but the header implies "
            f"{layout.expected_size()} ({n_coils} coils x {frames} frames x "
            f"{points} points). The data layout has been misread."
        )
    return layout


def read_coil_kspace(
    path: str | Path, coil: int, layout: PfileLayout | None = None
) -> np.ndarray:
    """One coil's k-space as ``(nx, ny, points)`` complex.

    The padding frame is dropped and the remaining frames are laid out with
    **kx varying fastest**, matching the MATLAB's index arithmetic.
    """
    path = Path(path)
    layout = layout or read_layout(path)
    if not 0 <= coil < layout.n_coils:
        raise IndexError(f"coil {coil} out of range 0..{layout.n_coils - 1}")

    nx, ny = layout.matrix
    # Skip this coil's block, then its padding frame.
    start = layout.offset + coil * layout.bytes_per_coil + layout.points * _BYTES_PER_COMPLEX
    count = layout.acquired_frames * layout.points * 2
    raw = np.fromfile(path, dtype="<i4", count=count, offset=start)
    if raw.size != count:
        raise ValueError(
            f"{path.name}: coil {coil} is short — wanted {count} int32, got {raw.size}"
        )

    data = (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32))
    # Frames arrive ky-major with kx fastest; transpose to (kx, ky, t).
    kspace = data.reshape(ny, nx, layout.points).transpose(1, 0, 2)
    # The MATLAB stores each frame at fid_4d(kx, matrix_size+1-ky, :), i.e. the
    # ky axis runs backwards. Reproduce that here rather than in the FFT step:
    # it is part of mapping frames onto k-space, not part of the transform. An
    # unflipped axis mirrors the image and, on a square grid, does so invisibly.
    #
    # ⚠️ KNOWN, DELIBERATE, AND NOT FIXED HERE. Reversing an EVEN-length axis
    # maps index i to n-1-i, which moves k=0 from n/2 to n/2 - 1, so ky's origin
    # sits one sample off kx's. Measured against SAGE's own export
    # (Desktop/coil10/*.sdf): rolling by +1 here, together with the ifftshift in
    # kspace_to_image, reproduces SAGE's spectra to a single global phase --
    # spread 0.01 deg over all 256 voxels, against 157.5 deg per column without
    # it -- and improves Fermi agreement (min |corr| 0.9273 -> 0.9506).
    #
    # 🔑 It is NOT applied, on RH's decision, because it also re-centres the
    # Fermi window on ky and that COSTS REAL VOXELS. On testcsi30 s8 it breaks
    # five sub-voxels, all in columns 9-12 / rows 11-16 -- the out-of-band lipid
    # corner -- and not marginally: Cre+PCr %SD 5->21, 9->28, 7->18, with one
    # of them (9,14) at tissue fraction 0.65, higher than most voxels that
    # survive. One voxel (12,15) improves, 13->7.
    #
    # If a correctly centred filter made the lipid corner WORSE, then either the
    # old mis-centring was accidentally suppressing fringe lipid or the roll is
    # right about phase and wrong about where it leaves the window. Those are
    # not yet distinguishable, so the phase half ships and this half waits.
    return kspace[:, ::-1, :]


def iter_coil_kspace(
    path: str | Path, layout: PfileLayout | None = None
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(coil_index, kspace)`` for every coil, one at a time.

    Streaming is what keeps this tractable: combination accumulates, so only one
    coil needs to be resident even though the file is ~257 MB.
    """
    path = Path(path)
    layout = layout or read_layout(path)
    for coil in range(layout.n_coils):
        yield coil, read_coil_kspace(path, coil, layout)
