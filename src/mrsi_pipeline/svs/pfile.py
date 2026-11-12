"""Read a single-voxel P-file: split the water reference from the averages.

The bytes are laid out exactly as the MRSI file — ``offset + coil * frames *
points * 8``, interleaved ``int32`` real/imaginary — but the *frames mean
something else*. In MRSI a frame is a phase encode; here it is an average, and
the first few are unsuppressed water. That is why
:func:`~mrsi_pipeline.recon.pfile_data.read_layout` cannot be reused: it asserts
``frames == nx*ny + 1``, which is a real guard for MRSI and simply false here.

Measured on ``32599_8_1_pfile.7`` (and identical for series 9)::

    frame 0        padding, all zero        (as MRSI)
    frames 1-8     unsuppressed water       ~40x larger early-FID amplitude
    frames 9-204   196 suppressed averages  matches rhi_user4 = 196

**The 8 water frames are not homogeneous** (RH, from the SAGE display). They are
four pairs::

    frames 1-2   metabolite phase, Tx at water    +90 deg,  |t0| 4.05e6
    frames 3-4   inversion of 1-2                -104 deg,  |t0| 4.93e6
    frames 5-6   reference at Rx Tx               +92 deg,  |t0| 4.00e6
    frames 7-8   inversion of 5-6                -104 deg,  |t0| 4.85e6

The **non-inverted** pairs carry the metabolite phase — the 196 suppressed
averages sit at +94 deg, matching 1-2 and 5-6 rather than 3-4 and 7-8. Note the
inverted frames are ~22 % *larger*, so they are not simply ``-1x`` the others:
there is an additive component that the +/- pair exists to cancel.

⚠️ **Measured: cancelling it explicitly makes no practical difference here.**
Combining as ``(mean(non-inverted) - mean(inverted)) / 2`` instead of
phase-aligning all eight and averaging changes the reference by **under 1 %** on
every coil tried, and leaves the peak-to-off-resonance ratio at 76-77 either
way. The additive term is small against water. The simpler path is kept, and
this note exists so the equivalence is known to have been *tested* rather than
assumed — on an acquisition where that term is larger, revisit it.

⚠️ **The split is verified against the data, not merely read from the header.**
``rhi_user4`` gives the suppressed count, and the water frames follow by
subtraction — but getting that boundary wrong would put water frames into the
metabolite average and produce a spectrum that is wrong in a way no downstream
step could detect. So the amplitude step is checked, and a file that does not
show one is refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..imaging.pfile import _read_header
from ..recon.pfile_data import (
    _BYTES_PER_COMPLEX,
    _center_frequency_mhz,
    _first_present,
    frames_per_coil,
)

#: How much larger the unsuppressed frames must be than the suppressed ones for
#: the split to be believed. Measured ratio is ~40x; 5x is a wide margin that
#: still catches an off-by-N boundary or a file with no water reference at all.
MIN_WATER_RATIO = 5.0

#: Samples averaged when comparing frame amplitudes. Early FID only — that is
#: where water dominates and before either signal has decayed into noise.
_AMPLITUDE_POINTS = 64


class NotSingleVoxel(ValueError):
    """The P-file is not a single-voxel acquisition."""


def is_spf(path: str | Path) -> bool:
    """Whether this is a SIAM / SPF acquisition: phase encoded, sub-voxel box.

    🔑 **It looks like MRSI and is not.** The matrix is 8x8 or similar, so
    :func:`read_svs_layout` rejects it and ``mrsi-recon`` would happily
    reconstruct it — but the PRESS box is **smaller than one acquired voxel**,
    so there is no spatial information to resolve. Every encode sees the same
    small excited volume, and the useful operation is to average them, not to
    transform them.

    Measured on ``piglet_3t3_5_7_24/P81408.7``: 8x8 over a 240 mm FOV gives
    30 mm voxels, against a **7.9 x 9.9 mm** box — 0.26 x 0.33 of a voxel. A
    normal MRSI study is the other side of 1.0 by a wide margin (testcsi30 s8 is
    78x59 mm on 10 mm voxels), so the test is not close to ambiguous.

    Returns False rather than raising for anything unreadable: this runs over
    every P-file in a study directory, and a file that cannot be parsed is not
    an SPF acquisition — it is a different problem, reported elsewhere.
    """
    from ..imaging.pfile import read_mrsi_geometry
    from ..recon.pfile_data import read_layout

    try:
        layout = read_layout(path)
        geom = read_mrsi_geometry(path)
    except Exception:
        return False
    nx, ny = layout.matrix
    if (nx, ny) == (1, 1):
        return False                       # a true single voxel; not SPF
    return (float(geom.press_size[0]) < geom.fov[0] / nx
            and float(geom.press_size[1]) < geom.fov[1] / ny)


@dataclass(frozen=True)
class SVSLayout:
    """Where the data sits, and which frames are which."""

    offset: int
    n_coils: int
    frames_per_coil: int  # includes the padding frame
    points: int
    n_water: int  # unsuppressed frames, immediately after the padding frame
    n_average: int  # suppressed frames, the rest
    spectral_width: float = 5000.0
    hzppm: float = 127.765093
    #: The frames are on-scanner NEX sums of suppressed averages, with no
    #: unsuppressed water reference in the file (``slaser_cni``; see
    #: :func:`read_svs_layout`). ``n_water`` is 0 and ``n_average`` counts the
    #: averages the frames hold, not the frames.
    pre_averaged: bool = False

    @property
    def bytes_per_coil(self) -> int:
        return self.frames_per_coil * self.points * _BYTES_PER_COMPLEX

    def expected_size(self) -> int:
        return self.offset + self.n_coils * self.bytes_per_coil


def read_svs_layout(path: str | Path) -> SVSLayout:
    """Derive the layout of a single-voxel P-file, and check it against size.

    Raises :class:`NotSingleVoxel` when the acquisition matrix is not 1x1 — the
    caller has handed over an MRSI file, and reading it as averages would
    silently average across space.
    """
    path = Path(path)
    hdr = _read_header(path)

    nx = int(_first_present(hdr, "rhr_xcsi", "rh_xcsi"))
    ny = int(_first_present(hdr, "rhr_ycsi", "rh_ycsi"))
    if (nx, ny) != (1, 1):
        raise NotSingleVoxel(
            f"{path.name}: acquisition matrix is {nx}x{ny}, not 1x1 — this is an "
            f"MRSI file. Use mrsi-recon for it."
        )

    offset = int(_first_present(hdr, "rhr_rdb_hdr_off_data", "rdb_hdr_off_data"))
    points = int(_first_present(hdr, "rhr_rh_frame_size", "rh_frame_size"))
    start = int(_first_present(hdr, "rhr_rh_dab[0]_start_rcv", "rh_dab[0]_start_rcv"))
    stop = int(_first_present(hdr, "rhr_rh_dab[0]_stop_rcv", "rh_dab[0]_stop_rcv"))
    n_coils = stop - start + 1
    if n_coils < 1:
        raise ValueError(f"{path.name}: receiver range {start}..{stop} is empty")
    frames = frames_per_coil(hdr, n_coils, points)

    n_average = int(_first_present(hdr, "rhi_user4", "rhr_rh_user4"))
    n_water = frames - 1 - n_average
    pre_averaged = False
    if n_water < 1 and n_average >= 1:
        # 🔑 slaser_cni (measured on ACDC 34502 series 25/26): the scanner sums
        # the averages into rh_nframes frames of rhi_nex each -- 2 frames x 32 NEX
        # = rhi_user4 = 64 -- and stores no unsuppressed water reference. Both
        # frames are suppressed (metabolites well above baseline, residual water
        # ~200x below unsuppressed brain water). Believed only when the header
        # agrees with itself, so a misread boundary is still refused below.
        n_frames = int(_first_present(hdr, "rhr_rh_nframes", "rh_nframes"))
        nex = float(_first_present(hdr, "rhi_nex", "rhr_rh_nex"))
        if frames - 1 == n_frames >= 1 and nex > 0 and n_frames * nex == n_average:
            pre_averaged, n_water = True, 0
    if not pre_averaged and (n_water < 1 or n_average < 1):
        raise ValueError(
            f"{path.name}: {frames} frames with {n_average} suppressed averages "
            f"leaves {n_water} water frames. The frame split has been misread."
        )

    layout = SVSLayout(
        offset=offset, n_coils=n_coils, frames_per_coil=frames, points=points,
        n_water=n_water, n_average=n_average,
        spectral_width=_first_present(hdr, "rhr_spectral_width", "rhr_rh_user0"),
        hzppm=_center_frequency_mhz(hdr),
        pre_averaged=pre_averaged,
    )
    actual = path.stat().st_size
    if actual != layout.expected_size():
        raise ValueError(
            f"{path.name}: file is {actual} bytes, but the header implies "
            f"{layout.expected_size()} ({n_coils} coils x {frames} frames x "
            f"{points} points). The data layout has been misread."
        )
    return layout


def is_single_voxel(path: str | Path) -> bool | None:
    """Is this P-file a single voxel? ``None`` when the header cannot be read.

    The discriminator both discovery paths use to let one study directory hold
    the MRSI *and* its single-voxel series. ``None`` rather than ``False`` on a
    failure so a caller can tell "not single voxel" from "could not tell" — the
    difference between skipping a file and silently reconstructing the wrong one.
    """
    try:
        read_svs_layout(path)
    except NotSingleVoxel:
        return False
    except Exception:
        return None
    return True


def read_coil_frames(path: str | Path, coil: int,
                     layout: SVSLayout | None = None) -> np.ndarray:
    """One coil's frames as ``(frames_per_coil - 1, points)`` complex.

    The padding frame is dropped, so row 0 is the first water frame and row
    ``n_water`` the first suppressed average.
    """
    path = Path(path)
    layout = layout or read_svs_layout(path)
    if not 0 <= coil < layout.n_coils:
        raise IndexError(f"coil {coil} out of range 0..{layout.n_coils - 1}")

    start = (layout.offset + coil * layout.bytes_per_coil
             + layout.points * _BYTES_PER_COMPLEX)  # skip the padding frame
    count = (layout.frames_per_coil - 1) * layout.points * 2
    raw = np.fromfile(path, dtype="<i4", count=count, offset=start)
    if raw.size != count:
        raise ValueError(
            f"{path.name}: coil {coil} is short — wanted {count} int32, got {raw.size}"
        )
    data = raw[0::2].astype(np.complex128) + 1j * raw[1::2].astype(np.float64)
    return data.reshape(layout.frames_per_coil - 1, layout.points)


#: The water reference's four pairs, as frame indices into the water block.
#: ``(non_inverted, inverted)`` for the metabolite-phase group and the Rx/Tx
#: reference group. Only valid for the 8-frame layout; see the module note.
WATER_PAIRS_8 = {"metab_phase": ([0, 1], [2, 3]), "rx_tx": ([4, 5], [6, 7])}


def water_groups(layout: SVSLayout) -> dict[str, tuple[list[int], list[int]]]:
    """The water reference's ``(non-inverted, inverted)`` index pairs, if known.

    Empty for any layout other than the 8-frame one this study uses — better to
    return nothing than to guess a cycle structure, since selecting the wrong
    frames would silently give the combination a reference at the wrong phase.
    """
    return dict(WATER_PAIRS_8) if layout.n_water == 8 else {}


def split_frames(frames: np.ndarray, layout: SVSLayout,
                 *, verify: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """``(water, metabolite)`` from one coil's frames.

    ``verify`` checks the amplitude step across the boundary. Leave it on: the
    header gives the split, and a wrong split is invisible downstream.
    """
    water, metab = frames[:layout.n_water], frames[layout.n_water:]
    if verify:
        w = np.abs(water[:, :_AMPLITUDE_POINTS]).mean()
        m = np.abs(metab[:, :_AMPLITUDE_POINTS]).mean()
        if not m > 0 or w / m < MIN_WATER_RATIO:
            raise ValueError(
                f"frames 0..{layout.n_water - 1} are only {w / m:.1f}x the "
                f"amplitude of the rest (expected >{MIN_WATER_RATIO:g}x). The "
                f"water/metabolite boundary is wrong, or this acquisition has "
                f"no water reference."
            )
    return water, metab
