"""Combine receiver channels into one FID per voxel.

The MATLAB's ``coil_weight_method=2``, once the dead ``if(0)`` blocks are
stripped out of ``find_phase0.m`` and ``phase0.m``, is three operations::

    p0       = angle(fid[0])              # find_phase0
    phased   = fid * exp(-1j * p0)        # phase0 -> first point real-positive
    combined = sum(|fid[0]|^2 * phased) / sum(|fid[0]|^2)

Weighting by the squared first-point magnitude and aligning zero-order phase is
the right *form* for a matched filter — but it ignores the noise covariance
between channels, which is what §3.10's prewhitening addresses. That is a later
stage; this module reproduces the existing behaviour exactly.

Accumulation is incremental so callers can stream one coil at a time and never
hold the whole 257 MB file.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def zero_order_phase(fid: np.ndarray) -> np.ndarray:
    """Phase of each voxel's first FID point, shape ``(nx, ny)``."""
    return np.angle(fid[..., 0])


def phase_align(fid: np.ndarray) -> np.ndarray:
    """Rotate each voxel's FID so its first point is real and positive."""
    return fid * np.exp(-1j * zero_order_phase(fid))[..., None]


def coil_weight(fid: np.ndarray) -> np.ndarray:
    """Per-voxel weight: the first point's magnitude, shape ``(nx, ny)``.

    Squared on use, so the effective weighting is ``|s|^2``.
    """
    return np.abs(fid[..., 0])


@dataclass
class CoilAccumulator:
    """Running weighted sum over channels.

    Kept explicit rather than folded into a loop so the recon can stream: each
    coil is added and discarded, and peak memory stays at one coil's image
    volume regardless of channel count.
    """

    shape: tuple[int, int, int]
    dtype: np.dtype = np.dtype(np.complex64)
    _total: np.ndarray = field(init=False, repr=False)
    _weight_sum: np.ndarray = field(init=False, repr=False)
    n_coils: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._total = np.zeros(self.shape, dtype=self.dtype)
        self._weight_sum = np.zeros(self.shape[:2], dtype=np.float64)

    def add(self, fid: np.ndarray) -> None:
        """Add one channel's image-space FID volume ``(nx, ny, t)``."""
        if fid.shape != self.shape:
            raise ValueError(
                f"coil volume {fid.shape} does not match {self.shape}"
            )
        weight = coil_weight(fid).astype(np.float64) ** 2
        self._total += (phase_align(fid) * weight[:, :, None]).astype(self.dtype)
        self._weight_sum += weight
        self.n_coils += 1

    def result(self) -> np.ndarray:
        """The combined volume, normalised by the summed weights."""
        if self.n_coils == 0:
            raise ValueError("no coils were added")
        # A voxel with no signal in any channel would divide by zero; leave it
        # at zero rather than producing NaNs that propagate into every fit.
        safe = np.where(self._weight_sum > 0, self._weight_sum, 1.0)
        combined = self._total / safe[:, :, None].astype(self.dtype)
        return np.where(self._weight_sum[:, :, None] > 0, combined, 0).astype(self.dtype)


def combine_coils(volumes) -> np.ndarray:
    """Combine an iterable of image-space FID volumes into one.

    Convenience for callers that already hold every channel; the recon itself
    uses :class:`CoilAccumulator` directly so it never has to.
    """
    accumulator: CoilAccumulator | None = None
    for volume in volumes:
        if accumulator is None:
            accumulator = CoilAccumulator(shape=volume.shape, dtype=volume.dtype)
        accumulator.add(volume)
    if accumulator is None:
        raise ValueError("no coil volumes supplied")
    return accumulator.result()
