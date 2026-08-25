"""Spatial transforms, matching the MATLAB's conventions exactly.

Two things here look wrong and are not:

**The shift is asymmetric.** The MATLAB does ``fft`` along dim 1, ``fft`` along
dim 2, then ``fftshift`` on **dim 2 only**. Dimension 1 is never shifted. That
asymmetry is deliberate in effect if not in intent — it works because of how the
ky axis was reversed when k-space was assembled (see
:mod:`mrsi_pipeline.recon.pfile_data`), and ``docs/recon-plan.md`` §3.5 notes the
consequence is "only visible three steps later". Symmetrising it moves the image.

⚠️ **What it did NOT do was put k=0 at index 0 before the transform**, and that
is a separate fault from the output ordering. It is phase-only — magnitudes and
voxel positions are untouched — but it left a linear phase ramp across the grid.
SAGE applies exactly this as its ``pc_time`` pre-FT correction ("to correctly
position the result, via the Fourier Shift Theorem"), with ``pc_time = 8`` on
both 16-point spatial axes. Fixed by the ``ifftshift`` below.

**Zerofill is corner placement, not centre padding.** The acquired k-space is
split into four quadrants and dropped into the corners of a zero array, i.e.
DC-at-corner ordering, then inverse-transformed. This is equivalent to centre
padding of centred data, but the arrays here are not centred, so the quadrant
form is the one that lands DC correctly — verified for both 14 and 16 matrices
(§2.5).
"""

from __future__ import annotations

import numpy as np


def kspace_to_image(kspace: np.ndarray) -> np.ndarray:
    """Acquired k-space ``(nx, ny, t)`` -> image-space FIDs, MATLAB conventions.

    Only the second spatial axis is shifted; see the module docstring.
    """
    if kspace.ndim != 3:
        raise ValueError(f"expected (nx, ny, t); got {kspace.shape}")
    # 🔑 k=0 sits at n/2, not at index 0, so it must be moved to index 0 before
    # an unshifted FFT. Omitting this does NOT move the image -- a k-space roll
    # is phase-only -- but it multiplies the image by a LINEAR PHASE RAMP, which
    # measured against SAGE's export was 180 deg per row and 157.5 deg per
    # column. 180 deg between adjacent rows is why summing sub-voxels cancelled
    # and why the grid looked like a two-state 0/180 phase population.
    out = np.fft.ifftshift(kspace, axes=(0, 1))
    out = np.fft.fft(out, axis=0)
    out = np.fft.fft(out, axis=1)
    return np.fft.fftshift(out, axes=1)


def image_to_acquired_kspace(image: np.ndarray) -> np.ndarray:
    """Image-space FIDs -> k-space **as the scanner would have sampled it**.

    The exact inverse of :func:`kspace_to_image`, and the transform a simulation
    needs: it produces k-space that the recon will turn back into the image it
    was given.

    Not to be confused with :func:`image_to_kspace`, which is a *different step*
    in the same chain — that one re-grids an already-reconstructed image before
    the zerofill and is paired with :func:`kspace_to_image_inverse`. Using it as
    a forward model instead applies ``fft`` four times rather than cancelling,
    which relocates the object and scales it by ``nx * ny``. A uniform phantom
    cannot detect that (every voxel holds the same spectrum, so any spatial
    scrambling looks identical), which is exactly why the round-trip identity
    below is a test rather than an assumption.
    """
    if image.ndim != 3:
        raise ValueError(f"expected (nx, ny, t); got {image.shape}")
    # Mirrors kspace_to_image exactly, including its pre-FFT origin shift --
    # otherwise the round trip silently reintroduces the phase ramp the forward
    # transform now removes, and a simulation would be fed k-space the recon
    # cannot turn back into the image it was given.
    out = np.fft.ifftshift(image, axes=1)
    out = np.fft.ifft(out, axis=1)
    out = np.fft.ifft(out, axis=0)
    return np.fft.fftshift(out, axes=(0, 1))


def image_to_kspace(image: np.ndarray) -> np.ndarray:
    """Image-space FIDs -> k-space, for re-gridding before the zerofill.

    The MATLAB applies a forward ``fft`` on both spatial axes here (not an
    inverse), which is what makes the subsequent ``ifft`` after zero-filling
    land back in image space.
    """
    if image.ndim != 3:
        raise ValueError(f"expected (nx, ny, t); got {image.shape}")
    out = np.fft.fft(image, axis=0)
    return np.fft.fft(out, axis=1)


def zerofill_quadrants(kspace: np.ndarray, size: int) -> np.ndarray:
    """Place ``(nx, ny, t)`` k-space into the corners of a ``size x size`` grid.

    Interpolates the image by ``size / n`` per axis without inventing detail —
    the acquired data is unchanged, the array around it is zero.
    """
    nx, ny, nt = kspace.shape
    if nx > size or ny > size:
        raise ValueError(f"cannot zerofill {nx}x{ny} into {size}x{size}")
    if nx % 2 or ny % 2:
        raise ValueError(f"acquired matrix {nx}x{ny} must be even to split in half")

    hx, hy = nx // 2, ny // 2
    out = np.zeros((size, size, nt), dtype=kspace.dtype)
    out[:hx, :hy] = kspace[:hx, :hy]  # low-kx,  low-ky
    out[-hx:, :hy] = kspace[hx:, :hy]  # high-kx, low-ky
    out[:hx, -hy:] = kspace[:hx, hy:]  # low-kx,  high-ky
    out[-hx:, -hy:] = kspace[hx:, hy:]  # high-kx, high-ky
    return out


def kspace_to_image_inverse(kspace: np.ndarray) -> np.ndarray:
    """Zero-filled k-space -> image space, via the inverse transform."""
    out = np.fft.ifft(kspace, axis=0)
    return np.fft.ifft(out, axis=1)


def zerofill_image(image: np.ndarray, size: int) -> np.ndarray:
    """Interpolate an image-space volume onto a ``size x size`` grid.

    Round trip: image -> k-space -> quadrant zerofill -> image. This is the last
    third of the MATLAB chain, kept together because the three steps are only
    correct as a unit.
    """
    return kspace_to_image_inverse(zerofill_quadrants(image_to_kspace(image), size))
