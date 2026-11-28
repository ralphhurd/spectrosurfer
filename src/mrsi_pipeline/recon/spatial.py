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


def reorient_freq_dir(image: np.ndarray, freq_dir: int) -> np.ndarray:
    """Put a ``freq_dir`` 1 acquisition's image into the validated orientation.

    GE's ``rhi_freq_dir`` records the operator's phase/frequency swap. Every
    study validated against SAGE and the MATLAB has ``freq_dir`` 2; with 1
    (testcsi54, testcsi56) the same anatomy lands on the grid rotated by 90 deg,
    while the header corners -- and so the geometry and segmentation -- do not
    change. Found on testcsi56 s16 (RH, 2026-11-28): a 90 x 50 mm bilateral box
    whose signal ran 18 cells along the rows and 10 along the columns, i.e.
    transposed against the geometry and against SAGE's own grid; square-ish
    45 x 50 boxes hid it.

    The mapping, about the isocentre index ``n / 2`` (= index 0 mod n)::

        out[r, c] = image[(-c) mod n, r]

    was measured, not derived: per-coil sensitivity centroids of three
    freq_dir 1 scans against freq_dir 2 scans with the same coil and box (55_7
    vs 56_12, 55_9 vs 56_10, 53_5 vs 54_5) correlate as AP = +axis 1
    (r = +0.93, +0.97, +0.95) and RL = -axis 0 (r = -0.95, -0.96, -0.84); every
    other orientation scores lower. It agrees with the features in SAGE's grid.
    The DFT image is periodic, so the index permutation is exact.
    """
    if freq_dir != 1:
        return image
    nx, ny = image.shape[:2]
    if nx != ny:
        raise ValueError(f"freq_dir 1 reorientation needs a square matrix, got {nx}x{ny}")
    flipped = image[(-np.arange(nx)) % nx]
    return np.ascontiguousarray(np.swapaxes(flipped, 0, 1))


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
