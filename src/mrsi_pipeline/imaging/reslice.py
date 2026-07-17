"""Sample arbitrary world-space planes from a volume (oblique reformat)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dicom import Volume


@dataclass
class Plane:
    """A sampled 2D plane and its geometry (all in RAS+ mm)."""

    image: np.ndarray  # [v, u] display image (rows = v axis, cols = u axis)
    center: np.ndarray  # (3,)
    u_dir: np.ndarray  # (3,) horizontal axis (unit)
    v_dir: np.ndarray  # (3,) vertical axis (unit)
    fov_u: float
    fov_v: float

    @property
    def extent(self) -> list[float]:
        """matplotlib extent (mm, relative to center): [left, right, bottom, top]."""
        return [-self.fov_u / 2, self.fov_u / 2, -self.fov_v / 2, self.fov_v / 2]

    def world_to_pixel(self, pts: np.ndarray):
        """Project RAS points onto (u_mm, v_mm) in-plane coords relative to center."""
        d = np.asarray(pts, float) - self.center
        return np.stack([d @ self.u_dir, d @ self.v_dir], axis=-1)


def sample_plane(
    vol: Volume,
    center: np.ndarray,
    u_dir: np.ndarray,
    v_dir: np.ndarray,
    fov_u: float,
    fov_v: float,
    px_u: int,
    px_v: int,
    order: int = 1,
) -> Plane:
    """Reformat ``vol`` on the plane spanned by ``u_dir``/``v_dir`` through ``center``."""
    from scipy.ndimage import map_coordinates

    u_dir = np.asarray(u_dir, float)
    u_dir = u_dir / np.linalg.norm(u_dir)
    v_dir = np.asarray(v_dir, float)
    v_dir = v_dir / np.linalg.norm(v_dir)
    center = np.asarray(center, float)

    a = (np.arange(px_u) - px_u / 2 + 0.5) * (fov_u / px_u)
    b = (np.arange(px_v) - px_v / 2 + 0.5) * (fov_v / px_v)
    A, B = np.meshgrid(a, b)  # (px_v, px_u)
    world = center[None, None, :] + A[..., None] * u_dir + B[..., None] * v_dir

    ijk = vol.world_to_voxel(world)
    img = map_coordinates(
        vol.data,
        [ijk[..., 0], ijk[..., 1], ijk[..., 2]],
        order=order,
        mode="constant",
        cval=0.0,
    )
    return Plane(image=img, center=center, u_dir=u_dir, v_dir=v_dir, fov_u=fov_u, fov_v=fov_v)


# --- orthogonal (native RAS) planes ---------------------------------------

_R = np.array([1.0, 0, 0])
_A = np.array([0, 1.0, 0])
_S = np.array([0, 0, 1.0])


def axial_plane(vol: Volume, center: np.ndarray, fov: float, px: int, order: int = 1) -> Plane:
    """Axial slice through ``center``: horizontal = R→L flipped to radiological (L left)."""
    return sample_plane(vol, center, -_R, _A, fov, fov, px, px, order)


def sagittal_plane(vol: Volume, center: np.ndarray, fov: float, px: int, order: int = 1) -> Plane:
    """Sagittal slice through ``center``: horizontal = anterior→posterior, vertical = S."""
    return sample_plane(vol, center, -_A, _S, fov, fov, px, px, order)


def coronal_plane(vol: Volume, center: np.ndarray, fov: float, px: int, order: int = 1) -> Plane:
    return sample_plane(vol, center, -_R, _S, fov, fov, px, px, order)
