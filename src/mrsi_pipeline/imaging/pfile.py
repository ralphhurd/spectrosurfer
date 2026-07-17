"""Read MRSI prescription geometry from a GE P-file header.

Only the **header** is read (geometry), not the spectral data — the metabolite
values come from the LCModel CSV pipeline. The header is parsed with spec2nii's
rev-aware struct, bypassing its (missing, for ``probe-sl3``) data mapper.

Verified against ``P88064.7`` (rev 30.0, psd ``PROBE-sL3``):

* plane corners ``rhi_{tlhc,trhc,brhc}_{R,A,S}`` → 160×160 mm FOV, ACPC-oblique;
* center ``rhi_ctr_{R,A,S}`` = midpoint of the tlhc–brhc diagonal;
* PRESS excited box sizes ``rhi_user8/9/10`` (mm, along row/col/normal), center
  ``rhi_user11/12/13``;
* CSI matrix ``rhr_xcsi/ycsi``; recon (zero-filled) matrix ``rhr_rh_user4``.

All coordinates are GE ``R/A/S`` = neuroimaging **RAS+**, matching nibabel affines.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _read_revision(path: str | Path) -> float:
    """The ``rdbm_rev`` stored as a little-endian float in the first 4 bytes."""
    with open(path, "rb") as fh:
        return float(struct.unpack("<f", fh.read(4))[0])


def _read_header(path: str | Path):
    """Return the spec2nii ctypes header for a GE P-file (geometry only)."""
    try:
        from spec2nii.GE import ge_read_pfile as g
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "reading GE P-files needs the 'imaging' extra: uv sync --extra imaging"
        ) from exc
    obj = g.Pfile.__new__(g.Pfile)
    obj.file_name = str(path)
    obj.read_header()  # populates obj.hdr; skips the spectral-data mapper
    return obj.hdr


def _f(hdr, name: str) -> float:
    return float(getattr(hdr, name))


def _text(hdr, name: str) -> str:
    v = getattr(hdr, name)
    return bytes(v).split(b"\x00")[0].decode(errors="ignore")


@dataclass
class MRSIGeometry:
    """MRSI prescription geometry in patient RAS+ (mm)."""

    center: np.ndarray  # (3,) slice / PRESS center
    row_dir: np.ndarray  # unit vector along +column (freq) axis
    col_dir: np.ndarray  # unit vector along +row (phase) axis
    normal: np.ndarray  # unit through-plane vector
    fov: tuple[float, float]  # (row_fov, col_fov) mm
    slice_thickness: float  # mm (PRESS extent along normal)
    matrix: tuple[int, int]  # acquired CSI matrix (nx, ny)
    zerofill: int  # recon matrix (e.g. 32)
    press_center: np.ndarray  # (3,)
    press_size: np.ndarray  # (3,) mm along (row, col, normal)
    psd: str
    revision: float

    # --- derived geometry ------------------------------------------------

    @property
    def voxel_size(self) -> tuple[float, float]:
        """In-plane recon voxel size (mm) = FOV / zero-filled matrix."""
        return (self.fov[0] / self.zerofill, self.fov[1] / self.zerofill)

    def _plane_origin(self) -> np.ndarray:
        """Top-left corner of the FOV in the center plane (RAS)."""
        return (
            self.center
            - self.row_dir * self.fov[0] / 2.0
            - self.col_dir * self.fov[1] / 2.0
        )

    def cell_center(self, ix: int, iy: int) -> np.ndarray:
        """RAS center of recon grid cell ``(ix, iy)``, 1-based on the zerofill grid."""
        vx, vy = self.voxel_size
        return (
            self._plane_origin()
            + self.row_dir * (ix - 0.5) * vx
            + self.col_dir * (iy - 0.5) * vy
        )

    def cell_corners(self, ix: int, iy: int) -> np.ndarray:
        """4 RAS corners (closed loop not included) of recon cell ``(ix, iy)``."""
        vx, vy = self.voxel_size
        o = self._plane_origin() + self.row_dir * (ix - 1) * vx + self.col_dir * (iy - 1) * vy
        return np.array([o, o + self.row_dir * vx, o + self.row_dir * vx + self.col_dir * vy, o + self.col_dir * vy])

    def analyzed_indices(self, n: int = 9) -> list[tuple[int, int]]:
        """1-based ``(ix, iy)`` of the central ``n×n`` analyzed cells in the zerofill grid."""
        start = (self.zerofill - n) // 2 + 1  # 32,9 -> 12 ; matches CSV Col/Row 12..20
        rng = range(start, start + n)
        return [(ix, iy) for iy in rng for ix in rng]

    def press_corners_3d(self) -> np.ndarray:
        """8 RAS corners of the full PRESS box (for orthogonal localizer views)."""
        hr, hc, hn = self.press_size / 2.0
        return np.array([
            self.press_center + a * hr * self.row_dir + b * hc * self.col_dir + c * hn * self.normal
            for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)
        ])

    def press_corners(self) -> np.ndarray:
        """4 RAS corners of the PRESS box rectangle in the center plane."""
        hr = self.press_size[0] / 2.0
        hc = self.press_size[1] / 2.0
        c = self.press_center
        return np.array([
            c - self.row_dir * hr - self.col_dir * hc,
            c + self.row_dir * hr - self.col_dir * hc,
            c + self.row_dir * hr + self.col_dir * hc,
            c - self.row_dir * hr + self.col_dir * hc,
        ])


def read_mrsi_geometry(pfile_path: str | Path) -> MRSIGeometry:
    """Parse a GE P-file header into an :class:`MRSIGeometry`."""
    hdr = _read_header(pfile_path)

    tlhc = np.array([_f(hdr, "rhi_tlhc_R"), _f(hdr, "rhi_tlhc_A"), _f(hdr, "rhi_tlhc_S")])
    trhc = np.array([_f(hdr, "rhi_trhc_R"), _f(hdr, "rhi_trhc_A"), _f(hdr, "rhi_trhc_S")])
    brhc = np.array([_f(hdr, "rhi_brhc_R"), _f(hdr, "rhi_brhc_A"), _f(hdr, "rhi_brhc_S")])

    row_vec = trhc - tlhc  # along columns (freq)
    col_vec = brhc - trhc  # along rows (phase)
    fov_x = float(np.linalg.norm(row_vec))
    fov_y = float(np.linalg.norm(col_vec))
    row_dir = row_vec / fov_x
    col_dir = col_vec / fov_y
    normal = np.cross(row_dir, col_dir)

    center = np.array([_f(hdr, "rhi_ctr_R"), _f(hdr, "rhi_ctr_A"), _f(hdr, "rhi_ctr_S")])
    press_center = np.array([_f(hdr, "rhi_user11"), _f(hdr, "rhi_user12"), _f(hdr, "rhi_user13")])
    press_size = np.array([_f(hdr, "rhi_user8"), _f(hdr, "rhi_user9"), _f(hdr, "rhi_user10")])

    return MRSIGeometry(
        center=center,
        row_dir=row_dir,
        col_dir=col_dir,
        normal=normal,
        fov=(fov_x, fov_y),
        slice_thickness=float(press_size[2]),
        matrix=(int(_f(hdr, "rhr_xcsi")), int(_f(hdr, "rhr_ycsi"))),
        zerofill=int(_f(hdr, "rhr_rh_user4")),
        press_center=press_center,
        press_size=press_size,
        psd=_text(hdr, "rhi_psdname"),
        revision=_read_revision(pfile_path),
    )
