"""Read MRSI prescription geometry from a GE P-file header.

Only the **header** is read (geometry), not the spectral data — the metabolite
values come from the LCModel CSV pipeline. The header is parsed with spec2nii's
rev-aware struct, bypassing its (missing, for ``probe-sl3``) data mapper.

Verified against ``P88064.7`` (rev 30.0, psd ``PROBE-sL3``):

* plane corners ``rhi_{tlhc,trhc,brhc}_{R,A,S}`` → 160×160 mm FOV, ACPC-oblique;
* center ``rhi_ctr_{R,A,S}`` = midpoint of the tlhc–brhc diagonal;
* PRESS excited box sizes ``rhi_user8/9/10`` (mm, along row/col/normal), center
  ``rhi_user11/12/13``;
* CSI matrix ``rhr_xcsi/ycsi``; the scanner's own recon (zero-filled) matrix
  ``rhr_rh_user4``, which is **reported, not used** — see :data:`DEFAULT_ZEROFILL`.

All coordinates are GE ``R/A/S`` = neuroimaging **RAS+**, matching nibabel affines.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


#: The recon grid every study is reconstructed on, unless a caller asks otherwise.
#:
#: 🔑 Not ``rhr_rh_user4``. That field is a reconstruction parameter the sequence
#: writes for the scanner's own CSI recon; it does not change what is acquired.
#: testcsi23 has 64 there and every later study 32, for byte-identical k-space
#: layouts (same matrix, FOV and file size). Following it put testcsi23 on a
#: 4x finer, 4x more correlated grid (interp 4.57 instead of 2.29) that no other
#: study and not the legacy MATLAB (hard-coded 32) uses. RH's decision
#: (2026-10-07): 32 always, ``--zerofill N`` to choose otherwise, the header's
#: value kept as :attr:`MRSIGeometry.header_zerofill` for the record.
DEFAULT_ZEROFILL = 32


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


def _text_or_empty(hdr, name: str) -> str:
    """``_text`` for a field older header revisions may lack."""
    try:
        return _text(hdr, name).strip()
    except (AttributeError, TypeError):
        return ""


def read_acquisition_info(pfile_path: str | Path) -> dict:
    """Scanner and protocol facts for reporting (MRSinMRS; reporting/mrsinmrs.py).

    Field strength and frequency, system ID, software, receive coil, NEX / averages,
    flip angle, sequence and series description, from the header fields spec2nii's
    ``GE/ge_pfile.py`` maps to NIfTI-MRS. Exam date, institution and serial number
    are deliberately not read: identifying, and not needed for the checklist. A
    NIfTI-MRS grid answers from its header extension instead.
    """
    if str(pfile_path).endswith((".nii", ".nii.gz")):
        from ..io.nifti_mrs import NiftiMRS
        n = NiftiMRS(pfile_path)
        g = n._get
        cf = n.spectrometer_frequency_mhz
        return {"manufacturer": g("Manufacturer"), "field_t": round(cf / 42.577, 2), "frequency_mhz": cf,
                "system_id": g("ManufacturersModelName"), "software": g("SoftwareVersions"),
                "receive_coil": g("RxCoil"), "nex": None, "averages": None,
                "flip_angle_deg": g("ExcitationFlipAngle"), "psd": n.sequence,
                "series_desc": g("SeriesDescription", "ProtocolName")}
    hdr = _read_header(pfile_path)
    gauss = float(getattr(hdr, "rhe_magstrength", 0) or 0)
    freq = float(getattr(hdr, "rhr_rh_ps_mps_freq", 0) or 0) * 1e-7
    num = lambda name: (float(getattr(hdr, name)) if hasattr(hdr, name) else None)  # noqa: E731
    return {"manufacturer": "GE", "field_t": round(gauss / 10000.0, 3) if gauss else None,
            "frequency_mhz": round(freq, 6) if freq else None,
            "system_id": _text_or_empty(hdr, "rhe_ex_sysid") or None,
            "software": _text_or_empty(hdr, "rhe_ex_verscre") or None,
            "receive_coil": _text_or_empty(hdr, "rhi_cname") or None,
            "nex": num("rhi_nex"), "averages": num("rhr_rh_navs"),
            "flip_angle_deg": num("rhi_mr_flip"),
            "psd": _text_or_empty(hdr, "rhi_psdname") or None,
            "series_desc": _text_or_empty(hdr, "rhs_se_desc") or None}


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
    zerofill: int  # the recon matrix in use (DEFAULT_ZEROFILL unless overridden)
    press_center: np.ndarray  # (3,)
    press_size: np.ndarray  # (3,) mm along (row, col, normal)
    psd: str
    revision: float
    te_ms: float = float("nan")  # echo time, ms (rhi_te, µs in header)
    tr_ms: float = float("nan")  # repetition time, ms (rhi_tr, µs in header)
    #: The operator's series description (``rhs_se_desc``), e.g. "MRSI Cortical
    #: sLASER 30 CHESS". Read from the file itself so the acquisition can be
    #: classed (cortical / subcortical) without trusting folder names.
    series_desc: str = ""
    #: What the header's ``rhr_rh_user4`` says, for the record only. ``None``
    #: for geometries not read from a P-file.
    header_zerofill: int | None = None
    #: The cell ``(col, row)`` the analysed block is centred on, when that is not
    #: the grid centre: a foreign NIfTI-MRS grid whose PRESS box is off centre
    #: (recon/nifti_grid.py). ``None`` (every P-file) means ``center_index``.
    box_cell: tuple[int, int] | None = None
    #: The data's own ``(cols, rows)`` when it is not the square ``zerofill`` grid (a
    #: non-square foreign NIfTI-MRS grid, padded to square). ``None`` = square.
    grid_shape: tuple[int, int] | None = None

    # --- derived geometry ------------------------------------------------

    @property
    def voxel_size(self) -> tuple[float, float]:
        """In-plane recon voxel size (mm) = FOV / zero-filled matrix."""
        return (self.fov[0] / self.zerofill, self.fov[1] / self.zerofill)

    @property
    def interp_factor(self) -> float:
        """Zero-fill interpolation factor: recon matrix ÷ acquired matrix.

        Taken as the geometric mean of the two in-plane axes, so ``factor**2``
        equals the areal oversampling ``(zf/nx)·(zf/ny)`` used to discount
        correlated neighbours when averaging SNR. Isotropic acquisitions
        (nx == ny) reduce to the familiar ``zerofill / matrix`` (32/16 = 2.0,
        32/14 ≈ 2.286).
        """
        nx, ny = self.matrix
        gx, gy = self.grid_shape or (self.zerofill, self.zerofill)
        return math.sqrt((gx / nx) * (gy / ny))

    @property
    def center_index(self) -> int:
        """The 1-based grid index whose cell center sits at the MRSI center.

        The recon grid is centered on cell ``(center_index, center_index)`` =
        ``zerofill // 2`` (e.g. 16 for a 32×32 grid), matching the acquisition's
        DC/isocenter convention.
        """
        return self.zerofill // 2

    @property
    def analysis_center(self) -> tuple[int, int]:
        """The ``(col, row)`` cell the analysed block is centred on: the grid centre
        for every P-file, the PRESS box's cell for an off-centre foreign grid."""
        if self.box_cell is not None:
            return int(self.box_cell[0]), int(self.box_cell[1])
        return self.center_index, self.center_index

    def cell_center(self, ix: int, iy: int) -> np.ndarray:
        """RAS center of recon grid cell ``(ix, iy)``, 1-based, centered on cell (16,16)."""
        vx, vy = self.voxel_size
        ci = self.center_index
        return (
            self.center
            + self.row_dir * (ix - ci) * vx
            + self.col_dir * (iy - ci) * vy
        )

    def cell_corners(self, ix: int, iy: int) -> np.ndarray:
        """4 RAS corners (closed loop not included) of recon cell ``(ix, iy)``."""
        vx, vy = self.voxel_size
        c = self.cell_center(ix, iy)
        hr = self.row_dir * vx / 2.0
        hc = self.col_dir * vy / 2.0
        return np.array([c - hr - hc, c + hr - hc, c + hr + hc, c - hr + hc])

    def analyzed_shape(self) -> tuple[int, int]:
        """Analyzed grid size ``(n_cols_RL, n_rows_AP)`` from PRESS box ÷ voxel.

        The count in each in-plane direction is ``press_size / voxel`` rounded to
        the nearest **odd** integer (so the grid is symmetric about cell 16).
        Reproduces 9×9 for the 5 mm ACPC case and 9×11 for the 4.375 mm 140-FOV case.
        """
        def odd(x: float) -> int:
            n = int(round(x))
            return n if n % 2 else n - 1
        vx, vy = self.voxel_size
        return odd(self.press_size[0] / vx), odd(self.press_size[1] / vy)

    def analyzed_indices(self, n_cols: int | None = None, n_rows: int | None = None
                         ) -> list[tuple[int, int]]:
        """1-based ``(ix, iy)`` of the analyzed cells, centered on cell (16,16).

        Defaults to :meth:`analyzed_shape`. ``n_cols`` is the RL (column) count,
        ``n_rows`` the AP (row) count; e.g. 9×9 → 12..20 both, 9×11 → RL 12..20,
        AP 11..21.
        """
        if n_cols is None:
            n_cols, n_rows = self.analyzed_shape()
        if n_rows is None:
            n_rows = n_cols
        cx, cy = self.analysis_center
        xs = range(cx - n_cols // 2, cx - n_cols // 2 + n_cols)
        ys = range(cy - n_rows // 2, cy - n_rows // 2 + n_rows)
        return [(ix, iy) for iy in ys for ix in xs]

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


def read_mrsi_geometry(pfile_path: str | Path, zerofill: int | None = None) -> MRSIGeometry:
    """Parse a GE P-file header into an :class:`MRSIGeometry`.

    ``zerofill`` is the recon grid size; ``None`` means :data:`DEFAULT_ZEROFILL`.
    Every step that places sub-voxels (segmentation, recon, figures) must use the
    same value, or spectra are paired with another sub-voxel's anatomy — steps
    working on an existing fit take it from that fit's manifest
    (:func:`mrsi_pipeline.io.sources.manifest_zerofill`).
    """
    if str(pfile_path).endswith((".nii", ".nii.gz")):
        # A NIfTI-MRS MRSI grid (our export or a foreign one): recon/nifti_grid.py.
        from ..recon.nifti_grid import geometry_from_nifti
        return geometry_from_nifti(pfile_path, zerofill)
    hdr = _read_header(pfile_path)
    matrix = (int(_f(hdr, "rhr_xcsi")), int(_f(hdr, "rhr_ycsi")))
    size = check_zerofill(DEFAULT_ZEROFILL if zerofill is None else zerofill, matrix)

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
        matrix=matrix,
        zerofill=size,
        press_center=press_center,
        press_size=press_size,
        psd=_text(hdr, "rhi_psdname"),
        revision=_read_revision(pfile_path),
        te_ms=_us_to_ms(hdr, "rhi_te"),
        tr_ms=_us_to_ms(hdr, "rhi_tr"),
        series_desc=_text_or_empty(hdr, "rhs_se_desc"),
        header_zerofill=int(_f(hdr, "rhr_rh_user4")),
    )


def check_zerofill(size: int, matrix: tuple[int, int]) -> int:
    """``size`` if it is a usable recon grid for ``matrix``, else ``ValueError``.

    It must be even (the grid is centred on cell ``size // 2``) and at least the
    acquired matrix (zero-filling interpolates; it cannot truncate). A single
    voxel (1x1) is exempt — SVS P-files share this reader.
    """
    size = int(size)
    if matrix == (1, 1):
        return size
    if size % 2 or size < max(matrix):
        raise ValueError(f"zerofill {size} is not usable for a {matrix[0]}x{matrix[1]} "
                         "matrix: it must be even and at least the matrix size")
    return size


def _us_to_ms(hdr, name: str) -> float:
    """A timing field (GE stores TE/TR in microseconds), in ms; NaN if absent."""
    try:
        return _f(hdr, name) / 1000.0
    except Exception:
        return float("nan")
