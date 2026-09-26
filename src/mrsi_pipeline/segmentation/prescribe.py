"""Prescribe the 10 mm MRSI slab that maximises the anterior cingulate (acc) region.

For the operator at the scanner: given a subject's labelled volume (FastSurfer,
from the T1 acquired earlier in the session), return the slab geometry to copy
onto the sagittal localizer. ``mrsi-prescribe`` wraps this with segmentation and
the overlay figure; see ``docs/prescribe.md``.

**The rule** is defined on the target, because that is what the operator can
see: tilt the slab to the ACC's long axis in the sagittal plane, raise its
anterior end by :data:`DPHI_DEG`, centre it :data:`HEIGHT_MM` above the acc
centroid along the slab normal, and shift the grid :data:`SHIFT_AP_MM` along its
A-P axis. Derived 2026-09-25 by searching slab tilt/height/position against 18
subjects' own segmentations (``GUI_output/cortical22_acc_wm75/slab_search``):

* acc N_eff 11.9 -> 23.7 on average (worst subject 1.33x), wm75 1.6x, less of
  the grid outside the brain in every subject;
* each subject's best tilt follows the ACC axis (SD 3.8 deg) far better than the
  ventricle roof (7.0 deg) or scanner axial (7.6 deg);
* ⚠️ HEIGHT is the tight tolerance (+-2 mm keeps the gain; 4 mm low costs ~20 %);
  tilt +-5 deg and A-P +-5 mm cost little.
* It gives up most superior-frontal coverage: this is an ACC-dedicated slab.

The metrics use the pipeline's own lattice (:func:`project.sample_labels`) and
region rules, so the N_eff printed here is the N_eff the regional fit will use.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from ..imaging.pfile import MRSIGeometry
from .project import default_label_sets, fractions, sample_labels

#: Rule constants (see module docstring for provenance).
DPHI_DEG = 10.0      # added to the ACC axis angle; + = anterior end up
HEIGHT_MM = 4.0      # slab centre above the acc centroid, along the slab normal
SHIFT_AP_MM = -5.0   # grid centre along the slab A-P axis; - = posterior

#: Protocol grid of every cortical fit analysed (16x16 acquired, zero-filled to
#: 32 over 160 mm = 5 mm cells; PRESS 78 x 59 x 10 mm -> 15 x 11 analysed).
DEFAULT_FOV_MM = 160.0
DEFAULT_MATRIX = (16, 16)
DEFAULT_ZEROFILL = 32
DEFAULT_PRESS_MM = (78.0, 59.0, 10.0)

#: Plausibility ranges from the 18 subjects the rule was derived on, padded.
#: Outside them the segmentation, not the rule, is the first suspect.
TILT_RANGE_DEG = (-46.0, -15.0)          # observed -40.7 .. -20.4
ACC_VOXELS_RANGE = (5000, 20000)         # observed 8.8k .. 13.3k (1 mm^3)
NONBRAIN_WARN = 0.15                     # share of grid samples with no brain label

ACC_THRESHOLD = 0.10                     # pipeline's tissue threshold (io.config)
WM75_THRESHOLD = 0.75                    # analysis.gates.REGION_MIN_PURITY["wm75"]


class PrescriptionError(ValueError):
    """The labels cannot support a prescription (e.g. no acc label at all)."""


@dataclass
class SlabQC:
    acc_n: int
    acc_eff: float
    acc_snr: float          # sqrt(sum f^2): SNR proxy of the fraction-weighted sum
    wm75_eff: float
    nonbrain: float


@dataclass
class Prescription:
    geometry: MRSIGeometry
    acc_axis_deg: float
    tilt_deg: float                     # slab A-P axis vs scanner axial; - = anterior down
    center: np.ndarray                  # slab / PRESS centre, scanner RAS mm
    acc_centroid: np.ndarray
    line_ends: np.ndarray               # (2, 3) ends of the slab centre line (post, ant)
    qc: SlabQC
    qc_flat: SlabQC                     # a scanner-axial slab at the same centre
    acc_voxels: int
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        g = self.geometry
        r = lambda v: [round(float(x), 2) for x in v]
        return {
            "rule": {"dphi_deg": DPHI_DEG, "height_mm": HEIGHT_MM, "shift_ap_mm": SHIFT_AP_MM},
            "tilt_from_axial_deg": round(self.tilt_deg, 1),
            "acc_axis_deg": round(self.acc_axis_deg, 1),
            "center_ras_mm": r(self.center),
            "center_console": console_coords(self.center),
            "acc_centroid_ras_mm": r(self.acc_centroid),
            "acc_centroid_console": console_coords(self.acc_centroid),
            "centre_line_posterior_end": console_coords(self.line_ends[0]),
            "centre_line_anterior_end": console_coords(self.line_ends[1]),
            "row_dir": r(g.row_dir), "col_dir": r(g.col_dir), "normal": r(g.normal),
            "press_size_mm": r(g.press_size), "fov_mm": r(g.fov),
            "grid": list(g.analyzed_shape()),
            "qc_proposed": asdict(self.qc), "qc_flat_same_centre": asdict(self.qc_flat),
            "acc_voxels": self.acc_voxels,
            "warnings": self.warnings,
        }


def console_coords(p) -> str:
    """``R/L, A/P, S/I`` as a GE console shows them (scanner RAS: + = R, A, S)."""
    x, y, z = (float(v) for v in p)
    return (f"{'R' if x >= 0 else 'L'}{abs(x):.1f} "
            f"{'A' if y >= 0 else 'P'}{abs(y):.1f} "
            f"{'S' if z >= 0 else 'I'}{abs(z):.1f}")


def acc_world(labels) -> np.ndarray:
    """Scanner-RAS coordinates (mm) of every acc voxel."""
    ijk = np.argwhere(np.isin(labels.data, list(default_label_sets()["acc"])))
    return ijk @ labels.affine[:3, :3].T + labels.affine[:3, 3]


def acc_axis_deg(acc_xyz: np.ndarray) -> float:
    """Long axis of the acc in the sagittal (A, S) plane, deg; + = anterior end up."""
    AS = acc_xyz[:, 1:3] - acc_xyz[:, 1:3].mean(axis=0)
    ev = np.linalg.eigh(np.cov(AS.T))[1][:, -1]
    ev = -ev if ev[0] < 0 else ev
    return float(np.degrees(np.arctan2(ev[1], ev[0])))


def default_geometry(center) -> MRSIGeometry:
    """The protocol's axial grid centred at ``center`` (the template the rule tilts)."""
    center = np.asarray(center, float)
    return MRSIGeometry(
        center=center, row_dir=np.array([-1.0, 0, 0]), col_dir=np.array([0, -1.0, 0]),
        normal=np.array([0, 0, 1.0]), fov=(DEFAULT_FOV_MM, DEFAULT_FOV_MM),
        slice_thickness=DEFAULT_PRESS_MM[2], matrix=DEFAULT_MATRIX, zerofill=DEFAULT_ZEROFILL,
        press_center=center, press_size=np.array(DEFAULT_PRESS_MM), psd="mrsi-prescribe",
        revision=0.0,
    )


def _qc(labels, geom) -> SlabQC:
    samp = sample_labels(labels, geom)
    sets = default_label_sets()
    acc = fractions(samp, sets["acc"])
    wm = fractions(samp, sets["wm"])
    a = acc[acc > ACC_THRESHOLD]
    return SlabQC(acc_n=int(len(a)), acc_eff=float(a.sum()),
                  acc_snr=float(np.sqrt((a ** 2).sum())),
                  wm75_eff=float(wm[wm > WM75_THRESHOLD].sum()),
                  nonbrain=float((samp == 0).mean()))


def _inside_volume(labels, geom) -> bool:
    ijk = labels.world_to_voxel(geom.press_corners_3d())
    shape = np.array(labels.data.shape)
    return bool(np.all((ijk >= -0.5) & (ijk <= shape - 0.5)))


def slab_geometry(template: MRSIGeometry, acc_xyz: np.ndarray, *, dphi: float = DPHI_DEG,
                  height: float = HEIGHT_MM, shift_ap: float = SHIFT_AP_MM) -> tuple[MRSIGeometry, float, float]:
    """The rule applied to one subject: ``(geometry, acc_axis_deg, tilt_deg)``.

    Only the slab's orientation and centre change; FOV, matrix, zero-fill and
    PRESS size come from ``template``. The in-plane R-L axis is kept along the
    template's row direction, which must be (anti)parallel to scanner R-L.
    """
    row = np.asarray(template.row_dir, float)
    if abs(abs(row[0]) - 1) > 1e-3:
        raise PrescriptionError(
            f"template row direction {np.round(row, 3)} is not along R-L; the rule "
            "tilts about the R-L axis only")
    row = np.array([np.sign(row[0]), 0.0, 0.0])
    axis = acc_axis_deg(acc_xyz)
    tilt = axis + dphi
    phi = math.radians(tilt)
    u = np.array([0.0, math.cos(phi), math.sin(phi)])    # slab A-P axis, pointing anterior
    # Keep normal = row x col pointing superior, as a P-file geometry has it.
    col = -u if row[0] < 0 else u
    normal = np.cross(row, col)
    anchor = acc_xyz.mean(axis=0)
    center = anchor + height * normal + shift_ap * u
    geom = replace(template, center=center, press_center=center,
                   row_dir=row, col_dir=col, normal=normal)
    return geom, axis, tilt


def prescribe(labels, template: MRSIGeometry | None = None, **rule) -> Prescription:
    """Apply the rule to ``labels`` (a :class:`~..imaging.dicom.Volume` of label ids)."""
    acc = acc_world(labels)
    if len(acc) == 0:
        raise PrescriptionError("no anterior-cingulate label (DKT 1002/2002/1026/2026) "
                                "in the volume; is it a DKT parcellation?")
    anchor = acc.mean(axis=0)
    template = template or default_geometry(anchor)
    geom, axis, tilt = slab_geometry(template, acc, **rule)

    half_ap = geom.analyzed_shape()[1] * geom.voxel_size[1] / 2
    u = -geom.col_dir if geom.row_dir[0] < 0 else geom.col_dir
    ends = np.array([geom.center - half_ap * u, geom.center + half_ap * u])

    flat = replace(template, center=geom.center, press_center=geom.center)
    qc, qc_flat = _qc(labels, geom), _qc(labels, flat)

    warnings = []
    if not TILT_RANGE_DEG[0] <= tilt <= TILT_RANGE_DEG[1]:
        warnings.append(f"tilt {tilt:+.0f} deg is outside the {TILT_RANGE_DEG[0]:+.0f}.."
                        f"{TILT_RANGE_DEG[1]:+.0f} deg seen in the derivation set: check "
                        "the ACC outline on the image before using it")
    if not ACC_VOXELS_RANGE[0] <= len(acc) <= ACC_VOXELS_RANGE[1]:
        warnings.append(f"acc label is {len(acc)} voxels (expected "
                        f"{ACC_VOXELS_RANGE[0]}-{ACC_VOXELS_RANGE[1]}): check the segmentation")
    if qc.nonbrain > NONBRAIN_WARN:
        warnings.append(f"{100 * qc.nonbrain:.0f}% of the grid is outside the brain "
                        "(lipid risk): tighten the box or move it inward")
    if not _inside_volume(labels, geom):
        warnings.append("the PRESS box extends past the edge of the T1 volume")
    return Prescription(geometry=geom, acc_axis_deg=axis, tilt_deg=tilt, center=geom.center,
                        acc_centroid=anchor, line_ends=ends, qc=qc, qc_flat=qc_flat,
                        acc_voxels=int(len(acc)), warnings=warnings)
