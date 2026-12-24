"""Read Siemens single-voxel MRS from an MR Spectroscopy Storage DICOM.

Siemens scanners (the MAGNETOM Cima.X piglet sessions, first) store single-voxel
spectroscopy as a DICOM (SOP 1.2.840.10008.5.1.4.1.1.4.2), not a GE P-file. The
complex FID is in ``SpectroscopyData`` (5600,0020) and the voxel geometry in the
``VolumeLocalizationSequence`` (0018,9126). The FID is coil-combined and averaged
(the exported result, not per-coil raw), so it fits directly. No unsuppressed
water reference is exported, so there is no ECC, no PWS and no water scaling:
results are ratios to tCr.

⚠️ The FID must be **conjugated** for LCModel (Siemens/Bruker sign convention) —
as-is gives no fit, conjugated fits cleanly. The GE sLASER basis fits it with only
a field-strength correction (pass ``hzppm`` = transmitter frequency to LCModel):
ppm is field-invariant, so 123.25 vs 127.76 MHz needs no new basis. The data are
PRESS though, so coupled metabolites are biased against that basis (cpb-mrs saw
tCr-referenced values about 20 % low); results carry a ``sequence`` column saying so.

Moved here from cpb-mrs (2026-09-29), which now imports it from this module.
"""

from __future__ import annotations

import functools
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..imaging.pfile import MRSIGeometry

MRS_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.4.2"
#: DICOM patient coords are LPS; the pipeline works in RAS (flip x, y).
_LPS_TO_RAS = np.array([-1.0, -1.0, 1.0])
#: What a Siemens row's ``sequence`` column says.
SIEMENS_SEQUENCE = "Siemens PRESS (sLASER basis)"


@dataclass
class SiemensSVS:
    fid: np.ndarray            # complex, conjugated for LCModel
    spectral_width: float      # Hz
    hzppm: float               # transmitter frequency, MHz (= Hz per ppm)
    geometry: MRSIGeometry
    echo_time_ms: float
    source: Path
    #: For averaging parity with the GE recon result (no separate water FID here).
    fid_before_pws: np.ndarray | None = None
    series_number: int = 0
    n_average: int = 0
    tr_ms: float = float("nan")
    #: How the coils were combined: "scanner" for a DICOM, else ours (twix).
    coil_combine: str = "scanner"
    n_coils: int = 0
    excluded_coils: list = field(default_factory=list)
    #: PRESS / STEAM / sLASER when the source says (twix header); '' for a DICOM.
    sequence: str = ""
    drift_hz: tuple = (0.0, 0.0)
    coherence: float = float("nan")


def _value(ds, tag, default=None):
    """``tag``'s value, at the top level or inside a (functional-group) sequence.

    ⚠️ Enhanced MR Spectroscopy objects keep TE, TR and NumberOfAverages in the
    SharedFunctionalGroupsSequence (MREchoSequence, MRTimingAndRelatedParameters,
    MRAveragesSequence), not at the top level, so a plain ``ds.get`` finds nothing.
    """
    el = ds.get(tag)
    if el is not None and el.value not in (None, ""):
        return el.value
    for item in ds:
        if item.VR == "SQ":
            for sub in item.value:
                found = _value(sub, tag)
                if found is not None:
                    return found
    return default


def _voi_geometry(ds) -> MRSIGeometry:
    """Build an MRSIGeometry from the Siemens VolumeLocalizationSequence (RAS)."""
    slabs = ds[(0x0018, 0x9126)].value  # 3 items: thickness, orientation, mid position
    center_lps = np.asarray(slabs[0][(0x0018, 0x9106)].value, float)
    axes, thick = [], []
    for s in slabs:
        o = np.asarray(s[(0x0018, 0x9105)].value, float) * _LPS_TO_RAS
        axes.append(o / (np.linalg.norm(o) or 1.0))
        thick.append(float(s[(0x0018, 0x9104)].value))
    te = _value(ds, (0x0018, 0x9082)) or _value(ds, (0x0018, 0x0081))
    tr = _value(ds, (0x0018, 0x0080))
    return _box_geometry(
        center=center_lps * _LPS_TO_RAS, axes=np.array(axes), thick=np.array(thick),
        te_ms=float(te) if te is not None else float("nan"),
        tr_ms=float(tr) if tr is not None else float("nan"),
        series_desc=str(_value(ds, (0x0008, 0x103E), "")), psd="svs_se")


def _box_geometry(center, axes, thick, te_ms, tr_ms, series_desc, psd) -> MRSIGeometry:
    """A single-voxel box as an MRSIGeometry: ``axes`` are three unit vectors (RAS),
    ``thick`` the box size along each. Shared by the DICOM and twix readers.

    The three axes are assigned to normal / row / col by their dominant scanner axis.
    """
    axes = np.asarray(axes, float)
    thick = np.asarray(thick, float)
    normal_i = int(np.argmax(np.abs(axes @ [0, 0, 1])))
    rest = [i for i in range(3) if i != normal_i]
    row_i = rest[int(np.argmax([abs(axes[i] @ [1, 0, 0]) for i in rest]))]
    col_i = [i for i in rest if i != row_i][0]
    row, col, normal = axes[row_i], axes[col_i], axes[normal_i]
    size = np.array([thick[row_i], thick[col_i], thick[normal_i]])
    center = np.asarray(center, float)
    return MRSIGeometry(
        center=center, row_dir=row, col_dir=col, normal=normal,
        fov=(240.0, 240.0), slice_thickness=float(size[2]), matrix=(1, 1),
        zerofill=1, press_center=center, press_size=size, psd=psd,
        revision=0.0, te_ms=float(te_ms), tr_ms=float(tr_ms),
        series_desc=series_desc)


class MultiVoxelMRS(ValueError):
    """A Siemens MRS DICOM holding a spectroscopic-imaging grid (CSI), not one voxel."""


def _grid(ds) -> tuple[int, int]:
    """(Columns, Rows) of an MRS DICOM's spatial grid; (1, 1) for a single voxel."""
    return (int(_value(ds, (0x0028, 0x0011), 1) or 1),
            int(_value(ds, (0x0028, 0x0010), 1) or 1))


def is_single_voxel(path: str | Path) -> bool:
    """Whether an MRS DICOM is one voxel (False for a CSI grid or an unreadable file)."""
    try:
        import pydicom
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True,
                             specific_tags=["Rows", "Columns"])
        return _grid(ds) == (1, 1)
    except Exception:
        return False


def read_siemens_svs(path: str | Path) -> SiemensSVS:
    """Read a Siemens MRS DICOM into a conjugated FID plus geometry and metadata.

    Raises :class:`MultiVoxelMRS` for a CSI DICOM: its spectral data is every
    voxel's FID back to back, which read as one voxel is a meaningless long FID."""
    import pydicom

    path = Path(path)
    ds = pydicom.dcmread(str(path), force=True)
    cols, rows = _grid(ds)
    if (cols, rows) != (1, 1):
        raise MultiVoxelMRS(f"{path}: Siemens spectroscopic imaging ({cols} x {rows} voxels); "
                            f"only single-voxel MRS DICOMs are supported")
    raw = np.frombuffer(ds[(0x5600, 0x0020)].value, dtype="<f4")
    fid = np.conj(raw[0::2] + 1j * raw[1::2])          # conjugate for LCModel
    sw = float(ds[(0x0018, 0x9052)].value)
    txf = float(ds[(0x0018, 0x9098)].value)
    geom = _voi_geometry(ds)
    return SiemensSVS(
        fid=fid, spectral_width=sw, hzppm=txf, geometry=geom,
        echo_time_ms=geom.te_ms, source=path,
        series_number=int(_value(ds, (0x0020, 0x0011), 0) or 0),
        n_average=int(float(_value(ds, (0x0018, 0x0083), 0) or 0)),
        tr_ms=geom.tr_ms)


def is_siemens_mrs(path: str | Path) -> bool:
    """Whether ``path`` is a Siemens (or other) MR Spectroscopy Storage DICOM."""
    try:
        st = Path(path).stat()
    except OSError:
        return False
    return _is_mrs_cached(str(path), st.st_mtime_ns, st.st_size)


@functools.lru_cache(maxsize=4096)
def _is_mrs_cached(path: str, _mtime_ns: int, _size: int) -> bool:
    """Header check, cached per file version (a listing asks about one file often)."""
    try:
        import pydicom
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True,
                             specific_tags=["SOPClassUID"])
        return str(getattr(ds, "SOPClassUID", "")) == MRS_SOP_CLASS
    except Exception:
        return False


def find_siemens_svs(session_dir: str | Path) -> dict[str, list[Path]]:
    """Group a session's single-voxel MRS DICOMs by acquisition.

    A Flywheel session holds each acquisition in its own folder; the repeated
    single-voxel components (``svs_se_30``, ``svs_se_30_1`` ...) collapse to one
    base name so they can be averaged. Returns ``{base_name: [dicom, ...]}``.
    """
    import pydicom

    groups: dict[str, list[Path]] = {}
    for acq in sorted(Path(session_dir).iterdir()):
        if not acq.is_dir():
            continue
        dcms = sorted(acq.glob("*.dcm"))
        if dcms and is_siemens_mrs(dcms[0]):
            if not is_single_voxel(dcms[0]):
                print(f"# skipping {acq.name}: Siemens spectroscopic imaging (CSI), "
                      f"not supported", file=sys.stderr)
                continue
            # ⚠️ Grouped by the header's series description, not the folder name.
            # Stripping a ``_<n>`` suffix off the folder turns ``svs_se_30`` into
            # ``svs_se`` but ``svs_se_30_1`` into ``svs_se_30`` -- the first repeat
            # (TE 30 in the name) landed in a group of its own.
            ds = pydicom.dcmread(str(dcms[0]), stop_before_pixels=True, force=True)
            base = (str(getattr(ds, "SeriesDescription", "") or "")
                    or re.sub(r"_\d+$", "", acq.name))
            groups.setdefault(base, []).extend(sorted(dcms))
    return groups


def _first_dcm(acq: Path) -> Path | None:
    """The first ``.dcm`` directly in an acquisition folder.

    ⚠️ Directly, not one folder further down: with that, a STUDY folder looks like
    a session (its session's acquisitions sit one level below it), and which one
    wins depends on how the folder names happen to sort.
    """
    return next(iter(sorted(acq.glob("*.dcm"))), None)


#: GE layouts' own folder names (``<exam>_<series>_<n>.dicom`` / ``..._pfile.7``):
#: never a Siemens acquisition, so their headers are not read while searching.
_GE_FOLDER = re.compile(r"(\.dicom|pfile\.7)$")


def _mrs_acquisition_dirs(folder: Path):
    """Immediate subfolders of ``folder`` that hold an MR Spectroscopy DICOM (lazy)."""
    try:
        subs = sorted(d for d in folder.iterdir()
                      if d.is_dir() and not d.name.startswith(".")
                      and not _GE_FOLDER.search(d.name))
    except OSError:
        return
    for acq in subs:
        first = _first_dcm(acq)
        if first is not None and is_siemens_mrs(first):
            yield acq


def siemens_acquisitions(folder: str | Path) -> int:
    """How many single-voxel acquisitions ``folder`` holds: immediate subfolders with an
    MR Spectroscopy DICOM, plus twix ``.dat`` files that look like single voxels (in the
    folder or one below; judged by filename, no file is opened)."""
    from .twix import twix_files
    folder = Path(folder)
    return sum(1 for _ in _mrs_acquisition_dirs(folder)) + len(twix_files(folder))


def is_siemens_session(folder: str | Path) -> bool:
    """Whether ``folder`` is a Siemens session (a subfolder holds an MRS DICOM, or it
    holds a single-voxel twix ``.dat``, directly or one folder down).

    Stops at the first MRS acquisition: this runs on every folder of a data tree
    while the web app lists studies.
    """
    from .twix import has_twix_svs
    folder = Path(folder)
    return folder.is_dir() and (next(_mrs_acquisition_dirs(folder), None) is not None
                                or has_twix_svs(folder))


def find_siemens_sessions(root: str | Path, max_depth: int = 3) -> list[Path]:
    """Siemens sessions at or below ``root``, at most ``max_depth`` folders down.

    For pointing at a study folder that holds sessions (``Siemens piglet PRESS/`` ->
    ``No-Surgery/``) rather than at a session. A session is not searched inside.
    """
    root = Path(root)
    found: list[Path] = []
    level = [root]
    for _depth in range(max_depth + 1):
        nxt = []
        for d in level:
            if is_siemens_session(d):
                found.append(d)
                continue
            try:
                nxt += sorted(c for c in d.iterdir()
                              if c.is_dir() and not c.name.startswith("."))
            except OSError:
                continue
        level = nxt
        if not level:
            break
    return found


def siemens_t1_nifti(session_dir: str | Path) -> Path | None:
    """The session's T1 as NIfTI, for the box-on-T1 figure (``None`` if absent).

    Siemens T1s arrive as one Enhanced-MR DICOM (all slices in one file, per-frame
    positions), which the pipeline's classic-DICOM loader cannot stack; the
    ``.nii.gz`` exported beside it is read instead. Picks a ``t1*`` folder that is
    not a reformat (``_MPR_``), preferring the non-``_ND`` original.
    """
    cands = []
    for d in Path(session_dir).iterdir():
        name = d.name.lower()
        if d.is_dir() and name.startswith("t1") and "_mpr_" not in name:
            nii = next(iter(sorted(d.glob("*.nii.gz")) or sorted(d.glob("*.nii"))), None)
            if nii is not None:
                cands.append((name.endswith("_nd"), len(name), nii))
    return min(cands)[2] if cands else None


def _register(fid: np.ndarray, ref: np.ndarray, sw: float, npts: int = 512):
    """(df_hz, dphase) aligning ``fid`` onto ``ref`` over the early, high-SNR FID."""
    from scipy.optimize import minimize

    t = np.arange(fid.size) / sw
    a, b = fid[:npts], ref[:npts]

    def cost(x):
        g = a * np.exp(1j * (2 * np.pi * x[0] * t[:npts] + x[1]))
        return float(np.sum(np.abs(g - b) ** 2))

    r = minimize(cost, [0.0, 0.0], method="Nelder-Mead",
                 options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 2000})
    return float(r.x[0]), float(r.x[1])


def register_average(fids: list[np.ndarray], sw: float):
    """Frequency/phase-register repeats onto the first, then average.

    Returns ``(mean_fid, drifts_hz, coherence)``: each repeat's frequency offset
    from the first, and ``|mean of first points| / mean |first point|`` (1.0 =
    perfectly in phase). Same registration as cpb-mrs's repeat averaging.
    """
    fids = [np.asarray(f) for f in fids]
    t = np.arange(fids[0].size) / sw
    aligned, drifts = [fids[0]], [0.0]
    for f in fids[1:]:
        df, dph = _register(f, fids[0], sw)
        drifts.append(df)
        aligned.append(f * np.exp(1j * (2 * np.pi * df * t + dph)))
    stack = np.vstack(aligned)
    coherence = float(np.abs(stack[:, 0].mean()) / np.mean(np.abs(stack[:, 0])))
    return stack.mean(axis=0), drifts, coherence


def to_svs_result(fid: np.ndarray, spectral_width: float, hzppm: float, n_average: int):
    """An :class:`~mrsi_pipeline.svs.recon.SVSResult` for a Siemens FID (no water)."""
    from .recon import SVSResult
    return SVSResult(fid=np.asarray(fid), water=np.zeros(0, complex), n_coils=1,
                     n_water=0, n_average=int(n_average), spectral_width=spectral_width,
                     hzppm=hzppm, ecc_applied=False)


def discover_siemens(data_dir: str | Path) -> list[tuple[str, list[Path]]]:
    """``(id, [dicom | dat, ...])`` voxels: one per repeat, plus one average per group,
    plus one per single-voxel twix file (``mid<MID>``).

    A repeat is ``<SeriesNumber>`` (so ``svs34`` downstream); a group of two or
    more repeats also gets ``avg<first series>`` (``svsavg34``), their registered
    average.
    """
    import pydicom

    out: list[tuple[str, list[Path]]] = []
    for _base, files in find_siemens_svs(data_dir).items():
        numbered = []
        for f in files:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
            numbered.append((int(getattr(ds, "SeriesNumber", 0) or 0), f))
        numbered.sort()
        out += [(str(n) if n else f.parent.name, [f]) for n, f in numbered]
        if len(numbered) > 1:
            first = numbered[0][0] or numbered[0][1].parent.name
            out.append((f"avg{first}", [f for _n, f in numbered]))
    # Raw twix: one voxel per file, ``mid<MID>``, never averaged with the DICOM of the
    # same acquisition (both are listed, so scanner vs our coil combine can be compared).
    from .twix import discover_twix
    out += discover_twix(data_dir)
    return out
