"""Read Siemens single-voxel MRS from raw twix ``.dat`` files.

The scanner's DICOM (:mod:`.siemens`) is coil-combined and averaged on the scanner.
The twix file is the raw data: every coil and every average, plus the noise prescan.
Here we combine the coils, register and average the repeats, and hand back the same
:class:`~.siemens.SiemensSVS` the DICOM reader gives, so everything downstream (the
SVS CLI, tissue fractions, figures) is shared.

Read with pymapvbvd. spec2nii refuses Syngo XB10 twix (``IncompatibleSoftwareVersion``),
which is what Meng Gu's 7T phantom data were (2026-12-24).

**Established on that data** (svs_se TE 135 and svs_st TE 136, 64 coils, 64 averages,
compared with the scanner's own DICOM from the same session):

* mapvbvd removes the 2x readout oversampling. That leaves ``lVectorSize`` points plus
  some before the echo top: 576 for 512 (svs_se) and 1120 for 1024 (svs_st). The
  dwell time ``alDwellTime[0]`` is the oversampled one, so the spectral width is
  ``1e9 / (2 * dwell_ns)`` (1000 Hz for svs_se, which matches the DICOM).
* The echo top is sample ``centerCol / 2 + 1`` after oversampling removal. ``centerCol``
  is the MDH k-space center: 106 for svs_se and 148 for svs_st. That gives 54 and 75,
  which are the integer best matches to the DICOM. The fractional best is 54.25 and
  75.5, within 0.0005 in correlation, so no sub-sample shift is applied (it would mix
  noise between points).
* The FID must be **conjugated**, like the DICOM reader's.
* Coil combination, compared with the scanner FID (|correlation|), and SNR (peak over
  the spread of the outer 15 % of the spectrum):

  =========  ==============  ==============
  combine    svs_se r / SNR  svs_st r / SNR
  =========  ==============  ==============
  SVD        0.9994 / 715    0.9983 / 527
  whitened   0.9957 / 838    0.9993 / 563
  =========  ==============  ==============

  The noise prescan is in every file, so the data are whitened by default: SNR goes
  up 17 % and 7 %. Registering the averages changes r by under 0.0002. The peak
  frequency matches the scanner's to the bin, and the voxel center, size and axes
  match the DICOM's exactly.

Only single voxels are read. A spectroscopic-imaging (CSI) twix raises
:class:`~.siemens.MultiVoxelMRS`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

from .siemens import MultiVoxelMRS, SiemensSVS, _box_geometry

#: ``meas_MID00155_FID36949_svs_se.dat`` -> MID 155, protocol ``svs_se``.
_TWIX_NAME = re.compile(r"^meas_MID0*(\d+)_FID\d+_(.+)\.dat$", re.IGNORECASE)
#: Protocols that are never a single-voxel spectrum: adjustments, scouts, imaging.
_NOT_SVS = re.compile(r"^(adj|aa|localizer|scout)|scout|localizer|_?csi|mprage|t1|t2|flair|"
                      r"gre|epi|dwi|bold|field_?map", re.IGNORECASE)
#: How many early FID points set the SVD coil weights.
_SVD_POINTS = 64


# --------------------------------------------------------------------------- names

def twix_mid(path: str | Path) -> int | None:
    """The measurement id (``MID``) in a twix filename, or ``None``."""
    m = _TWIX_NAME.match(Path(path).name)
    return int(m.group(1)) if m else None


def looks_like_twix_svs(path: str | Path) -> bool:
    """Whether a filename looks like a single-voxel MRS twix (no file is opened).

    Called on every folder while the web app lists studies, so it must stay cheap.
    Adjustment scans, scouts, localizers and CSI are excluded by their protocol name.
    """
    m = _TWIX_NAME.match(Path(path).name)
    if not m:
        return False
    proto = m.group(2)
    return not _NOT_SVS.search(proto)


def twix_files(folder: str | Path) -> list[Path]:
    """Twix files that look like single voxels, in ``folder`` and one folder below."""
    folder = Path(folder)
    out: list[Path] = []
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return out
    for e in entries:
        if e.name.startswith("."):
            continue
        if e.is_file() and looks_like_twix_svs(e):
            out.append(e)
        elif e.is_dir():
            try:
                out += [f for f in sorted(e.glob("*.dat")) if looks_like_twix_svs(f)]
            except OSError:
                continue
    return out


def has_twix_svs(folder: str | Path) -> bool:
    """Whether ``folder`` (or a subfolder) holds a twix file that looks like a single voxel."""
    return bool(twix_files(folder))


# --------------------------------------------------------------------------- header

def _yaps(hdr: dict, *keys, default=None):
    """A MeasYaps value. ⚠️ Siemens leaves zero values out, so missing means 0 for numbers."""
    my = hdr.get("MeasYaps", {})
    return my.get(tuple(keys), default)


def _num(hdr: dict, *keys, default=0.0) -> float:
    v = _yaps(hdr, *keys, default=None)
    try:
        return float(v) if v is not None else float(default)
    except (TypeError, ValueError):
        return float(default)


def _text(hdr: dict, *keys) -> str:
    return str(_yaps(hdr, *keys, default="") or "").strip().strip('"')


def sequence_name(hdr: dict) -> str:
    """The sequence file, e.g. ``svs_se`` (from ``%SiemensSeq%\\svs_se``)."""
    raw = _text(hdr, "tSequenceFileName")
    return re.split(r"[\\/]", raw)[-1] if raw else ""


def sequence_label(hdr: dict) -> str:
    """PRESS, STEAM or sLASER from the sequence and protocol names ('' if neither says)."""
    s = f"{sequence_name(hdr)} {_text(hdr, 'tProtocolName')}".lower()
    if "laser" in s:
        return "sLASER"
    if "svs_st" in s or "steam" in s:
        return "STEAM"
    if "svs_se" in s or "press" in s:
        return "PRESS"
    return ""


def spectral_width(hdr: dict) -> float:
    """Hz after oversampling removal: the header's dwell time is the oversampled one."""
    dwell_ns = _num(hdr, "sRXSPEC", "alDwellTime", "0")
    if dwell_ns <= 0:
        raise ValueError("twix header gives no dwell time (sRXSPEC.alDwellTime)")
    return 1e9 / (2.0 * dwell_ns)


def geometry(hdr: dict):
    """The voxel as an :class:`~mrsi_pipeline.imaging.pfile.MRSIGeometry` (RAS, mm).

    From ``sSpecPara.sVoI``: center (dSag, dCor, dTra, which are DICOM LPS), slice normal,
    in-plane rotation and the three sizes. The phase and readout directions follow
    Siemens' fGSLCalcPRS (spec2nii's Python port). Sizes: dThickness along the normal,
    dPhaseFOV along phase, dReadoutFOV along readout.
    """
    from spec2nii.GSL.gslfunctions import calc_prs

    voi = ("sSpecPara", "sVoI")
    pos_lps = np.array([_num(hdr, *voi, "sPosition", k) for k in ("dSag", "dCor", "dTra")])
    gs = np.array([_num(hdr, *voi, "sNormal", k) for k in ("dSag", "dCor", "dTra")])
    if not np.linalg.norm(gs):
        gs = np.array([0.0, 0.0, 1.0])
    gs = gs / np.linalg.norm(gs)
    phi = _num(hdr, *voi, "dInPlaneRot")
    gp, gr = calc_prs(gs, phi, False)
    lps_to_ras = np.array([-1.0, -1.0, 1.0])
    axes = np.array([np.asarray(gr, float), np.asarray(gp, float), gs]) * lps_to_ras
    thick = np.array([_num(hdr, *voi, "dReadoutFOV"), _num(hdr, *voi, "dPhaseFOV"),
                      _num(hdr, *voi, "dThickness")])
    te_us = _num(hdr, "alTE", "0", default=np.nan)
    tr_us = _num(hdr, "alTR", "0", default=np.nan)
    return _box_geometry(
        center=pos_lps * lps_to_ras, axes=axes, thick=thick,
        te_ms=te_us / 1000.0, tr_ms=tr_us / 1000.0,
        series_desc=_text(hdr, "tProtocolName") or sequence_name(hdr),
        psd=sequence_name(hdr) or "svs")


def larmor_mhz(hdr: dict) -> float:
    """The transmitter frequency in MHz (= Hz per ppm)."""
    hz = _num(hdr, "sTXSPEC", "asNucleusInfo", "0", "lFrequency")
    if hz <= 0:
        raise ValueError("twix header gives no transmitter frequency")
    return hz / 1e6


# --------------------------------------------------------------------------- data

def check_single_voxel(dims: dict[str, int], path: str | Path = "") -> None:
    """Raise :class:`MultiVoxelMRS` for a CSI acquisition (phase-encoded lines)."""
    grid = {k: dims.get(k, 1) for k in ("Lin", "Par", "Seg")}
    if any(v > 1 for v in grid.values()):
        shape = " x ".join(f"{k} {v}" for k, v in grid.items() if v > 1)
        raise MultiVoxelMRS(f"{path}: Siemens spectroscopic imaging twix ({shape}); "
                            f"only single-voxel MRS is supported")
    if "Col" not in dims or "Cha" not in dims:
        raise ValueError(f"{path}: not a spectroscopy twix (no Col/Cha dimensions)")


def echo_start(center_col: int, os_factor: int = 2) -> int:
    """First sample of the FID (the echo top) after oversampling removal."""
    return int(center_col) // int(os_factor) + 1


def trim(fid: np.ndarray, start: int, n_points: int) -> np.ndarray:
    """``fid[start:start + n_points]`` along axis 0, refusing a file that is too short."""
    if start < 0 or start + n_points > fid.shape[0]:
        raise ValueError(f"twix readout has {fid.shape[0]} points; cannot take "
                         f"{n_points} from point {start}")
    return fid[start:start + n_points]


def whitening(noise: np.ndarray | None) -> np.ndarray | None:
    """The coil whitening matrix from noise samples ``[samples, coils]`` (None if absent)."""
    if noise is None or noise.size == 0:
        return None
    noise = np.asarray(noise).reshape(-1, noise.shape[-1])
    cov = (noise.conj().T @ noise) / max(noise.shape[0] - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, vals.max() * 1e-12, None)
    return vecs @ np.diag(vals ** -0.5) @ vecs.conj().T


def combine_coils(data: np.ndarray, water: np.ndarray | None = None,
                  noise: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """Combine coils: ``data[N, coils, averages]`` -> ``(combined[N, averages], method)``.

    With an unsuppressed water reference ``[N, coils(, averages)]`` the weights are the
    conjugated first point of each coil's water FID, normalized by its noise variance.
    Without one, they are the dominant singular vector of the average-summed signal
    over its first points (WSVD-style). When there is a noise prescan the data are
    whitened first, so correlated coil noise is accounted for.
    The overall phase is set so the weighted sum's first point is real and positive.
    """
    data = np.asarray(data)
    if data.ndim == 2:
        data = data[:, :, None]
    W = whitening(noise)
    tag = ", noise-whitened" if W is not None else ""
    if W is not None:
        data = np.einsum("ij,njk->nik", W.T, data)
    if water is not None:
        w = np.asarray(water)
        if w.ndim == 3:
            w = w.mean(axis=2)
        if W is not None:
            w = w @ W.T
        weights = np.conj(w[0])
        method = f"water first point{tag}"
    else:
        summed = data.mean(axis=2)
        _u, _s, vh = np.linalg.svd(summed[:_SVD_POINTS], full_matrices=False)
        weights = vh[0].conj()
        method = f"SVD{tag}"
    combined = np.einsum("c,nck->nk", weights, data)
    ref = combined.mean(axis=1)[0]
    if abs(ref) > 0:
        combined = combined * (np.conj(ref) / abs(ref))
    norm = np.linalg.norm(weights)
    if norm > 0:
        combined = combined / norm
    return combined, method


def _load(path: str | Path):
    """``(data[Col, Cha, Ave], dims, center_col, noise[samples, Cha] | None, hdr)``.

    The only pymapvbvd call. Oversampling is removed by mapvbvd (it is the default
    when ``ucRemoveOversampling`` is set; forced here).
    """
    import mapvbvd

    tw = mapvbvd.mapVBVD(str(path), quiet=True)
    meas = tw if isinstance(tw, list) else [tw]
    last = meas[-1]
    if "image" not in last.keys():
        raise ValueError(f"{path}: twix has no image data")
    img = last.image
    img.flagRemoveOS = True
    dims = {d: int(n) for d, n in zip(img.sqzDims, img.sqzSize)}
    check_single_voxel(dims, path)
    img.squeeze = True
    data = np.asarray(img[""])
    order = list(img.sqzDims)
    # [Col, Cha, Ave]; any other loop (Rep, Set) folds into averages.
    keep = ["Col", "Cha"] + [d for d in order if d not in ("Col", "Cha")]
    data = np.transpose(data, [order.index(d) for d in keep])
    data = data.reshape(data.shape[0], data.shape[1], -1)
    center = int(np.asarray(img.centerCol).ravel()[0])

    noise = None
    for m in meas[:-1]:
        if "noise" in m.keys():
            nz = m.noise
            nz.flagRemoveOS = False
            nz.squeeze = True
            arr = np.asarray(nz[""])
            nd = list(nz.sqzDims)
            arr = np.moveaxis(arr, nd.index("Cha"), -1)
            noise = arr.reshape(-1, arr.shape[-1])
    return data, dims, center, noise, last.hdr


def read_twix_svs(path: str | Path, exclude_coils=()) -> SiemensSVS:
    """Read a single-voxel twix into a conjugated, coil-combined, averaged FID.

    ``exclude_coils``: 0-based coil indices dropped before combining (like the GE
    ``--exclude-coils``).
    """
    from .siemens import register_average

    path = Path(path)
    data, dims, center, noise, hdr = _load(path)
    n_points = int(_num(hdr, "sSpecPara", "lVectorSize", default=0)) or data.shape[0]
    data = trim(data, echo_start(center), n_points)
    n_coils = data.shape[1]
    drop = sorted({int(c) for c in exclude_coils if 0 <= int(c) < n_coils})
    if drop:
        keep = [c for c in range(n_coils) if c not in drop]
        data = data[:, keep]
        if noise is not None:
            noise = noise[:, keep]
    combined, method = combine_coils(data, water=None, noise=noise)
    sw = spectral_width(hdr)
    avgs = [np.conj(combined[:, k]) for k in range(combined.shape[1])]   # conjugate for LCModel
    if len(avgs) > 1:
        fid, drifts, coherence = register_average(avgs, sw)
    else:
        fid, drifts, coherence = avgs[0], [0.0], 1.0
    geom = geometry(hdr)
    out = SiemensSVS(
        fid=np.asarray(fid), spectral_width=sw, hzppm=larmor_mhz(hdr), geometry=geom,
        echo_time_ms=geom.te_ms, source=path, series_number=0,
        n_average=len(avgs), tr_ms=geom.tr_ms)
    out.coil_combine = method
    out.n_coils = data.shape[1]
    out.excluded_coils = drop
    out.sequence = sequence_label(hdr)
    out.drift_hz = (float(min(drifts)), float(max(drifts)))
    out.coherence = float(coherence)
    return out


# --------------------------------------------------------------------------- discovery

def discover_twix(session_dir: str | Path) -> list[tuple[str, list[Path]]]:
    """``(id, [dat])`` single voxels in a session: id ``mid<MID>`` (``svsmid155`` downstream).

    The header is read to refuse CSI and files that do not parse (a scan stopped for SAR
    leaves a stub). Each skip is said on stderr.
    """
    out = []
    for f in twix_files(session_dir):
        try:
            import mapvbvd
            tw = mapvbvd.mapVBVD(str(f), quiet=True)
            last = (tw if isinstance(tw, list) else [tw])[-1]
            if "image" not in last.keys():
                raise ValueError("no image data")
            img = last.image
            check_single_voxel({d: int(n) for d, n in zip(img.sqzDims, img.sqzSize)}, f.name)
        except MultiVoxelMRS:
            print(f"# skipping {f.name}: Siemens spectroscopic imaging (CSI) twix, "
                  f"not supported", file=sys.stderr)
            continue
        except Exception as exc:  # a stub or another format
            print(f"# skipping {f.name}: unreadable twix ({type(exc).__name__}: {exc})",
                  file=sys.stderr)
            continue
        mid = twix_mid(f)
        out.append((f"mid{mid}" if mid is not None else f.stem, [f]))
    return out


# --------------------------------------------------------------------------- basis check

def basis_warning(hzppm: float, te_ms: float, sequence: str, basis: str | Path) -> str | None:
    """Why ``basis`` is a poor match for this voxel (None if nothing obvious).

    Field strength: ppm does not depend on field, but coupled multiplets do, so a basis
    simulated or measured at another field is biased for coupled metabolites. TE: read
    from a ``_<n>ms`` in the basis filename when there is one.
    """
    reasons = []
    try:
        head = Path(basis).read_bytes()[:20000].decode("latin-1", "replace")
        m = re.search(r"HZPPPM\s*=\s*([0-9.Ee+-]+)", head)
        if m:
            b = float(m.group(1))
            if b > 0 and abs(hzppm - b) / b > 0.10:
                reasons.append(f"field {hzppm:.1f} MHz, basis {b:.1f} MHz")
    except OSError:
        pass
    m = re.search(r"_(\d+(?:\.\d+)?)ms", Path(basis).name)
    if m and np.isfinite(te_ms) and abs(float(m.group(1)) - te_ms) > 2:
        reasons.append(f"TE {te_ms:g} ms, basis {float(m.group(1)):g} ms")
    if sequence and "laser" in Path(basis).name.lower() and sequence != "sLASER":
        reasons.append(f"{sequence} fitted with an sLASER basis")
    return "; ".join(reasons) or None
