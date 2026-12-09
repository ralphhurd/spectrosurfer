"""De-identified GE P-file headers: rebuilt from an allowlist, not scrubbed.

A real P-file header carries subject information in named fields (patient name,
ID, birth date, hospital, referring physician, UIDs, dates) and, in places the
header definition does not name, operator text and other free-form bytes. A
scrubber that blanks the PHI fields it knows about leaves whatever it does not
know about. This module goes the other way:

1. start from a buffer of zeros the size of the template header (everything up
   to ``rhr_rdb_hdr_off_data``);
2. copy in only :data:`ALLOWLIST` -- the fields SpectroSurfer reads to find the
   data and its geometry, collected from the code (``recon/pfile_data``,
   ``imaging/pfile``, ``svs/pfile``, ``imaging/discover``, ``io/sources``), plus
   the fields and the few unnamed byte ranges (:data:`UNNAMED_SPANS`, sequence
   constants) that outside GE readers -- spant, Orchestra -- need;
3. set :data:`SYNTHETIC` identity fields to fixed, obviously synthetic values.

Every other byte stays zero. :func:`check_rebuilt` asserts that, and
``tests/test_synthetic_header.py`` checks that a recon of the template with its
header rebuilt matches the original exactly -- i.e. nothing the recon needs was
dropped.

Field offsets come from spec2nii's ctypes header for the template's revision
(:func:`mrsi_pipeline.imaging.pfile._read_header`).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

from ..imaging.pfile import _read_header

#: The fields the code reads (layout, geometry, sequence, discovery). Anything
#: not listed is zero in a rebuilt header.
ALLOWLIST: tuple[str, ...] = (
    # revision and data layout (recon/pfile_data.read_layout, svs/pfile.read_svs_layout)
    "rhr_rh_rdbm_rev", "rhr_rdb_hdr_off_data", "rhr_rh_frame_size", "rhr_rh_da_yres",
    "rhr_rh_nframes", "rhr_rh_point_size", "rhr_rh_raw_pass_size", "rhr_xcsi", "rhr_ycsi",
    "rhr_rh_dab[0]_start_rcv", "rhr_rh_dab[0]_stop_rcv",
    "rhr_spectral_width", "rhr_rh_user0", "rhr_rh_ps_mps_freq", "rhr_rh_user4",
    # geometry and sequence (imaging/pfile.read_mrsi_geometry, svs)
    "rhi_tlhc_R", "rhi_tlhc_A", "rhi_tlhc_S", "rhi_trhc_R", "rhi_trhc_A", "rhi_trhc_S",
    "rhi_brhc_R", "rhi_brhc_A", "rhi_brhc_S", "rhi_ctr_R", "rhi_ctr_A", "rhi_ctr_S",
    "rhi_user4", "rhi_user8", "rhi_user9", "rhi_user10", "rhi_user11", "rhi_user12",
    "rhi_user13", "rhi_user20", "rhi_te", "rhi_tr", "rhi_psdname",
    # series description: decides cortical vs subcortical (analysis/gates.acquisition_class)
    "rhs_se_desc",
    # layout fields other GE readers need although ours does not (2026-12-06): spant's
    # read_pfile takes MRSI vs SVS from csi_dims and the frame count from nechoes, sums
    # the coils over all four receiver ranges, and reads the water-frame count from
    # rh_user19. Without them a sim P-file is read as a broken single voxel.
    "rhr_rh_nechoes", "rhr_csi_dims", "rhr_zcsi", "rhr_rh_user19",
    "rhr_rh_dab[1]_start_rcv", "rhr_rh_dab[1]_stop_rcv",
    "rhr_rh_dab[2]_start_rcv", "rhr_rh_dab[2]_stop_rcv",
    "rhr_rh_dab[3]_start_rcv", "rhr_rh_dab[3]_stop_rcv",
    # GE Orchestra (MATLAB SDK 3.0.3, 2026-12-08): Pfile.Load divides by the pass,
    # slice and readout counts (all zero -> floating-point exception), and
    # Spectro.Mcsi.Parameters takes the temperature (ppm reference) from rh_user7 and the
    # FOV from dfov. Found by delta debugging against the template header; with these
    # plus UNNAMED_SPANS a sim gives Orchestra output bit-identical to the full header.
    "rhr_rh_npasses", "rhr_rh_nslices", "rhr_rh_da_xres", "rhr_rh_user7", "rhi_dfov",
)

#: Fields added on 2026-12-06 for spant (``scripts/synthetic/refresh_sim_headers.py``
#: copies them from the template into sim P-files built before that).
SPANT_FIELDS: tuple[str, ...] = ALLOWLIST[ALLOWLIST.index("rhr_rh_nechoes"):
                                          ALLOWLIST.index("rhr_rh_npasses")]
#: Fields added on 2026-12-08 for GE Orchestra.
ORCHESTRA_FIELDS: tuple[str, ...] = ALLOWLIST[ALLOWLIST.index("rhr_rh_npasses"):]
OUTSIDE_READER_FIELDS: tuple[str, ...] = SPANT_FIELDS + ORCHESTRA_FIELDS

#: Header bytes Orchestra needs that spec2nii's struct does not name, per header
#: revision (``int(rhr_rh_rdbm_rev)``): ``(start, stop, what)``. All three are
#: sequence constants, identical in every rev-28 P-file on the Mac (254 checked,
#: CSI and SVS; the first span differs between CSI and SVS), so copying them from the
#: template carries nothing about the subject.
UNNAMED_SPANS: dict[int, tuple[tuple[int, int, str], ...]] = {
    28: ((134, 138, "two shorts after rh_data_collect_type (0x2023/0x0083, 2018)"),
         (1396, 1400, "int32 = 1"),
         (36912, 36924, "three float32 = 1.0")),
}


def unnamed_spans(header) -> tuple[tuple[int, int], ...]:
    """The :data:`UNNAMED_SPANS` byte ranges for ``header``'s revision."""
    rev = int(header.rhr_rh_rdbm_rev)
    if rev not in UNNAMED_SPANS:
        raise ValueError(f"no UNNAMED_SPANS for header revision {header.rhr_rh_rdbm_rev}: "
                         "find what outside readers need before building sims from it")
    return tuple((a, b) for a, b, _ in UNNAMED_SPANS[rev])

#: Identity fields set to fixed synthetic values (strings are NUL-padded).
SYNTHETIC: dict[str, object] = {
    "rhe_patname": "SYNTH^PHANTOM",
    "rhe_patid": "SYNTH",
    "rhe_hospname": "SpectroSurfer synthetic study",
}


@dataclass
class Field:
    name: str
    offset: int
    size: int


def _fields(header) -> dict[str, Field]:
    cls = type(header)
    out = {}
    for name, *_ in cls._fields_:
        desc = getattr(cls, name)
        out[name] = Field(name, desc.offset, desc.size)
    return out


def template_header(path: str | Path) -> tuple[bytes, object]:
    """The raw header bytes (up to the data offset) and the parsed struct."""
    hdr = _read_header(path)
    n = int(hdr.rhr_rdb_hdr_off_data)
    with open(path, "rb") as fh:
        raw = fh.read(n)
    if len(raw) != n:
        raise ValueError(f"{path}: header shorter than its data offset ({len(raw)} < {n})")
    return raw, hdr


def _put(buf: bytearray, f: Field, value, header) -> None:
    if isinstance(value, str):
        data = value.encode("ascii")[: f.size - 1]
        buf[f.offset:f.offset + f.size] = data + b"\x00" * (f.size - len(data))
        return
    # numeric: let ctypes pack it with the field's own type and endianness
    tmp = type(header).from_buffer_copy(bytes(ctypes.sizeof(type(header))))
    setattr(tmp, f.name, value)
    if getattr(tmp, f.name) != value:              # ctypes wraps silently on overflow
        raise ValueError(f"{f.name}={value!r} does not fit its {f.size}-byte field "
                         f"(stored {getattr(tmp, f.name)!r})")
    raw = bytes(tmp)
    buf[f.offset:f.offset + f.size] = raw[f.offset:f.offset + f.size]


def rebuild(template: str | Path, *, overrides: dict[str, object] | None = None,
            keep: tuple[str, ...] = ALLOWLIST) -> bytes:
    """A header for ``template``'s acquisition carrying none of its other bytes.

    ``overrides`` sets fields after the copy (synthetic exam/series numbers,
    dates, a series description); it may name any header field.
    """
    raw, hdr = template_header(template)
    fields = _fields(hdr)
    missing = [k for k in keep if k not in fields]
    if missing:
        raise KeyError(f"template header lacks allowlisted fields: {missing}")
    buf = bytearray(len(raw))
    for name in keep:
        f = fields[name]
        buf[f.offset:f.offset + f.size] = raw[f.offset:f.offset + f.size]
    for a, b in unnamed_spans(hdr):
        buf[a:b] = raw[a:b]
    for name, value in {**SYNTHETIC, **(overrides or {})}.items():
        if name not in fields:
            raise KeyError(f"unknown header field {name!r}")
        _put(buf, fields[name], value, hdr)
    return bytes(buf)


def allowed_spans(template: str | Path, extra: tuple[str, ...] = ()) -> list[tuple[int, int]]:
    """Byte spans a rebuilt header may populate: allowlist + unnamed spans + synthetic +
    ``extra``."""
    _, hdr = template_header(template)
    fields = _fields(hdr)
    names = (*ALLOWLIST, *SYNTHETIC, *extra)
    return sorted([(fields[n].offset, fields[n].offset + fields[n].size) for n in names]
                  + list(unnamed_spans(hdr)))


def check_rebuilt(header: bytes, template: str | Path, extra: tuple[str, ...] = ()) -> None:
    """Raise unless every byte outside the allowed spans is zero."""
    spans = allowed_spans(template, extra)
    allowed = bytearray(len(header))
    for a, b in spans:
        allowed[a:b] = b"\x01" * (b - a)
    stray = [i for i, (v, ok) in enumerate(zip(header, allowed)) if v and not ok]
    if stray:
        raise ValueError(f"rebuilt header has {len(stray)} non-zero bytes outside the "
                         f"allowlist (first at {stray[0]})")


def write_rebuilt_copy(template: str | Path, out: str | Path, **kw) -> Path:
    """The template P-file with its header rebuilt and its data block untouched
    (the allowlist's bit-identity check: this must recon exactly as the original)."""
    header = rebuild(template, **kw)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(template, "rb") as src, open(out, "wb") as dst:
        src.seek(len(header))
        dst.write(header)
        while chunk := src.read(1 << 22):
            dst.write(chunk)
    return out
