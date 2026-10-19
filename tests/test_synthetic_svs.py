"""Synthetic single-voxel P-files: written frames read back through the SVS reader."""
from __future__ import annotations

import ctypes as ct

import numpy as np
import pytest

pytest.importorskip("spec2nii")

from spec2nii.GE.ge_hdr_fields import get_pfile_hdr_fields  # noqa: E402

from mrsi_pipeline.sim.pfile_writer import write_svs_pfile  # noqa: E402
from mrsi_pipeline.svs.pfile import read_coil_frames, read_svs_layout  # noqa: E402

REV, OFFSET, POINTS, N_WATER, N_AVG, COILS = 28.002, 230_000, 16, 2, 3, 2


def _svs_template(path):
    class H(ct.LittleEndianStructure):
        _pack_ = 1
        _fields_ = get_pfile_hdr_fields(REV)
    h = H()
    h.rhr_rh_rdbm_rev, h.rhr_rdb_hdr_off_data = REV, OFFSET
    h.rhr_rh_frame_size, h.rhr_xcsi, h.rhr_ycsi = POINTS, 1, 1
    h.rhr_rh_da_yres = 1 + N_WATER + N_AVG
    h.rhi_user4 = N_AVG
    setattr(h, "rhr_rh_dab[0]_start_rcv", 0)
    setattr(h, "rhr_rh_dab[0]_stop_rcv", COILS - 1)
    h.rhr_spectral_width, h.rhr_rh_ps_mps_freq = 5000.0, 1277986250
    raw = bytes(h) + bytes(OFFSET - ct.sizeof(H))
    path.write_bytes(raw + bytes(COILS * (1 + N_WATER + N_AVG) * POINTS * 8))
    return path


def test_svs_frames_round_trip_with_one_scale_for_every_coil(tmp_path):
    tpl = _svs_template(tmp_path / "tpl.7")
    rng = np.random.default_rng(0)
    coils = []
    for c in range(COILS):
        w = (rng.normal(size=(N_WATER, POINTS)) + 1j * rng.normal(size=(N_WATER, POINTS))) * 40 * (c + 1)
        m = rng.normal(size=(N_AVG, POINTS)) + 1j * rng.normal(size=(N_AVG, POINTS))
        coils.append((w, m))
    out = write_svs_pfile(tpl, tmp_path / "P00015.7", coils, peak_counts=2 ** 20)
    lay = read_svs_layout(out)
    assert (lay.n_coils, lay.n_water, lay.n_average, lay.points) == (COILS, N_WATER, N_AVG, POINTS)
    back = [read_coil_frames(out, c, lay) for c in range(COILS)]
    scale = 2 ** 20 / max(np.abs(w).max() for w, _ in coils)
    for (w, m), b in zip(coils, back):
        np.testing.assert_allclose(b, np.vstack([w, m]) * scale, atol=1.0)   # int32 rounding
    with pytest.raises(ValueError, match="coils given"):
        write_svs_pfile(tpl, tmp_path / "x.7", coils[:1])
