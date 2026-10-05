"""Multi-echo GRE: loader, R2*, QSM, SWI dark spots, box sampling, region pooling."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pydicom = pytest.importorskip("pydicom")
pytest.importorskip("scipy")

from mrsi_pipeline.imaging import qsm as Q  # noqa: E402
from mrsi_pipeline.imaging.dicom import Volume  # noqa: E402
from mrsi_pipeline.imaging.inbox import (merge_scan, merge_svs, region_metrics,  # noqa: E402
                                         sample_values_at)
from mrsi_pipeline.imaging.megre import load_megre  # noqa: E402
from mrsi_pipeline.imaging.relaxometry import r2star  # noqa: E402
from mrsi_pipeline.imaging.swi import dark_spots  # noqa: E402


def _write_slice(path, arr, echo, te, kind, z):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.SeriesNumber, ds.SeriesDescription = 20, "FSPGR ME QSM 1x1x1.6"
    ds.EchoNumbers, ds.EchoTime = echo, te
    ds.MagneticFieldStrength = 3
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [-4.0, -4.0, float(z)]
    ds.PixelSpacing = [1.0, 1.0]
    ds.SliceThickness = 1.0
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
    ds.PixelData = arr.astype(np.int16).tobytes()
    ds.add_new((0x0043, 0x102F), "SS", kind)
    ds.save_as(str(path), enforce_file_format=True)


def test_loader_groups_echoes_and_components_and_undoes_slice_alternation(tmp_path):
    rng = np.random.default_rng(0)
    truth = {}
    n = 0
    for e, te in ((1, 3.0), (2, 6.0)):
        for z in range(4):
            mag = 1000 + rng.integers(0, 100, (8, 8))
            ph = 0.3 * e + 0.0 * z
            sign = -1 if z % 2 else 1                   # GE: every other slice flipped
            re_, im_ = sign * mag * np.cos(ph), sign * mag * np.sin(ph)
            truth[(e, z)] = mag * np.exp(1j * ph)
            for kind, a in ((0, mag), (2, re_), (3, im_)):
                n += 1
                _write_slice(tmp_path / f"im{n:03d}.dcm", np.round(a), e, te, kind, z)
    m = load_megre(tmp_path)
    assert m.mag.shape == (8, 8, 4, 2) and list(m.te_ms) == [3.0, 6.0]
    assert np.allclose(m.voxel_mm, [1, 1, 1])
    # slice alternation removed: phase continuous along z, matches truth (data[i,j] = pixel[j,i])
    for (e, z), c in truth.items():
        assert np.allclose(m.cplx[..., z, e - 1], c.T, atol=1.5)


def test_r2star_recovers_a_known_decay():
    te = np.arange(1, 13) * 3.0
    r2 = 25.0
    mag = (1000 * np.exp(-te / 1000 * r2))[None, None, None, :] * np.ones((4, 4, 2, 1))
    mag[0, 0, 0, :] = 0                                    # a background voxel
    out = r2star(mag, te, floor=5.0)
    assert np.nanmedian(out) == pytest.approx(r2, rel=0.01)
    assert np.isnan(out[0, 0, 0])


def test_qsm_recovers_a_susceptibility_sphere():
    n = 64
    vox = (1.0, 1.0, 1.0)
    g = np.indices((n, n, n)) - n / 2
    r = np.sqrt((g ** 2).sum(0))
    brain = r < 26
    chi_true = np.where(r < 6, 0.1, 0.0)                      # 0.1 ppm = 100 ppb sphere
    d = Q.dipole_kernel((n, n, n), vox, (0, 0, 1))
    local_ppm = np.real(np.fft.ifftn(d * np.fft.fftn(chi_true)))
    bg = 0.02 * (g[2] ** 2 - 0.5 * (g[0] ** 2 + g[1] ** 2)) / 26 ** 2   # harmonic background
    field_hz = (local_ppm + bg) * Q.GAMMA_MHZ_PER_T * 3.0
    te = np.arange(1, 9) * 3.0
    mag = 1000 * np.exp(-te / 1000 * 20)[None, None, None, :] * brain[..., None]
    cplx = (mag * np.exp(1j * Q.PHASE_SIGN * 2 * np.pi * field_hz[..., None] * te / 1000)
            ).astype(np.complex64)
    aff = np.eye(4)
    ref = brain & (r > 15) & (r < 20)
    chi, local, total, m, off = Q.qsm(cplx, mag, te, aff, brain, 3.0, ref_mask=ref)
    centre = chi[r < 3].mean()
    # Early-stopped, unrestricted LSQR shrinks sources ~30 % (documented in qsm.py):
    # the sphere comes back at ~70 ppb, positive and well above its surroundings.
    assert 55.0 < centre < 85.0                              # ppb
    assert centre > 10 * abs(np.nanmean(chi[m & (r > 9) & (r < 14)]))
    assert abs(np.nanmean(chi[ref & m])) < 1.0              # referenced to 0
    assert np.abs(local[m & (r > 12)]).mean() < 0.2 * np.abs(field_hz[m & (r > 12)]).mean()


def test_swi_dark_spots_follow_the_cpb_definition():
    # bounded noise: nothing but the planted spots can fall below median - 2.5 MAD
    v = np.full((10, 10, 10), 100.0) + np.random.default_rng(1).uniform(-1, 1, (10, 10, 10))
    v[2:4, 2:4, 2:4] = 20                                    # one 8-voxel dark cluster
    v[7, 7, 7] = 20                                          # one isolated dark voxel
    out = dark_spots(v.ravel(), (10, 10, 10), 1.0)
    assert out["swi_n_clusters"] == 2
    assert out["swi_largest_cluster_mm3"] == 8.0
    assert out["swi_dark_fraction"] == pytest.approx(9 / 1000)


def test_box_sampling_is_trilinear_and_nan_outside():
    data = np.fromfunction(lambda i, j, k: i + 10 * j + 100 * k, (10, 10, 10), dtype=float)
    vol = Volume(data=data.astype(np.float32), affine=np.eye(4))
    offs = np.array([[0.5, 0, 0], [0, 0.5, 0], [100, 0, 0]])
    vals = sample_values_at(vol, (2, 3, 4), offs)
    assert vals[0] == pytest.approx(2.5 + 30 + 400)
    assert vals[1] == pytest.approx(2 + 35 + 400)
    assert math.isnan(vals[2])


def test_region_pooling_and_idempotent_merge(tmp_path):
    scan = "t_8"
    reg = tmp_path / f"{scan}_regions"
    reg.mkdir()
    pd.DataFrame({"mask_value": [1, 2, 3], "weight": [1.0, 3.0, 2.0],
                  "included": [True, True, False]}).to_csv(reg / f"{scan}_acc_weights.csv", index=False)
    sub = pd.DataFrame({"mask_value": [1, 2, 3], "r2s_median": [20.0, 30.0, 99.0],
                        "r2s_sd": [2.0, 2.0, 2.0], "t2s_median_ms": [50.0, 33.0, 10.0],
                        "qsm_median_ppb": [0.0, 40.0, 500.0], "qsm_sd_ppb": [10.0, 10.0, 10.0],
                        "swi_dark_fraction": [0.0, 0.1, 0.9]})
    r = region_metrics(sub, reg, scan).set_index("structure").loc["acc"]
    assert r.r2s_median == pytest.approx((20 + 3 * 30) / 4)          # excluded voxel ignored
    assert r.r2s_sd == pytest.approx(np.sqrt((1 * (4 + 7.5 ** 2) + 3 * (4 + 2.5 ** 2)) / 4))
    sub.to_csv(tmp_path / f"{scan}_megre_subvoxels.csv", index=False)
    table = pd.DataFrame({"structure": ["acc", "acc"], "metabolite": ["NAA", "Cre+PCr"],
                          "ratio_af": [1.5, 1.0], "quality_class": ["c", "c"],
                          "quality_pass": [True, True], "quality_note": ["", ""]})
    table.to_csv(tmp_path / f"{scan}_regional_results.csv", index=False)
    assert merge_scan(tmp_path, scan)
    once = pd.read_csv(tmp_path / f"{scan}_regional_results.csv")
    merge_scan(tmp_path, scan)
    pd.testing.assert_frame_equal(once, pd.read_csv(tmp_path / f"{scan}_regional_results.csv"))
    assert once.r2s_median.tolist() == [27.5, 27.5]
    # the gate's verdict stays the last columns, after the appended measures
    assert list(once.columns[-3:]) == ["quality_class", "quality_pass", "quality_note"]
    # no maps for a study -> no columns
    pd.DataFrame({"structure": ["svs3"], "metabolite": ["NAA"]}).to_csv(
        tmp_path / "s_svs_results.csv", index=False)
    assert not merge_svs(tmp_path, "s")
    assert "r2s_median" not in pd.read_csv(tmp_path / "s_svs_results.csv")


def _mrsi_geom():
    from mrsi_pipeline.imaging.pfile import MRSIGeometry

    return MRSIGeometry(
        center=np.zeros(3), row_dir=np.array([1.0, 0, 0]), col_dir=np.array([0, 1.0, 0]),
        normal=np.array([0, 0, 1.0]), fov=(160.0, 160.0), slice_thickness=10.0,
        matrix=(16, 16), zerofill=32, press_center=np.zeros(3),
        press_size=np.array([45.0, 50.0, 10.0]), psd="probe", revision=30.0)


def _map(value):
    from mrsi_pipeline.imaging.dicom import Volume

    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    aff[:3, 3] = -60.0
    rng = np.random.default_rng(0)
    return Volume(data=(value + rng.normal(0, 1, (61, 61, 61))).astype(np.float32), affine=aff)


def test_mrsi_megre_matches_the_svs_layout_with_the_grid():
    """The MRSI figure is the single-voxel layout (rows T1 / R2* / QSM / SWI,
    columns the box's three planes) with the analysed grid drawn in every panel."""
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from mrsi_pipeline.imaging.megre_fig import render_mrsi_megre, render_svs_megre

    g = _mrsi_geom()
    maps = {"r2star": _map(20.0), "qsm": _map(0.0), "swi": _map(900.0),
            "swi_minip": _map(800.0)}
    t1 = _map(500.0)
    images = lambda fig: [a for a in fig.axes if a.get_images()]

    mrsi = render_mrsi_megre(maps, t1, g, "t")
    svs = render_svs_megre(maps, t1, g, "t", swi_threshold=890.0)
    assert len(images(mrsi)) == len(images(svs)) == 12          # 4 rows x 3 planes
    assert [a.get_title() for a in images(mrsi)[:3]] == ["row × col", "row × normal",
                                                          "col × normal"]
    cyan = lambda ax: sum(1 for ln in ax.get_lines() if ln.get_color() == "cyan")
    n_cols, n_rows = g.analyzed_shape()
    first = images(mrsi)
    assert cyan(first[0]) == n_cols * n_rows                     # every cell, in-plane
    assert cyan(first[1]) == (n_cols + 1) + 2                    # boundaries + slab faces
    assert cyan(first[2]) == (n_rows + 1) + 2
    assert all(cyan(ax) == 0 for ax in images(svs))              # no grid for a voxel


def test_browser_lists_the_mrsi_megre_figure(tmp_path):
    from mrsi_pipeline.web.discovery import MRSI_THUMBS, scan_figures

    figs = tmp_path / "25364_figures"
    figs.mkdir()
    (figs / "testcsi25_4_megre.png").write_bytes(b"png")
    (figs / "25364_svs15_megre.png").write_bytes(b"png")        # a voxel's, not the scan's
    found = scan_figures(tmp_path, "25364_figures", "testcsi25_4")
    assert set(found) == {"megre"} and found["megre"].name == "testcsi25_4_megre.png"
    assert "megre" in MRSI_THUMBS


def test_mrsi_dark_spots_use_each_sub_voxels_threshold():
    """The figure's per-cell thresholds reproduce the regional table's
    swi_dark_fraction: counting the cell lattice below its own threshold gives
    the fraction subvoxel_metrics writes."""
    from mrsi_pipeline.imaging.dicom import Volume
    from mrsi_pipeline.imaging.inbox import SAMPLE_MM, sample_values_at, subvoxel_metrics
    from mrsi_pipeline.imaging.megre_fig import cell_dark_thresholds
    from mrsi_pipeline.segmentation.project import box_offsets

    g = _mrsi_geom()
    swi = _map(900.0)
    data = swi.data.copy()
    data[28:31, 28:31, 29:32] = 100.0          # a dark blob near the grid centre
    swi = Volume(data=data, affine=swi.affine)

    thr = cell_dark_thresholds(swi, g)
    assert len(thr) == len(g.analyzed_indices())
    table = subvoxel_metrics({"swi": swi}, g).set_index("mask_value")["swi_dark_fraction"]
    vx, vy = g.voxel_size
    offs = box_offsets(g.row_dir, g.col_dir, g.normal, (vx, vy, g.slice_thickness), SAMPLE_MM)
    for mv, cell in enumerate(g.analyzed_indices(), start=1):
        v = sample_values_at(swi, g.cell_center(*cell), offs)
        v = v[np.isfinite(v)]
        assert float((v < thr[cell]).mean()) == pytest.approx(table[mv])
    assert table.max() > 0                    # the blob is found
