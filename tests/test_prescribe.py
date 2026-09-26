"""``mrsi-prescribe``: the ACC slab rule, its QC, the figure and the CLI.

The rule's constants were derived on 18 real segmentations (see
``segmentation/prescribe.py``); these tests pin the geometry that implements it
on a synthetic ACC ribbon of known angle, so a regression in the maths shows up
without subject data.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from mrsi_pipeline.imaging.dicom import Volume
from mrsi_pipeline.segmentation import prescribe as P
from mrsi_pipeline.segmentation.project import default_label_sets, fractions, sample_labels

ACC_LABEL = 1026      # rostral anterior cingulate (lh), one of the acc ids
WM_LABEL = 2


def _volume(axis_deg=-35.0, centre=(0.0, 20.0, 10.0), half_len=25.0, half_width=4.0,
            half_x=10.0, shape=(160, 160, 160)):
    """WM-filled brain with an acc ribbon along ``axis_deg`` in the (A, S) plane.

    Sized like a real acc (~8000 voxels; the derivation set had 8.8k-13.3k) so
    the label-size warning stays quiet unless a test shrinks it on purpose.
    """
    data = np.zeros(shape, dtype=np.int32)
    affine = np.eye(4); affine[:3, 3] = -np.array(shape) / 2.0
    ijk = np.indices(shape).reshape(3, -1).T
    xyz = ijk + affine[:3, 3]
    inside = np.linalg.norm(xyz / np.array([65.0, 75.0, 60.0]), axis=1) < 1
    data.reshape(-1)[inside] = WM_LABEL
    t = np.radians(axis_deg)
    u = np.array([math.cos(t), math.sin(t)])                 # (A, S) direction
    d = xyz[:, 1:3] - np.array(centre[1:])
    along, across = d @ u, d @ np.array([-u[1], u[0]])
    ribbon = (np.abs(along) < half_len) & (np.abs(across) < half_width) \
        & (np.abs(xyz[:, 0] - centre[0]) < half_x)
    data.reshape(-1)[ribbon] = ACC_LABEL
    return Volume(data=data, affine=affine)


@pytest.fixture(scope="module")
def vol():
    return _volume()


@pytest.fixture(scope="module")
def rx(vol):
    return P.prescribe(vol)


def test_the_acc_axis_is_recovered(vol):
    assert P.acc_axis_deg(P.acc_world(vol)) == pytest.approx(-35.0, abs=1.0)


def test_the_rule_tilts_centres_and_shifts_as_specified(rx):
    g = rx.geometry
    assert rx.tilt_deg == pytest.approx(rx.acc_axis_deg + P.DPHI_DEG)
    u = (rx.line_ends[1] - rx.line_ends[0]) / np.linalg.norm(rx.line_ends[1] - rx.line_ends[0])
    d = rx.center - rx.acc_centroid
    assert d @ g.normal == pytest.approx(P.HEIGHT_MM, abs=1e-6)
    assert d @ u == pytest.approx(P.SHIFT_AP_MM, abs=1e-6)
    assert math.degrees(math.atan2(u[2], u[1])) == pytest.approx(rx.tilt_deg)
    assert u[1] > 0, "line end 2 must be the anterior end"


def test_the_geometry_is_a_valid_right_handed_frame(rx):
    g = rx.geometry
    M = np.stack([g.row_dir, g.col_dir, g.normal])
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-9)
    assert np.allclose(np.cross(g.row_dir, g.col_dir), g.normal)
    assert g.normal[2] > 0, "normal must point superior, as a P-file geometry does"
    assert np.allclose(g.press_center, g.center)
    assert g.analyzed_shape() == (15, 11)


def test_qc_is_the_pipelines_own_region_measure(vol, rx):
    f = fractions(sample_labels(vol, rx.geometry), default_label_sets()["acc"])
    assert rx.qc.acc_eff == pytest.approx(f[f > 0.1].sum())
    assert rx.qc.acc_n == int((f > 0.1).sum())


def test_a_slab_along_a_tilted_acc_beats_a_flat_one(rx):
    assert rx.qc.acc_eff > 1.3 * rx.qc_flat.acc_eff
    assert rx.warnings == []


def test_warnings_fire_for_an_implausible_tilt_and_a_tiny_label():
    steep = P.prescribe(_volume(axis_deg=+20.0))
    assert any("tilt" in w for w in steep.warnings)
    tiny = P.prescribe(_volume(half_len=4.0, half_width=1.0, half_x=2.0))
    assert any("acc label is" in w for w in tiny.warnings)


def test_no_acc_label_is_an_error_not_a_prescription():
    v = _volume(); v.data[v.data == ACC_LABEL] = WM_LABEL
    with pytest.raises(P.PrescriptionError):
        P.prescribe(v)


def test_a_template_whose_rows_are_not_rl_is_refused(vol):
    from dataclasses import replace
    t = replace(P.default_geometry(np.zeros(3)), row_dir=np.array([0.0, 1.0, 0.0]))
    with pytest.raises(P.PrescriptionError):
        P.prescribe(vol, t)


def test_console_coordinates_use_ge_letters():
    assert P.console_coords([-7.94, 46.1, -3.0]) == "L7.9 A46.1 I3.0"
    assert P.console_coords([2.0, -10.0, 18.44]) == "R2.0 P10.0 S18.4"


def test_the_figure_is_written_in_both_orientations(vol, rx, tmp_path):
    pytest.importorskip("matplotlib")
    from mrsi_pipeline.imaging.prescribe_figure import render_prescription
    t1 = Volume(data=(vol.data > 0).astype(float) * 100, affine=vol.affine)
    left = render_prescription(t1, vol, rx, tmp_path / "l.png", title="x")
    right = render_prescription(t1, vol, rx, tmp_path / "r.png", anterior="right")
    assert left.stat().st_size > 20_000 and right.stat().st_size > 20_000
    assert left.read_bytes() != right.read_bytes()


def _write_seg(tmp_path, vol, name="subj01"):
    nib = pytest.importorskip("nibabel")
    mri = tmp_path / f"{name}_seg" / name / "mri"
    mri.mkdir(parents=True)
    nib.save(nib.MGHImage(vol.data.astype(np.int32), vol.affine), mri / "aparc.DKTatlas+aseg.deep.mgz")
    nib.save(nib.MGHImage((vol.data > 0).astype(np.float32) * 100, vol.affine), mri / "orig.mgz")
    return mri / "aparc.DKTatlas+aseg.deep.mgz"


def test_cli_with_labels_writes_png_and_json_without_segmenting(vol, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    labels = _write_seg(tmp_path, vol)

    def boom(*a, **k):
        raise AssertionError("--labels must not run FastSurfer")
    monkeypatch.setattr("mrsi_pipeline.segmentation.fastsurfer.segment", boom)

    from mrsi_pipeline.cli.prescribe import main
    out = tmp_path / "rx"
    assert main(["--labels", str(labels), "--out-dir", str(out)]) == 0
    rec = json.loads((out / "subj01_prescription.json").read_text())
    assert (out / "subj01_prescription.png").stat().st_size > 20_000
    for key in ("tilt_from_axial_deg", "center_console", "centre_line_anterior_end",
                "qc_proposed", "qc_flat_same_centre", "warnings", "rule"):
        assert key in rec
    assert rec["tilt_from_axial_deg"] == pytest.approx(-25.0, abs=1.5)


def test_cli_needs_exactly_one_input(tmp_path):
    from mrsi_pipeline.cli.prescribe import main
    with pytest.raises(SystemExit):
        main(["--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["--t1", str(tmp_path), "--labels", str(tmp_path / "x.mgz")])


def test_the_dicom_folder_is_found_inside_a_nested_export(tmp_path):
    from mrsi_pipeline.cli.prescribe import _dicom_dir
    deep = tmp_path / "export" / "series2"
    deep.mkdir(parents=True)
    for i in range(5):
        (deep / f"IM{i}.dcm").write_bytes(b"x")
    (tmp_path / "export" / "README").write_text("x")
    assert _dicom_dir(tmp_path) == deep
