"""The hand-drawn tumor ROI: override, storage, projection, water, anchor, editor."""
from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.imaging.dicom import Volume
from mrsi_pipeline.segmentation import tumor as T
from mrsi_pipeline.segmentation.project import (default_label_sets, fractions,
                                                project_study, sample_labels)
from mrsi_pipeline.segmentation.roi_draw import (MaskEditor, SliceMapper, disc_pixels,
                                                 polygon_pixels)

from mrsi_pipeline.imaging.pfile import MRSIGeometry


def _geometry():
    """A 16x16 grid zero-filled to 32: 5 mm in-plane, 10 mm thick, 9x9 analysed."""
    return MRSIGeometry(
        center=np.zeros(3), row_dir=np.array([1.0, 0, 0]), col_dir=np.array([0, 1.0, 0]),
        normal=np.array([0, 0, 1.0]), fov=(160.0, 160.0), slice_thickness=10.0,
        matrix=(16, 16), zerofill=32, press_center=np.zeros(3),
        press_size=np.array([45.0, 45.0, 10.0]), psd="test", revision=30.0)


def _volume(fill, shape=(64, 64, 64)):
    affine = np.eye(4)
    affine[:3, 3] = -np.array(shape) / 2.0
    vol = Volume(data=np.zeros(shape, dtype=np.int32), affine=affine)
    fill(vol)
    return vol

GM, WM = 3, 2


def _brain():
    """Left half (x < 0) grey matter, right half white matter, 1 mm, centered."""
    def fill(v):
        v.data[: v.data.shape[0] // 2] = GM
        v.data[v.data.shape[0] // 2:] = WM
    return _volume(fill)


def _roi(shape=(40, 40, 20), spacing=(2.0, 2.0, 3.0), rot=None):
    """An empty ROI grid (coarser, optionally rotated) centered on the origin."""
    m = np.diag(spacing).astype(float)
    if rot is not None:
        m = rot @ m
    aff = np.eye(4)
    aff[:3, :3] = m
    aff[:3, 3] = -m @ (np.array(shape) - 1) / 2.0
    return Volume(data=np.zeros(shape, np.uint8), affine=aff)


def _paint_ball(roi, center_world, radius, value):
    idx = np.indices(roi.data.shape).reshape(3, -1).T
    pts = idx @ roi.affine[:3, :3].T + roi.affine[:3, 3]
    hit = np.linalg.norm(pts - np.asarray(center_world), axis=1) <= radius
    roi.data[tuple(idx[hit].T)] = value
    return roi


def test_override_keeps_the_partition_and_takes_only_painted_voxels():
    labels = _brain()
    roi = _paint_ball(_roi(), (-6.0, 0.0, 0.0), 8.0, 3)      # enhancing, in GM
    _paint_ball(roi, (6.0, 0.0, 0.0), 5.0, 2)                 # edema, in WM
    out, n = T.apply_tumor_roi(labels, roi)
    assert n > 0
    assert labels.data.max() == GM                             # input untouched
    sets = default_label_sets()
    s = sample_labels(out, _geometry())
    tissue = sum(fractions(s, sets[t]) for t in ("gm", "wm", "tumor"))
    assert np.allclose(tissue, 1.0)                            # still partitions
    assert np.allclose(fractions(s, sets["tumor"]),
                       fractions(s, sets["tumor_enh"]) + fractions(s, sets["tumor_edema"]))
    # GM lost exactly the voxels that became tumor
    before = (labels.data == GM).sum()
    after = (out.data == GM).sum()
    assert before - after == ((out.data >= 90001) & (labels.data == GM)).sum() > 0
    assert ((out.data != labels.data) == (out.data >= 90001)).all()


def test_override_lands_at_the_right_world_position_in_an_oblique_grid():
    c, s_ = np.cos(np.radians(30)), np.sin(np.radians(30))
    rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    labels = _brain()
    roi = _paint_ball(_roi(rot=rot), (-10.0, 5.0, 2.0), 4.0, 1)
    out, _ = T.apply_tumor_roi(labels, roi)
    hit = np.argwhere(out.data == T.TUMOR_LABELS["tumor_nec"])
    world = hit @ labels.affine[:3, :3].T + labels.affine[:3, 3]
    assert np.allclose(world.mean(0), (-10.0, 5.0, 2.0), atol=0.6)
    assert np.linalg.norm(world - (-10.0, 5.0, 2.0), axis=1).max() < 4.0 + 2.5


def test_write_read_remove_and_projection_writes_and_cleans_tumor_files(tmp_path):
    labels = _brain()
    roi = _paint_ball(_roi(), (0.0, 0.0, 0.0), 6.0, 3)
    T.write_roi(tmp_path, "study", roi, water={"tumor_enh": 0.85})
    got = T.read_roi(tmp_path, "study_8")                      # series id -> base id
    assert got is not None and np.array_equal(got.mask.data, roi.data)
    assert got.water["tumor_enh"] == 0.85 and got.water["tumor_nec"] == 0.90
    assert got.meta["mask_values"]["3"] == "tumor_enh"
    eff, applied = T.effective_labels(labels, tmp_path, "study_8")
    assert applied is not None
    written = project_study(eff, _geometry(), tmp_path, "study_8")
    assert {"tumor", "tumor_enh"} <= set(written) and "tumor_nec" not in written
    # erase the ROI: re-projection removes the stale tumor files
    T.write_roi(tmp_path, "study", Volume(data=np.zeros_like(roi.data), affine=roi.affine))
    assert T.find_roi(tmp_path, "study") is None
    eff, applied = T.effective_labels(labels, tmp_path, "study_8")
    assert applied is None
    written = project_study(eff, _geometry(), tmp_path, "study_8")
    assert not any(t.startswith("tumor") for t in written)
    assert not list(tmp_path.glob("study_8_percentages_tumor*"))


def test_no_roi_projection_is_unchanged(tmp_path):
    labels = _brain()
    eff, roi = T.effective_labels(labels, tmp_path, "study")
    assert roi is None and eff is labels
    written = project_study(eff, _geometry(), tmp_path, "study")
    assert not any(t.startswith("tumor") for t in written)


def test_import_maps_brats_values_and_resamples(tmp_path):
    import nibabel as nib

    src = _roi(shape=(20, 20, 10), spacing=(4.0, 4.0, 6.0))
    data = np.zeros(src.data.shape, np.int16)
    data[8:12, 8:12, 4:6] = 4          # BraTS 2017-22 enhancing
    data[2:4, 2:4, 2:3] = 2            # edema
    data[15, 15, 8] = 7                # unmapped: dropped
    nib.save(nib.Nifti1Image(data, src.affine), str(tmp_path / "m.nii.gz"))
    assert T.mask_values_in(tmp_path / "m.nii.gz") == [2, 4, 7]
    target = _roi()
    out = T.import_mask(tmp_path / "m.nii.gz", target, {k: v for k, v in T.BRATS_MAPPING.items()})
    assert out.data.shape == target.data.shape
    assert set(np.unique(out.data)) == {0, 2, 3}
    same = T.import_mask(tmp_path / "m.nii.gz", src, {4: "tumor_enh"})
    assert (same.data == 3).sum() == 32 and (same.data == 2).sum() == 0


def test_water_scaling_with_tumor_and_without():
    from mrsi_pipeline.quant.relaxation import water_scaling

    base = water_scaling({"gm": 0.5, "wm": 0.4, "csf": 0.1}, 30, 2000)
    again = water_scaling({"gm": 0.5, "wm": 0.4, "csf": 0.1, "tumor_enh": 0.0}, 30, 2000,
                          tumor_water={"tumor_enh": 0.99})
    assert again == base                                       # no tumor -> identical
    t = water_scaling({"gm": 0.25, "wm": 0.2, "csf": 0.05, "tumor_edema": 0.5}, 30, 2000)
    assert t.fractions["tumor_edema"] == pytest.approx(0.5)
    as_wm = water_scaling({"gm": 0.25, "wm": 0.7, "csf": 0.05}, 30, 2000)
    assert t.wconc > as_wm.wconc                               # edema 0.80 > WM 0.65
    t2 = water_scaling({"gm": 0.25, "wm": 0.2, "csf": 0.05, "tumor_edema": 0.5}, 30, 2000,
                       tumor_water={"tumor_edema": 0.65})
    assert t2.wconc < t.wconc


def test_scaling_fractions_pass_tumor_through():
    from mrsi_pipeline.svs.compose import scaling_fractions

    f = scaling_fractions({"gm": 0.3, "wm": 0.3, "csf": 0.1, "tumor_nec": 0.3,
                           "csf_ventricular": 0.1})
    assert f["tumor_nec"] == 0.3 and "tumor_enh" not in f


def test_anchor_skips_tumor_regions():
    import pandas as pd

    from mrsi_pipeline.quant.anchor import TUMOR_NO_ANCHOR, Anchor, estimate

    frame = pd.DataFrame([
        {"structure": s, "metabolite": m, "ratio_af": r, "gm_frac": 0.5, "wm_frac": 0.4}
        for s in ("acc", "tumor_enh") for m, r in (("Cre+PCr", 1.0), ("NAA", 1.5))])
    anchor = Anchor(label="mean", tcr_af=6.0, tcr_mM=7.0)
    est = estimate(frame, 30.0, {}, anchor)
    acc = est[est.structure == "acc"]
    tum = est[est.structure == "tumor_enh"]
    assert acc[acc.metabolite == "NAA"].conc_mM_est.notna().all()
    assert tum.conc_mM_est.isna().all() and (tum.anchor == TUMOR_NO_ANCHOR).all()


# --- drawing logic -------------------------------------------------------

def test_slice_mapper_is_radiological_and_inverts():
    # A LPS-like DICOM grid: i -> -x (to the left), j -> -y (posterior), k -> +z.
    aff = np.diag([-1.0, -1.0, 2.0, 1.0])
    m = SliceMapper(aff, (10, 12, 5))
    ax = m.axes("axial")
    assert (ax.slice_axis, ax.h_axis, ax.v_axis) == (2, 0, 1)
    data = np.zeros((10, 12, 5))
    data[0, 0, 3] = 1      # world x = 0 (most right), y = 0 (most anterior)
    img = m.get_slice(data, "axial", 3)
    assert img.shape == (12, 10)
    r, c = np.argwhere(img == 1)[0]
    assert c == 0 and r == 11            # subject's right on screen left; anterior up
    assert tuple(int(a[0]) for a in m.voxels("axial", 3, [r], [c])) == (0, 0, 3)
    sag = m.get_slice(data, "sagittal", 0)
    assert sag.shape == (5, 12)
    assert m.pixel_mm("sagittal") == (1.0, 2.0)


def test_brush_polygon_erase_undo_and_strokes():
    ed = MaskEditor(np.zeros((20, 20, 3), np.uint8))
    m = SliceMapper(np.eye(4), (20, 20, 3))
    rows, cols = disc_pixels((10, 10), 2.0, (1.0, 1.0), (20, 20))
    assert len(rows) == 13                                        # radius-2 disc
    ed.begin_stroke()
    ed.paint(m.voxels("axial", 1, rows, cols), 3)
    rows2, cols2 = disc_pixels((10, 12), 2.0, (1.0, 1.0), (20, 20))
    ed.paint(m.voxels("axial", 1, rows2, cols2), 3)
    ed.end_stroke()
    n_stroke = (ed.mask == 3).sum()
    pr, pc = polygon_pixels([(2, 2), (6, 2), (6, 6), (2, 6)], (20, 20))
    ed.paint(m.voxels("axial", 1, pr, pc), 1)
    assert (ed.mask == 1).sum() == len(pr) > 0
    ed.erase(m.voxels("axial", 1, rows, cols), value=1)           # wrong class: no-op
    assert (ed.mask == 3).sum() == n_stroke
    assert ed.clear(3) == n_stroke
    assert ed.undo() and (ed.mask == 3).sum() == n_stroke         # clear undone
    assert ed.undo() and (ed.mask == 1).sum() == 0                # polygon undone
    assert ed.undo() and not ed.mask.any()                        # whole stroke, one step
    assert not ed.undo()


def test_editor_dialog_draws_saves_and_erases(qtbot, tmp_path):
    from mrsi_pipeline.ui.roi_editor import RoiEditor

    ref = _roi()
    ref = Volume(data=np.random.default_rng(0).random(ref.data.shape) * 100, affine=ref.affine)
    saved = []
    dlg = RoiEditor(ref, out_root=tmp_path, scan_id="study", labels=_brain(),
                    geometries=[_geometry()], on_saved=lambda: saved.append(1))
    qtbot.addWidget(dlg)
    dlg.class_combo.setCurrentIndex(1)                            # necrotic
    assert dlg.paint_at(20, 20) > 0
    dlg.water_spins["tumor_nec"].setValue(0.88)
    assert dlg.save() and saved
    roi = T.read_roi(tmp_path, "study")
    assert set(np.unique(roi.mask.data)) == {0, 1} and roi.water["tumor_nec"] == 0.88
    assert roi.meta["drawn_on"]["description"] == "T1 (default)"
    for view in ("coronal", "sagittal"):
        dlg.view_combo.setCurrentIndex(dlg.view_combo.findData(view))
    dlg.class_combo.setCurrentIndex(1)
    dlg._clear_class()
    assert dlg.save()
    assert T.find_roi(tmp_path, "study") is None                  # empty -> removed
