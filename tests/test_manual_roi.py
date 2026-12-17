"""Hand-drawn manual ROIs: override, storage, projection, water, anchor, editor."""
from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.imaging.dicom import Volume
from mrsi_pipeline.segmentation import manual_roi as M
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


def _sets(roi=None):
    sets = default_label_sets()
    if roi is not None:
        sets.update(roi.label_sets())
    return sets


def test_override_keeps_the_partition_and_takes_only_painted_voxels():
    labels = _brain()
    roi = _paint_ball(_roi(), (-6.0, 0.0, 0.0), 8.0, 1)      # ROI 1, mostly in GM
    _paint_ball(roi, (6.0, 0.0, 0.0), 5.0, 2)                 # ROI 2, in WM
    out, n = M.apply_roi(labels, roi)
    assert n > 0
    assert labels.data.max() == GM                             # input untouched
    sets = default_label_sets()
    s = sample_labels(out, _geometry())
    rois = fractions(s, {90001, 90002})
    tissue = fractions(s, sets["gm"]) + fractions(s, sets["wm"]) + rois
    assert np.allclose(tissue, 1.0)                            # still partitions
    before, after = (labels.data == GM).sum(), (out.data == GM).sum()
    assert before - after == ((out.data >= 90001) & (labels.data == GM)).sum() > 0
    assert ((out.data != labels.data) == (out.data >= 90001)).all()
    only2, _ = M.apply_roi(labels, roi, slots=[2])
    assert (only2.data == 90001).sum() == 0 and (only2.data == 90002).sum() > 0


def test_override_lands_at_the_right_world_position_in_an_oblique_grid():
    c, s_ = np.cos(np.radians(30)), np.sin(np.radians(30))
    rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    labels = _brain()
    roi = _paint_ball(_roi(rot=rot), (-10.0, 5.0, 2.0), 4.0, 1)
    out, _ = M.apply_roi(labels, roi)
    hit = np.argwhere(out.data == 90001)
    world = hit @ labels.affine[:3, :3].T + labels.affine[:3, 3]
    assert np.allclose(world.mean(0), (-10.0, 5.0, 2.0), atol=0.6)
    assert np.linalg.norm(world - (-10.0, 5.0, 2.0), axis=1).max() < 4.0 + 2.5


def test_names_tokens_storage_and_validation(tmp_path):
    roi = _paint_ball(_roi(), (0.0, 0.0, 0.0), 6.0, 1)
    _paint_ball(roi, (12.0, 0.0, 0.0), 3.0, 3)
    M.write_roi(tmp_path, "study", roi, names={1: "lesion", 3: "edema"}, water={3: 0.8})
    got = M.read_roi(tmp_path, "study_8")                      # series id -> base id
    assert got is not None and np.array_equal(got.mask.data, roi.data)
    assert got.tokens() == {1: "roi_lesion", 3: "roi_edema"}   # slot 2 empty: no token
    assert got.water == {1: 0.0, 2: 0.0, 3: 0.8}               # unset by default
    assert got.water_by_token() == {"roi_edema": 0.8}
    assert got.meta["names"]["1"] == "lesion"
    assert M.clean_name(" Left Lesion! ") == "left_lesion"
    with pytest.raises(ValueError):
        M.write_roi(tmp_path, "study", roi, names={1: "same", 3: "same"})
    with pytest.raises(ValueError):
        M.write_roi(tmp_path, "study", roi, names={1: "Bad Name"})


def test_projection_writes_named_regions_and_cleans_stale_ones(tmp_path):
    labels = _brain()
    roi = _paint_ball(_roi(), (0.0, 0.0, 0.0), 6.0, 1)
    M.write_roi(tmp_path, "study", roi, names={1: "lesion"})
    eff, r = M.effective_labels(labels, tmp_path, "study_8")
    written = project_study(eff, _geometry(), tmp_path, "study_8", label_sets=_sets(r))
    assert "roi_lesion" in written
    # renamed: the old region file goes, the new one appears
    M.write_roi(tmp_path, "study", roi, names={1: "core"})
    eff, r = M.effective_labels(labels, tmp_path, "study_8")
    written = project_study(eff, _geometry(), tmp_path, "study_8", label_sets=_sets(r))
    assert "roi_core" in written
    assert not (tmp_path / "study_8_percentages_roi_lesion.txt").exists()
    # erased: no ROI files remain after re-projection
    M.write_roi(tmp_path, "study", Volume(data=np.zeros_like(roi.data), affine=roi.affine))
    assert M.find_roi(tmp_path, "study") is None
    eff, r = M.effective_labels(labels, tmp_path, "study_8")
    assert r is None and eff is labels
    written = project_study(eff, _geometry(), tmp_path, "study_8", label_sets=_sets(r))
    assert not list(tmp_path.glob("study_8_percentages_roi_*"))


def test_roi_found_for_two_acquisitions_of_one_series(tmp_path):
    # <base>_<series>_<n> (two MRSI of series 8); the base itself ends in digits
    labels = _brain()
    roi = _paint_ball(_roi(), (0.0, 0.0, 0.0), 6.0, 1)
    M.write_roi(tmp_path, "troy_9_18_26", roi, names={1: "lesion"})
    assert M.find_roi(tmp_path, "troy_9_18_26_8_1") == tmp_path / "troy_9_18_26_seg" / M.ROI_FILE
    for sid in ("troy_9_18_26_8_1", "troy_9_18_26_8_2", "troy_9_18_26_8"):
        eff, r = M.effective_labels(labels, tmp_path, sid)
        assert r is not None
        written = project_study(eff, _geometry(), tmp_path, sid, label_sets=_sets(r))
        assert "roi_lesion" in written


def test_water_labels_apply_only_slots_with_water():
    labels = _brain()
    roi = _paint_ball(_roi(), (-6.0, 0.0, 0.0), 5.0, 1)
    _paint_ball(roi, (6.0, 0.0, 0.0), 5.0, 2)
    r = M.ManualROI(mask=roi, meta={"water_density": {"2": 0.8}})
    w = M.water_labels(labels, r)
    assert (w.data == 90001).sum() == 0 and (w.data == 90002).sum() > 0
    unset = M.ManualROI(mask=roi, meta={})
    assert M.water_labels(labels, unset) is labels


def test_import_maps_values_to_slots_and_resamples(tmp_path):
    import nibabel as nib

    src = _roi(shape=(20, 20, 10), spacing=(4.0, 4.0, 6.0))
    data = np.zeros(src.data.shape, np.int16)
    data[8:12, 8:12, 4:6] = 4          # BraTS 2017-22 enhancing -> slot 3
    data[2:4, 2:4, 2:3] = 2
    data[15, 15, 8] = 7                # unmapped: dropped
    nib.save(nib.Nifti1Image(data, src.affine), str(tmp_path / "m.nii.gz"))
    assert M.mask_values_in(tmp_path / "m.nii.gz") == [2, 4, 7]
    out = M.import_mask(tmp_path / "m.nii.gz", _roi(), dict(M.BRATS_SLOTS))
    assert set(np.unique(out.data)) == {0, 2, 3}
    same = M.import_mask(tmp_path / "m.nii.gz", src, {4: 1})
    assert (same.data == 1).sum() == 32 and (same.data == 2).sum() == 0


def test_water_scaling_with_roi_water_and_without():
    from mrsi_pipeline.quant.relaxation import water_scaling

    base = water_scaling({"gm": 0.5, "wm": 0.4, "csf": 0.1}, 30, 2000)
    again = water_scaling({"gm": 0.5, "wm": 0.4, "csf": 0.1, "roi_x": 0.0}, 30, 2000,
                          roi_water={"roi_x": 0.9})
    assert again == base                                       # not in the box -> identical
    t = water_scaling({"gm": 0.25, "wm": 0.2, "csf": 0.05, "roi_e": 0.5}, 30, 2000,
                      roi_water={"roi_e": 0.80})
    as_wm = water_scaling({"gm": 0.25, "wm": 0.7, "csf": 0.05}, 30, 2000)
    assert t.fractions["roi_e"] == pytest.approx(0.5) and t.wconc > as_wm.wconc


def test_scaling_fractions_pass_roi_with_water_through():
    from mrsi_pipeline.svs.compose import named_total, scaling_fractions

    comp = {"gm": 0.3, "wm": 0.3, "csf": 0.1, "roi_a": 0.3, "csf_ventricular": 0.1}
    assert scaling_fractions(comp, {"roi_a": 0.8})["roi_a"] == 0.3
    assert "roi_a" not in scaling_fractions(comp)
    assert named_total(comp) == pytest.approx(0.3)


def test_anchor_skips_roi_regions():
    import pandas as pd

    from mrsi_pipeline.quant.anchor import ROI_NO_ANCHOR, Anchor, estimate

    frame = pd.DataFrame([
        {"structure": s, "metabolite": m, "ratio_af": r, "gm_frac": 0.5, "wm_frac": 0.4}
        for s in ("acc", "roi_lesion") for m, r in (("Cre+PCr", 1.0), ("NAA", 1.5))])
    est = estimate(frame, 30.0, {}, Anchor(label="mean", tcr_af=6.0, tcr_mM=7.0))
    acc, roi = est[est.structure == "acc"], est[est.structure == "roi_lesion"]
    assert acc[acc.metabolite == "NAA"].conc_mM_est.notna().all()
    assert roi.conc_mM_est.isna().all() and (roi.anchor == ROI_NO_ANCHOR).all()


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


def test_box_slice_range_and_stepping(qtbot, tmp_path):
    from mrsi_pipeline.ui.roi_editor import RoiEditor, box_slice_range

    ref = _roi(shape=(64, 64, 64), spacing=(1.0, 1.0, 1.0))
    ref = Volume(data=np.random.default_rng(0).random(ref.data.shape) * 100, affine=ref.affine)
    from mrsi_pipeline.segmentation.roi_draw import SliceMapper as SM

    g = _geometry()                                   # 10 mm slab centered on z = 0
    rng = box_slice_range(SM(ref.affine, ref.data.shape), "axial", g)
    assert rng is not None and rng[1] - rng[0] + 1 == 10
    dlg = RoiEditor(ref, out_root=tmp_path, scan_id="study", geometries=[("series 8", g)])
    qtbot.addWidget(dlg)
    dlg.go_to_box()
    assert dlg.box_readout() == "MRSI box slice 1 / 10"
    dlg.step(1)
    assert dlg.box_readout() == "MRSI box slice 2 / 10"
    dlg.next_btn.click()
    assert dlg.box_readout() == "MRSI box slice 3 / 10"
    dlg.prev_btn.click()
    dlg.set_slice(rng[0] - 1)
    assert dlg.box_readout().startswith("outside the MRSI box")
    dlg.editor.dirty = False


def test_editor_dialog_draws_names_saves_and_erases(qtbot, tmp_path):
    from mrsi_pipeline.ui.roi_editor import RoiEditor

    ref = _roi()
    ref = Volume(data=np.random.default_rng(0).random(ref.data.shape) * 100, affine=ref.affine)
    saved = []
    dlg = RoiEditor(ref, out_root=tmp_path, scan_id="study", labels=_brain(),
                    geometries=[_geometry()], on_saved=lambda: saved.append(1))
    qtbot.addWidget(dlg)
    assert all(sp.value() == 0 and sp.text() == "unset" for sp in dlg.water_spins.values())
    dlg.select_slot(2)
    assert dlg.paint_at(20, 20) > 0
    dlg.name_edits[2].setText("Left Lesion")
    assert dlg.save() and saved
    roi = M.read_roi(tmp_path, "study")
    assert set(np.unique(roi.mask.data)) == {0, 2}
    assert roi.tokens() == {2: "roi_left_lesion"} and roi.water_by_token() == {}
    assert dlg.name_edits[2].text() == "left_lesion"
    assert roi.meta["drawn_on"]["description"] == "T1 (default)"
    for view in ("coronal", "sagittal"):
        dlg.view_combo.setCurrentIndex(dlg.view_combo.findData(view))
    dlg._clear_slot()
    assert dlg.save()
    assert M.find_roi(tmp_path, "study") is None                  # empty -> removed
