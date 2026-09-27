"""GM / WM / CSF composition of each weighted regional fit (regional_results.csv).

The columns are weighted exactly as the spectra were combined, so they describe
the fitted spectrum; CSF is a reserved projection token (never a region).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mrsi_pipeline.lcmodel.regional import RegionCombination, region_tissue, summary_frame


def _series(values):
    return pd.Series(values, index=range(1, len(values) + 1), dtype=float)


TISSUE = {"gm": _series([0.8, 0.6, 0.2, 0.0]),
          "wm": _series([0.1, 0.3, 0.7, 0.9]),
          "csf": _series([0.1, 0.1, 0.1, 0.1])}


def _combo(region="acc", mvs=(1, 2, 3), w=(0.5, 0.25, 0.25)):
    return RegionCombination(region=region, fid=np.zeros(4, complex), mask_values=list(mvs),
                             weights=list(w), excluded={}, misalignment=0.0)


def test_weighted_exactly_as_the_spectra_are_combined():
    out = region_tissue(_combo(), TISSUE)
    assert out["gm_frac"] == pytest.approx((0.5 * 0.8 + 0.25 * 0.6 + 0.25 * 0.2) / 1.0, abs=1e-3)
    assert out["wm_frac"] == pytest.approx(0.5 * 0.1 + 0.25 * 0.3 + 0.25 * 0.7, abs=1e-3)
    assert out["csf_frac"] == pytest.approx(0.1, abs=1e-3)


def test_missing_csf_file_and_empty_region_give_nan():
    no_csf = {k: v for k, v in TISSUE.items() if k != "csf"}
    out = region_tissue(_combo(), no_csf)
    assert np.isnan(out["csf_frac"]) and not np.isnan(out["gm_frac"])
    empty = region_tissue(_combo(mvs=(), w=()), TISSUE)
    assert all(np.isnan(v) for v in empty.values())


def _tab():
    entry = SimpleNamespace(ratio=0.9, pct_sd=5.0)
    return SimpleNamespace(by_metabolite=lambda: {"Glu": entry}, metabolites=["Glu"],
                           fwhm_ppm=0.03, snr=40.0)


def test_summary_frame_adds_columns_only_when_tissue_is_given():
    combos, results = [_combo()], {"acc": _tab()}
    plain = summary_frame(combos, results)
    assert "gm_frac" not in plain.columns
    withc = summary_frame(combos, results, tissue=TISSUE)
    assert list(withc.columns)[-3:] == ["gm_frac", "wm_frac", "csf_frac"]
    pd.testing.assert_frame_equal(withc[plain.columns], plain)


def test_csf_is_a_reserved_projection_token():
    from mrsi_pipeline.io.config import RESERVED_TOKENS
    from mrsi_pipeline.segmentation.project import (
        CSF_LABELS, SULCAL_CSF_LABEL, default_label_sets)
    assert "csf" in RESERVED_TOKENS
    assert default_label_sets()["csf"] == CSF_LABELS | {SULCAL_CSF_LABEL}
    assert SULCAL_CSF_LABEL not in CSF_LABELS            # sulcal stays distinguishable
    assert {4, 43, 24} <= CSF_LABELS


def test_a_csf_percentages_file_is_not_a_region_but_is_found(tmp_path):
    from mrsi_pipeline.io.config import PipelineConfig, discover_structure_tokens
    for tok in ("acc", "gm", "wm", "csf"):
        (tmp_path / f"s_percentages_{tok}.txt").write_text("mask_value tissue%\n1 0.5\n")
    assert discover_structure_tokens(tmp_path, "s") == ["acc"]
    cfg = PipelineConfig.from_recon(tmp_path, "s", tmp_path / "s_r_subcort.csv", pfile_path=None)
    assert cfg.csf_path == tmp_path / "s_percentages_csf.txt"


def test_segmentation_keeps_the_tissue_fractions(tmp_path):
    from mrsi_pipeline.io.config import PipelineConfig
    from mrsi_pipeline.segmentation.structures import load_segmentation
    for tok, v in (("acc", 0.5), ("gm", 0.6), ("wm", 0.3), ("csf", 0.1)):
        (tmp_path / f"s_percentages_{tok}.txt").write_text(f"mask_value tissue%\n1 {v}\n2 {v}\n")
    cfg = PipelineConfig.from_recon(tmp_path, "s", tmp_path / "s_r_subcort.csv", pfile_path=None)
    seg = load_segmentation(cfg, n_subvoxels=2)
    assert set(seg.tissue) == {"gm", "wm", "csf"}
    assert seg.tissue["csf"].tolist() == [0.1, 0.1]
    assert seg.gm_fraction.iloc[0] == pytest.approx(0.6 / 0.9)


def test_unlabelled_voxels_inside_the_brain_mask_count_as_csf():
    from mrsi_pipeline.imaging.dicom import Volume
    from mrsi_pipeline.segmentation.project import (
        SULCAL_CSF_LABEL, default_label_sets, mark_sulcal_csf)
    lab = np.zeros((4, 4, 4), np.int32); lab[0] = 3; lab[1] = 2       # cortex, WM
    mask = np.zeros_like(lab); mask[:3] = 1                          # brain = slices 0-2
    out, n = mark_sulcal_csf(Volume(lab, np.eye(4)), Volume(mask, np.eye(4)))
    assert n == 16 and (out.data[2] == SULCAL_CSF_LABEL).all() and (out.data[3] == 0).all()
    assert (out.data[:2] == lab[:2]).all()
    sets = default_label_sets()
    assert SULCAL_CSF_LABEL in sets["csf"]
    assert all(SULCAL_CSF_LABEL not in ids for tok, ids in sets.items() if tok != "csf")
    with pytest.raises(ValueError):
        mark_sulcal_csf(Volume(lab, np.eye(4)), Volume(mask[:2], np.eye(4)))


def test_svs_composition_reports_total_and_ventricular_csf():
    """Total CSF (sulcal included) for the water scaling; ventricular for the warning."""
    from mrsi_pipeline.imaging.dicom import Volume
    from mrsi_pipeline.imaging.pfile import MRSIGeometry
    from mrsi_pipeline.segmentation.project import mark_sulcal_csf
    from mrsi_pipeline.svs.compose import ALWAYS_REPORTED, compose
    lab = np.zeros((40, 40, 40), np.int32)
    lab[:, :, :20] = 3            # cortex
    lab[:, :, 20:30] = 0          # sulcal CSF (unlabelled, inside the mask)
    lab[:, :, 30:] = 4            # lateral ventricle
    mask = np.ones_like(lab)
    aff = np.eye(4); aff[:3, 3] = -20
    marked, _ = mark_sulcal_csf(Volume(lab, aff), Volume(mask, aff))
    g = MRSIGeometry(center=np.zeros(3), row_dir=np.array([1.0, 0, 0]),
                     col_dir=np.array([0, 1.0, 0]), normal=np.array([0, 0, 1.0]),
                     fov=(40.0, 40.0), slice_thickness=40.0, matrix=(1, 1), zerofill=1,
                     press_center=np.zeros(3), press_size=np.array([20.0, 20.0, 40.0]),
                     psd="t", revision=0.0)
    c = compose(marked, g)
    assert c["csf"] == pytest.approx(0.5, abs=0.01)             # sulcal 0.25 + ventricle 0.25
    assert c["csf_ventricular"] == pytest.approx(0.25, abs=0.01)
    assert "csf_ventricular" in ALWAYS_REPORTED
    raw = compose(Volume(lab, aff), g)                          # no mask: sulcal invisible
    assert raw["csf"] == pytest.approx(0.25, abs=0.01)
