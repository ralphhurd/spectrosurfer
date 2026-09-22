"""The high-purity `wm75` region: synthesised from `wm`, gated at >75%."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mrsi_pipeline.analysis.gates import REGION_MIN_PURITY, in_structure, region_min
from mrsi_pipeline.io.config import Gates
from mrsi_pipeline.lcmodel.regional import combine_regions
from mrsi_pipeline.segmentation.structures import Segmentation, load_segmentation


def test_region_min_applies_the_purity_floor():
    g = Gates()  # tissue_threshold default 0.1
    assert region_min("wm75", g) == 0.75
    assert region_min("wm", g) == g.tissue_threshold
    assert region_min("acc", g) == g.tissue_threshold
    # never below the shared threshold
    assert region_min("wm75", Gates(tissue_threshold=0.9)) == 0.9


def test_in_structure_respects_the_region_floor():
    tissue = pd.Series({1: 0.6, 2: 0.8}, name="wm")
    assert in_structure(tissue, Gates()).tolist() == [True, True]          # >10%
    assert in_structure(tissue, Gates(), region="wm75").tolist() == [False, True]  # >75%


def test_load_segmentation_synthesises_wm75_from_wm(tmp_path):
    wm = tmp_path / "s_percentages_wm.txt"
    wm.write_text("mask_value tissue%\n1 0.20\n2 0.80\n3 0.95\n")
    cfg = SimpleNamespace(structure_paths={"wm": wm}, gm_path=None, wm_path=None)

    seg = load_segmentation(cfg)
    assert "wm75" in seg.structures
    pd.testing.assert_series_equal(
        seg.structures["wm75"], seg.structures["wm"], check_names=False)
    assert "wm75" in REGION_MIN_PURITY


def test_load_segmentation_synthesises_wm75_from_wm_path(tmp_path):
    """The recon/pipeline case: ``wm`` is RESERVED, never a discovered region, so
    its fractions come from ``config.wm_path`` — not from ``structure_paths``."""
    acc = tmp_path / "s_percentages_acc.txt"
    acc.write_text("mask_value tissue%\n1 0.10\n2 0.30\n3 0.05\n")
    wm = tmp_path / "s_percentages_wm.txt"
    wm.write_text("mask_value tissue%\n1 0.20\n2 0.80\n3 0.95\n")
    cfg = SimpleNamespace(structure_paths={"acc": acc}, gm_path=None, wm_path=wm)

    seg = load_segmentation(cfg)
    assert "wm" not in seg.structures            # wm is not a region
    assert "wm75" in seg.structures              # but wm75 is, from wm_path
    assert seg.structures["wm75"].tolist() == [0.20, 0.80, 0.95]


def test_combine_regions_gates_wm75_tighter_than_wm():
    frac = pd.Series({1: 0.60, 2: 0.80, 3: 0.95})
    seg = Segmentation(structures={"wm": frac, "wm75": frac.copy()},
                       gm_fraction=None, sources={})
    fids = np.ones((3, 8), dtype=complex)
    combos = {c.region: c for c in
              combine_regions(fids, seg, Gates(), sw=2000.0, hzppm=127.0)}

    assert combos["wm"].mask_values == [1, 2, 3]          # every voxel >10%
    assert combos["wm75"].mask_values == [2, 3]           # only voxels >75%
    assert 1 not in combos["wm75"].mask_values
