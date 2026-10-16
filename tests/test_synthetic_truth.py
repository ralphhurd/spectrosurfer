"""Label table and GM/WM unmix for the synthetic study."""
from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.synthetic.labels import (CLASSES, CORTICAL_GM, CSF, NON_BRAIN, WM,
                                            class_of, classify)
from mrsi_pipeline.synthetic.truth_model import TissueTruth, remix, unmix


def test_every_fastsurfer_label_is_classed_and_unknown_raises():
    known = [0, 2, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28, 31, 41, 43,
             44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 63, 77, *range(1002, 1036),
             *range(2002, 2036)]
    for lab in known[1:]:
        assert class_of(lab) in CLASSES
    assert class_of(1028) == CORTICAL_GM and class_of(41) == WM and class_of(4) == CSF
    with pytest.raises(KeyError, match="not in the synthetic label table"):
        class_of(999)


def test_unlabelled_voxels_are_sulcal_csf_inside_the_brain_only():
    labels = np.array([[0, 0, 2, 1028]])
    mask = np.array([[True, False, True, True]])
    cls = [CLASSES[i] for i in classify(labels, mask)[0]]
    assert cls == [CSF, NON_BRAIN, WM, CORTICAL_GM]


def _truth(mM, comp):
    ppm = np.linspace(4.3, 0.1, 50)
    return TissueTruth(ppm, dict(mM), np.full(50, comp, float))


def test_unmix_then_remix_returns_the_regions():
    gm = _truth({"NAA": 9.0, "Cre": 5.0, "PCr": 4.0, "Glu": 9.5}, 2.0)
    wm = _truth({"NAA": 8.5, "Cre": 3.8, "PCr": 3.1, "Glu": 6.0}, 3.0)
    acc, wm75 = remix(gm, wm, 0.70), remix(gm, wm, 0.06)
    g2, w2 = unmix(acc, 0.70, wm75, 0.06)
    for n in gm.mM:
        assert g2.mM[n] == pytest.approx(gm.mM[n]) and w2.mM[n] == pytest.approx(wm.mM[n])
    np.testing.assert_allclose(g2.composite, gm.composite)
    np.testing.assert_allclose(remix(g2, w2, 0.70).composite, acc.composite)


def test_unmix_clips_negative_and_refuses_ill_conditioned():
    a, b = _truth({"X": 3.0}, 0), _truth({"X": 0.1}, 0)
    g, w = unmix(a, 0.7, b, 0.06)                     # X would be negative in WM
    assert "X" in w.clipped and w.mM["X"] == 0.0 and g.mM["X"] > 0
    with pytest.raises(ValueError, match="too close"):
        unmix(a, 0.5, b, 0.45)
