"""Projecting a label volume onto the MRSI grid.

The real acceptance test — reproducing the other site's files exactly from their
own ``aparc+aseg`` — cannot run until that volume exists here. These pin the
parts that do not need it: the sampling lattice, the obliquity handling, the
mask_value ordering, and the token relations that were *measured* on the
received files (``subcort`` = its five parts, ``gm`` contains both ``subcort``
and ``ins``).
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.imaging.dicom import Volume
from mrsi_pipeline.imaging.pfile import MRSIGeometry
from mrsi_pipeline.segmentation.project import (
    default_label_sets,
    fractions,
    lattice_offsets,
    sample_labels,
    write_percentages,
)


def _geometry(normal=(0.0, 0.0, 1.0), row=(1.0, 0.0, 0.0), col=(0.0, 1.0, 0.0)):
    """A 16x16 grid zero-filled to 32: 5 mm in-plane, 10 mm thick, 9x9 analysed."""
    return MRSIGeometry(
        center=np.zeros(3),
        row_dir=np.array(row, float),
        col_dir=np.array(col, float),
        normal=np.array(normal, float),
        fov=(160.0, 160.0),
        slice_thickness=10.0,
        matrix=(16, 16),
        zerofill=32,
        press_center=np.zeros(3),
        press_size=np.array([45.0, 45.0, 10.0]),
        psd="test",
        revision=30.0,
    )


def _volume(fill, shape=(64, 64, 64), spacing=1.0):
    """A label volume centred on RAS (0,0,0) at ``spacing`` mm."""
    data = np.zeros(shape, dtype=np.int32)
    affine = np.eye(4)
    affine[:3, :3] *= spacing
    affine[:3, 3] = -np.array(shape) * spacing / 2.0
    vol = Volume(data=data, affine=affine)
    fill(vol)
    return vol


def test_lattice_is_cell_centred_and_exactly_250_samples():
    """5 mm in 5 steps must land on -2..+2, not on the box edges."""
    assert np.allclose(lattice_offsets(5.0, 5), [-2.0, -1.0, 0.0, 1.0, 2.0])
    assert np.allclose(lattice_offsets(10.0, 10)[[0, -1]], [-4.5, 4.5])

    geom = _geometry()
    sampled = sample_labels(_volume(lambda v: None), geom)
    # 9x9 analysed sub-voxels, each 5 x 5 x 10 mm sampled at 1 mm.
    assert sampled.shape == (81, 250), sampled.shape
    # 250 samples is what makes every received value a multiple of 1/250.
    assert 1.0 / sampled.shape[1] == pytest.approx(0.004)


def test_uniform_and_half_volumes_give_exact_fractions():
    geom = _geometry()

    everywhere = _volume(lambda v: v.data.__setitem__(Ellipsis, 12))
    assert np.allclose(fractions(sample_labels(everywhere, geom), [12]), 1.0)
    assert np.allclose(fractions(sample_labels(everywhere, geom), [11]), 0.0)

    # Half-space starting on a sub-voxel BOUNDARY (RAS x >= 2.5). Sub-voxel
    # centres sit at multiples of 5 with samples at centre + (-2..+2), so every
    # column is wholly in or wholly out — no column straddles the cut.
    def half(v):
        v.data[v.data.shape[0] // 2 + 3:, :, :] = 12   # RAS x >= 3 covers >= 2.5
    got = fractions(sample_labels(_volume(half), geom), [12]).reshape(9, 9)
    # Columns 0-4 are at RAS x = -20..0, columns 5-8 at +5..+20.
    assert np.allclose(got[:, :5], 0.0)
    assert np.allclose(got[:, 5:], 1.0)


def test_mask_value_order_is_columns_inner_loop():
    """Row i of the output must be mask_value i+1, matching GridSpec."""
    geom = _geometry()

    # Cover exactly one column's five sample planes: the column centred at
    # RAS x = +5 samples x = 3, 4, 5, 6, 7. Labelling [3, 7] fills it and leaves
    # its neighbours (samples -2..2 and 8..12) untouched.
    def stripe(v):
        i0 = v.data.shape[0] // 2 + 3
        v.data[i0:i0 + 5, :, :] = 12
    got = fractions(sample_labels(_volume(stripe), geom), [12])

    hit = np.flatnonzero(got > 0.99)
    cols = hit % 9  # columns are the inner loop
    assert set(cols.tolist()) == {5}, cols  # one column, every row
    assert len(hit) == 9, hit


def test_a_boundary_landing_on_a_sample_counts_as_inside():
    """Nearest-neighbour, so a label edge exactly on a sample plane is included.

    ⚠️ This is a convention, not a fact about anatomy, and it is where a
    disagreement with the other site would show up first: an edge sub-voxel
    could differ from theirs by 1/250 without anything else being wrong.
    """
    geom = _geometry()

    def from_origin(v):
        v.data[v.data.shape[0] // 2:, :, :] = 12   # RAS x >= 0, a SAMPLE plane
    got = fractions(sample_labels(_volume(from_origin), geom), [12]).reshape(9, 9)
    # The centre column samples -2,-1,0,1,2; three of those are >= 0.
    assert np.allclose(got[:, 4], 3 / 5)
    assert np.allclose(got[:, :4], 0.0) and np.allclose(got[:, 5:], 1.0)


def test_obliquity_is_handled_in_the_mrsi_frame():
    """A tilted slab must still sample its own box, not an axis-aligned one."""
    tilt = np.array([0.0, np.sin(np.deg2rad(30)), np.cos(np.deg2rad(30))])
    col = np.array([0.0, np.cos(np.deg2rad(30)), -np.sin(np.deg2rad(30))])
    geom = _geometry(normal=tuple(tilt), col=tuple(col))

    everywhere = _volume(lambda v: v.data.__setitem__(Ellipsis, 12))
    got = fractions(sample_labels(everywhere, geom), [12])
    # Inside a uniformly labelled volume the answer is 1.0 whatever the angle;
    # a projection that ignored obliquity would sample outside and fall short.
    assert np.allclose(got, 1.0)


def test_token_relations_measured_on_the_received_files():
    """subcort = its five parts; gm contains subcort and ins. Both exact."""
    sets = default_label_sets()
    five = frozenset().union(*(sets[t] for t in ("put", "caud", "pal", "thal", "nacc")))
    assert sets["subcort"] == five
    assert not (sets["subcort"] & sets["ins"]), "insula is excluded from subcort"
    assert sets["subcort"] <= sets["gm"]
    assert sets["ins"] <= sets["gm"]
    assert not (sets["gm"] & sets["wm"]), "gm and wm must partition tissue"


def test_written_file_round_trips_through_the_reader(tmp_path):
    from mrsi_pipeline.io.segmentation_txt import parse_segmentation_txt

    values = np.linspace(0, 1, 81)
    path = write_percentages(tmp_path / "scan_percentages_put.txt", values)
    back = parse_segmentation_txt(path)
    assert len(back) == 81
    assert np.allclose(back.to_numpy(), values, atol=5e-7)


# --- the cortical / medial-temporal vocabulary ---------------------------


def test_new_tokens_do_not_disturb_gm_or_subcort():
    """They are reporting tokens layered over gm, exactly as `ins` is.

    ⚠️ The invariants that must survive: `subcort` is the five basal-ganglia
    labels and nothing else, and `gm` is unchanged because these labels were
    always inside it. Break either and every previously published number moves.
    """
    from mrsi_pipeline.segmentation.project import (
        OTHER_GREY, SUBCORTICAL, default_label_sets)

    sets = default_label_sets()
    five = frozenset().union(*(frozenset(ids) for ids in SUBCORTICAL.values()))
    assert sets["subcort"] == five

    for token in ("hippo", "amyg", "acc", "pcc",
                  "rmidfront", "cmidfront", "supfront"):
        assert sets[token], f"{token} has no labels"
        assert sets[token] <= sets["gm"], f"{token} must be inside gm"
        assert not (sets[token] & sets["subcort"]), f"{token} leaked into subcort"
        assert not (sets[token] & sets["wm"]), f"{token} overlaps white matter"

    # hippocampus and amygdala were already in gm via OTHER_GREY
    assert sets["hippo"] <= OTHER_GREY and sets["amyg"] <= OTHER_GREY


def test_named_structures_are_disjoint():
    """They are summed into `named_total`, so overlap would double-count."""
    from mrsi_pipeline.segmentation.project import default_label_sets
    from mrsi_pipeline.svs.compose import NAMED_STRUCTURES

    sets = default_label_sets()
    seen: dict[int, str] = {}
    for token in NAMED_STRUCTURES:
        for label in sets[token]:
            assert label not in seen, \
                f"label {label} is in both {seen[label]} and {token}"
            seen[label] = token


def test_no_dlpfc_token():
    """DLPFC is a functional region, not a parcel — the constituents are here.

    RH's call: use the DKT labels and build the composite downstream. A token
    named `dlpfc` would print a local convention in the same column, and with
    the same authority, as a real anatomical label.
    """
    from mrsi_pipeline.segmentation.project import default_label_sets

    sets = default_label_sets()
    assert "dlpfc" not in sets
    assert {"rmidfront", "cmidfront", "supfront"} <= set(sets)


def test_a_voxel_outside_the_vocabulary_says_so():
    """The failure mode is a CONFIDENT answer, not a blank one."""
    from mrsi_pipeline.svs.compose import coverage_note, named_total

    # testcsi30 svs22 as it read BEFORE hippocampus was a token: a sliver of
    # thalamus overlap, reported like a target structure.
    stranded = {"thal": 0.0151, "gm": 0.6369, "wm": 0.2434, "csf": 0.0912}
    assert named_total(stranded) < 0.05
    note = coverage_note(stranded)
    assert "no named structure covers this voxel" in note
    assert "thal" in note and "1.5%" in note

    # and once hippocampus is in the vocabulary, it is covered and stays quiet
    resolved = dict(stranded, hippo=0.40)
    assert coverage_note(resolved) == ""


def test_a_structure_absent_from_the_slab_gets_no_file(tmp_path, monkeypatch):
    """No file, rather than an all-zero one that reads as a gated-out ROI.

    ⚠️ The distinction that matters: `nacc` reporting "0/3 passed" means real
    tissue failed the gates. An all-zero cortical file on a subcortical grid
    would look identical downstream while meaning something else entirely —
    the slab never covered it.
    """
    import numpy as np

    from mrsi_pipeline.segmentation import project as proj

    monkeypatch.setattr(proj, "sample_labels",
                        lambda labels, geom, sample_mm=1.0:
                        np.full((4, 250), 11, dtype=np.int32))   # all caudate
    written = proj.project_study(object(), object(), tmp_path, "s",
                                 label_sets={"caud": frozenset({11}),
                                             "acc": frozenset({1002})})
    assert "caud" in written
    assert "acc" not in written, "an absent structure must not be written"
    assert not (tmp_path / "s_percentages_acc.txt").exists()


def test_naming_an_absent_token_still_writes_it(tmp_path, monkeypatch):
    """Asked for by name, the empty file answers a question that was put."""
    import numpy as np

    from mrsi_pipeline.segmentation import project as proj

    monkeypatch.setattr(proj, "sample_labels",
                        lambda labels, geom, sample_mm=1.0:
                        np.full((4, 250), 11, dtype=np.int32))
    written = proj.project_study(object(), object(), tmp_path, "s",
                                 tokens=["acc"],
                                 label_sets={"caud": frozenset({11}),
                                             "acc": frozenset({1002})})
    assert "acc" in written and (tmp_path / "s_percentages_acc.txt").exists()
