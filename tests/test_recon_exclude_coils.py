"""``reconstruct(exclude_coils=...)``: dropped channels never reach the combine,
the result says which were used, and water-QC flags keep real channel numbers."""
from types import SimpleNamespace

import numpy as np
import pytest

import mrsi_pipeline.recon.recon as rr


@pytest.fixture
def fake(monkeypatch):
    seen = {}
    monkeypatch.setattr(rr, "read_layout", lambda p: SimpleNamespace(n_coils=6))
    monkeypatch.setattr(rr, "read_mrsi_geometry", lambda p, z=None: SimpleNamespace())
    monkeypatch.setattr(rr, "iter_coil_kspace",
                        lambda p, lay: ((c, np.full((2, 2, 4), c)) for c in range(6)))

    def combine(source, layout, geometry, **kw):
        seen["coils"] = [c for c, _ in source()]
        # water QC flags POSITIONS in the streamed order
        return SimpleNamespace(water=SimpleNamespace(flagged=[0, 2]), coils_used=None)
    monkeypatch.setattr(rr, "reconstruct_coils", combine)
    return seen


def test_excluded_channels_are_not_streamed_and_flags_map_back(fake):
    res = rr.reconstruct("x.7", exclude_coils=[1, 3])
    assert fake["coils"] == [0, 2, 4, 5]
    assert res.coils_used == [0, 2, 4, 5]
    assert res.water.flagged == [0, 4]            # positions 0, 2 -> channels 0, 4


def test_no_exclusion_is_unchanged(fake):
    res = rr.reconstruct("x.7")
    assert fake["coils"] == list(range(6)) and res.coils_used is None
    assert res.water.flagged == [0, 2]


@pytest.mark.parametrize("bad", [[6], [-1], list(range(6))])
def test_bad_exclusions_are_refused(fake, bad):
    with pytest.raises(ValueError):
        rr.reconstruct("x.7", exclude_coils=bad)
