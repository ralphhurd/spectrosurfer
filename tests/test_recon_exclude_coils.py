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


def test_svs_exclusion_drops_channels_before_the_combine(monkeypatch):
    import mrsi_pipeline.svs.recon as sr
    lay = SimpleNamespace(n_coils=4, pre_averaged=False, spectral_width=5000.0, hzppm=127.8,
                          n_water=2, n_average=4)
    monkeypatch.setattr(sr, "read_svs_layout", lambda p: lay)
    monkeypatch.setattr(sr, "read_coil_frames", lambda p, c, l: np.full((6, 8), c, complex))
    monkeypatch.setattr(sr, "split_frames", lambda f, l: (f[:2], f[2:]))
    seen = {}
    monkeypatch.setattr(sr, "reconstruct", lambda pairs, **kw: seen.setdefault(
        "coils", [int(np.real(w[0, 0])) for w, _ in pairs]))
    sr.reconstruct_pfile("x.7", exclude_coils=[0, 2])
    assert seen["coils"] == [1, 3]
    with pytest.raises(ValueError):
        sr.reconstruct_pfile("x.7", exclude_coils=[0, 1, 2, 3])
