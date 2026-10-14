"""The %SD calibration experiment's pure parts: arms, windows, estimators, scoring.

LCModel is never called here, as in the other sim tests; the fits are synthetic
with a known spread, so the calibration ratio has a known right answer.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim import calibration as cal

DWELL = 1.0 / 5000.0


def test_lorentzian_adds_its_width():
    fid = np.ones(4096, complex)
    out = cal.lorentzian(fid, 2.0, DWELL)
    t = np.arange(4096) * DWELL
    # A Lorentzian of FWHM LB has 1/e time 1/(pi LB).
    assert out[0] == 1
    assert np.interp(1 / (np.pi * 2.0), t, out.real) == pytest.approx(np.exp(-1), rel=1e-3)


def test_gaussian_adds_its_width():
    fid = np.ones(4096, complex)
    out = cal.gaussian(fid, 4.0, DWELL)
    # Absorption (real part): a one-sided FID's magnitude spectrum carries the
    # dispersive half too, which is wider.
    spec = np.fft.fftshift(np.fft.fft(out, 1 << 16)).real
    freq = np.fft.fftshift(np.fft.fftfreq(1 << 16, DWELL))
    half = freq[spec >= spec.max() / 2]
    assert half.max() - half.min() == pytest.approx(4.0, rel=0.02)


def test_truncation_keeps_the_length_and_zeros_the_tail():
    fid = np.ones((3, 4096), complex)
    out = cal.truncate(fid, 200.0, DWELL)
    assert out.shape == fid.shape
    assert np.all(out[:, :1000] == 1) and np.all(out[:, 1000:] == 0)
    assert np.all(fid == 1)             # input untouched


def test_every_arm_maps_to_a_recon_and_only_the_extras_post_process():
    names = [a.name for a in cal.ARMS]
    assert len(names) == len(set(names)) == 56
    assert {a.name for a in cal.MC_ARMS} == {k for k in cal.MC_KINDS if "_poly" not in k}
    assert cal.mc_recon_kwargs("mc_ecc64_poly4_eddy", 6.0, 1.5)[
        "overdiscrete"].ecc_reference == "poly_eddy"
    assert cal.mc_recon_kwargs("mc_poly6", 6.0, 1.5)["ecc_zf"].poly_order == 6
    assert "ecc_per_coil" not in cal.mc_recon_kwargs("mc_pcoff_poly4", 6.0, 1.5)
    assert cal.mc_recon_kwargs("mc_pcpoly_poly2_eddy", 6.0, 1.5)[
        "ecc_per_coil"].reference == "poly_eddy"
    assert len(cal.DEFAULT_ARMS) == 10 and not any(
        a.name.startswith("kirchner") for a in cal.DEFAULT_ARMS)
    for arm in cal.ARMS:
        assert arm.recon in cal.RECON_KINDS
    plain = {a.name for a in cal.DEFAULT_ARMS if a.post is None}
    assert plain == {"none", "ecc_nominal", "zfecc_brick", "zfecc_smooth"}
    # Every apodised arm is the DEFAULT recon plus a window, nothing else.
    assert {a.recon for a in cal.ARMS if a.post} == {"zf_smooth"}


def test_recon_kinds_place_and_shape_the_ecc():
    none = cal.recon_kwargs("none", 6.0, 1.5)
    assert "ecc" not in none and "ecc_zf" not in none and none["fermi"]
    assert cal.recon_kwargs("nominal", 6, 1.5)["ecc"].reference == "brick"
    assert "ecc_zf" not in cal.recon_kwargs("nominal", 6, 1.5)
    assert cal.recon_kwargs("zf_brick", 6, 1.5)["ecc_zf"].reference == "brick"
    assert cal.recon_kwargs("zf_smooth", 6, 1.5)["ecc_zf"].reference == "smooth"
    with pytest.raises(ValueError):
        cal.recon_kwargs("apodised", 6, 1.5)
    k = cal.recon_kwargs("kirchner_water", 6, 1.5)
    assert k["spatial"] == "kirchner" and k["overdiscrete"].b0_source == "water"
    assert k["ecc_zf"].reference == "brick"
    with pytest.raises(ValueError, match="fine-grid field"):
        cal.recon_kwargs("kirchner_true", 6, 1.5)


def test_estimators_are_centred_and_sums_are_sums():
    vol = np.zeros((32, 32, 8), complex)
    vol[..., 0] = np.arange(32)[:, None] * 100 + np.arange(32)[None, :]   # row*100 + col
    est = cal.estimators(vol, 16, 3)
    assert est["voxel_r+0c+0"][0] == 16 * 100 + 16
    assert est["voxel_r-1c+1"][0] == 15 * 100 + 17          # [row, col]
    assert len([k for k in est if k.startswith("voxel")]) == 9
    assert est["sum3x3"][0] == vol[15:18, 15:18, 0].sum()
    assert est["sum7x7"][0] == vol[13:20, 13:20, 0].sum()
    assert len([k for k in cal.estimators(vol, 16, 7) if k.startswith("voxel")]) == 49


def _fits(arm, sd_scale, *, n=400, true=10.0, pct=10.0, seed=0, est="sum5x5"):
    """Draws whose real spread is pct % of true; LCModel 'reports' sd_scale x that."""
    rng = np.random.default_rng(seed)
    conc = rng.normal(true, true * pct / 100, n)
    out = [cal.Fit(arm, est, r, {"Glu": c}, {"Glu": round(pct * sd_scale * true / c * 1, 6)},
                   {"Glu": c / 10}, 0.05, 8.0, 0.0, 0.0, 0.0) for r, c in enumerate(conc)]
    out.append(cal.Fit(arm, est, -1, {"Glu": true}, {"Glu": pct}, {"Glu": 1.0},
                       0.05, 99.0, 0.0, 0.0, 0.0))
    return out


def test_an_honest_sd_calibrates_to_one_and_a_halved_sd_to_a_half():
    rows = cal.summarise(_fits("honest", 1.0) + _fits("halved", 0.5, seed=1),
                         {"Glu": 1.0}, metabolites=("Glu",), ci_draws=300)
    by = {r["arm"]: r for r in rows}
    assert by["honest"]["calibration"] == pytest.approx(1.0, abs=0.08)
    assert by["halved"]["calibration"] == pytest.approx(0.5, abs=0.05)
    # Absolute SDs, in concentration units: truth 10 with a 10 % spread.
    assert by["honest"]["empirical_sd"] == pytest.approx(1.0, rel=0.1)
    assert by["honest"]["reported_sd"] == pytest.approx(1.0, rel=0.05)
    assert by["halved"]["reported_sd"] == pytest.approx(0.5, rel=0.05)
    assert by["honest"]["mean_conc"] == pytest.approx(10.0, rel=0.02)
    lo, hi = by["honest"]["ci_low"], by["honest"]["ci_high"]
    assert lo < by["honest"]["calibration"] < hi and hi - lo < 0.3
    # The noiseless reference is excluded from the draws and used for the bias.
    assert by["honest"]["n_draws"] == 400
    assert abs(by["honest"]["bias_vs_noiseless_pct"]) < 2.0
    assert abs(by["honest"]["bias_vs_truth_pct"]) < 2.0


def test_undefined_fits_are_counted_and_dropped():
    fits = _fits("a", 1.0, n=50)
    fits[0].pct_sd["Glu"] = cal.UNDEFINED_SD
    row = cal.summarise(fits, {"Glu": 1.0}, metabolites=("Glu",), ci_draws=100)[0]
    assert row["n_undefined"] == 1 and row["n_draws"] == 49


def test_small_sd_is_flagged_as_rounding_limited():
    row = cal.summarise(_fits("a", 1.0, pct=3.0), {"Glu": 1.0}, metabolites=("Glu",),
                        ci_draws=100)[0]
    assert row["rounding_limited"]
    row = cal.summarise(_fits("a", 1.0, pct=8.0), {"Glu": 1.0}, metabolites=("Glu",),
                        ci_draws=100)[0]
    assert not row["rounding_limited"]


def test_per_voxel_ratios_are_scored_voxel_by_voxel():
    # Two voxels with different true concentrations: pooling them would inflate
    # the empirical SD and fake an over-reported %SD.
    fits = _fits("a", 1.0, true=10.0, est="voxel_r+0c+0") + \
        _fits("a", 1.0, true=30.0, est="voxel_r+0c+1", seed=3)
    row = cal.summarise(fits, {"Glu": 1.0}, metabolites=("Glu",), ci_draws=100)[0]
    assert row["estimator"] == "voxel" and row["n_estimators"] == 2
    assert row["calibration"] == pytest.approx(1.0, abs=0.1)


def test_fits_round_trip_through_csv(tmp_path):
    fits = _fits("a", 1.0, n=5)
    path = cal.write_fits(fits, tmp_path / "f.csv")
    back = cal.read_fits(path)
    assert len(back) == len(fits)
    assert sorted(f.conc["Glu"] for f in back) == pytest.approx(sorted(f.conc["Glu"] for f in fits))


def test_cli_parses_the_calibration_subcommand():
    from mrsi_pipeline.sim.cli import build_parser

    args = build_parser().parse_args(["calibration", "--truth", "t.COORD", "--out-dir", "o"])
    assert args.replicates == 200 and args.voxels == 3 and args.linewidth == 0.05
    assert args.eddy_scale == 1.0 and args.b0_sd_hz == pytest.approx(2.21)


def test_sim_region_files_include_a_7x7_inside_the_9x9(tmp_path):
    from mrsi_pipeline.sim.sim_pfile import write_region_files

    paths = write_region_files(tmp_path, "s", nx=9)
    assert [p.name for p in paths] == ["s_percentages_all.txt", "s_percentages_middle7x7.txt",
                                       "s_percentages_middle5x5.txt",
                                       "s_percentages_middle3x3.txt"]
    rows = [l.split() for l in paths[1].read_text().splitlines()[1:]]
    inside = [int(mv) for mv, v in rows if float(v) == 1.0]
    assert len(rows) == 81 and len(inside) == 49
    # Same centre as the shipped 3x3 (mask_value 42), so the blocks nest.
    three = {int(mv) for mv, v in (l.split() for l in paths[3].read_text().splitlines()[1:])
             if float(v) == 1.0}
    assert 42 in three and three <= set(inside)


def test_a_failed_lcmodel_fit_is_dropped_not_fatal(tmp_path, monkeypatch):
    """One FATAL (TWOREG 4 on a noisy voxel, 2026-10-13) aborted a multi-hour run,
    and the seeded draws made a rerun fail at the same fit. It is dropped and
    the rest of the run kept."""
    from types import SimpleNamespace

    import numpy as np
    from mrs_core.lcmodel.tab import NoConcentrations

    from mrsi_pipeline.sim import calibration as cal

    monkeypatch.setattr(cal, "_process", lambda setup, kind, r, sigma, half: None)
    monkeypatch.setattr(cal, "estimators", lambda vol, centre, voxels: {
        "voxel_a": np.zeros(4), "voxel_b": np.zeros(4)})

    def fake_fit(fid, tag, work, **kw):
        if tag.endswith("voxel_a"):
            raise NoConcentrations(work / f"{tag}.tab", ["1 FATAL TWOREG 4"])
        return SimpleNamespace(tag=tag)

    monkeypatch.setattr(cal, "_fit", fake_fit)
    monkeypatch.setattr(cal, "_to_fit", lambda arm, est, r, tab: (arm, est, r))
    kind = next(iter(cal.RECON_KINDS))
    setup = SimpleNamespace(dwell=2e-4, hzppm=127.8, points=4, centre=(0, 0))
    fits = cal.run_calibration(setup, tmp_path, basis_path=tmp_path / "b.basis", sigma=1.0,
                               replicates=2, arms=[cal.Arm("x", kind)], workers=2)
    assert sorted(fits) == [("x", "voxel_b", r) for r in (-1, 0, 1)]


def test_no_hsvd_skips_the_water_removal(monkeypatch):
    """--no-hsvd: the drawn volume reaches the fit untouched."""
    from types import SimpleNamespace

    import numpy as np

    from mrsi_pipeline.sim import calibration as cal

    vol = np.ones((4, 4, 8), complex)
    monkeypatch.setattr(cal, "draw_volume", lambda *a, **k: vol)
    called = []
    monkeypatch.setattr(cal, "hsvd_region", lambda v, *a, **k: called.append(1) or v * 0)
    off = SimpleNamespace(hsvd=False, centre=2, dwell=2e-4)
    assert cal._process(off, "mc_default", 0, 1.0) is vol and not called
    on = SimpleNamespace(hsvd=True, centre=2, dwell=2e-4)
    assert not cal._process(on, "mc_default", 0, 1.0).any() and called


def test_cli_parses_no_hsvd():
    from mrsi_pipeline.sim.cli import build_parser

    a = build_parser().parse_args(["calibration", "--truth", "t.COORD", "--out-dir", "o",
                                   "--no-hsvd"])
    assert a.hsvd is False
    b = build_parser().parse_args(["calibration", "--truth", "t.COORD", "--out-dir", "o"])
    assert b.hsvd is True
