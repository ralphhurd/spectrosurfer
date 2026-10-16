"""Ground truth from the 9x9 sum fit, via the .COORD.

The properties that matter: the decomposition closes, an unscaled rebuild *is*
LCModel's own fit (which is what makes the null test exact), and a titration is
linear and touches nothing else.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.coord import Coord, read_coord
from mrsi_pipeline.sim.truth import (ARTEFACT_COMPONENTS, GroundTruth,
                                     truth_from_coord)

NY = 6


def _synthetic_coord(tmp_path):
    """A minimal .COORD in LCModel's layout, with a known decomposition."""
    ppm = np.linspace(4.3, 0.1, NY)
    background = np.full(NY, 100.0)
    naa = np.array([0.0, 0.0, 50.0, 10.0, 0.0, 0.0])
    glu = np.array([0.0, 20.0, 5.0, 0.0, 0.0, 0.0])
    mm20 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    fit = background + naa + glu + mm20

    def block(values):
        return "\n".join("  " + "  ".join(f"{v:.5E}" for v in values[i:i + 5])
                         for i in range(0, len(values), 5))

    text = "\n".join([
        " LCModel (Version 6.3-1N)",
        " title",
        f"  {NY} points on ppm-axis = NY",
        block(ppm),
        " NY phased data points follow",
        block(fit + 1.0),                 # data = fit plus a small residual
        " NY points of the fit to the data follow",
        block(fit),
        " NY background values follow",
        block(background),
        " NAA      Conc. = 2.00E+00",
        block(background + naa),          # curves are drawn ON the baseline
        " Glu      Conc. = 4.00E+00",
        block(background + glu),
        " MM20     Conc. = 7.00E+00",
        block(background + mm20),
        "",
    ])
    path = tmp_path / "t.COORD"
    path.write_text(text)
    return path, dict(ppm=ppm, background=background, naa=naa, glu=glu,
                      mm20=mm20, fit=fit)


def test_parses_axes_curves_and_concentrations(tmp_path):
    path, want = _synthetic_coord(tmp_path)
    c = read_coord(path)
    assert c.ppm == pytest.approx(want["ppm"])
    assert c.fit == pytest.approx(want["fit"])
    assert c.background == pytest.approx(want["background"])
    assert set(c.curves) == {"NAA", "Glu", "MM20"}
    assert c.concentrations["Glu"] == pytest.approx(4.0)
    assert c.metabolites == ["NAA", "Glu"]
    assert c.non_metabolites == ["MM20"]


def test_curves_are_drawn_on_the_baseline(tmp_path):
    """Taking a curve as-is would add one copy of the baseline per metabolite."""
    path, want = _synthetic_coord(tmp_path)
    c = read_coord(path)
    assert c.curves["NAA"] == pytest.approx(want["background"] + want["naa"])
    assert c.contribution("NAA") == pytest.approx(want["naa"])


def test_the_decomposition_closes(tmp_path):
    path, want = _synthetic_coord(tmp_path)
    c = read_coord(path)
    assert c.metabolite_signal() + c.composite() == pytest.approx(c.fit)
    # The composite is the baseline plus MM/Lip, and nothing else.
    assert c.composite() == pytest.approx(want["background"] + want["mm20"])
    assert c.residual == pytest.approx(np.ones(NY))


def test_unscaled_truth_reproduces_the_fit(tmp_path):
    """Why the null test is exact: the phantom *is* LCModel's own fit."""
    path, _ = _synthetic_coord(tmp_path)
    t = truth_from_coord(read_coord(path))
    assert t.spectrum() == pytest.approx(read_coord(path).fit)


def test_titration_is_linear_and_touches_nothing_else(tmp_path):
    path, want = _synthetic_coord(tmp_path)
    t = truth_from_coord(read_coord(path))

    delta = t.spectrum({"Glu": 1.5}) - t.spectrum()
    assert delta == pytest.approx(0.5 * want["glu"])       # exactly half a Glu
    assert t.scaled_amplitudes({"Glu": 1.5})["Glu"] == pytest.approx(6.0)
    assert t.scaled_amplitudes({"Glu": 1.5})["NAA"] == pytest.approx(2.0)

    # Zeroing a metabolite removes exactly its own contribution.
    assert t.spectrum({"Glu": 0.0}) == pytest.approx(t.spectrum() - want["glu"])


def test_a_zero_concentration_metabolite_stays_in_the_truth(tmp_path):
    """It must be scored: a fit that invents signal for it is biased."""
    path, want = _synthetic_coord(tmp_path)
    text = path.read_text().replace(" Glu      Conc. = 4.00E+00",
                                    " Glu      Conc. = 0.00E+00")
    path.write_text(text)
    t = truth_from_coord(read_coord(path))
    assert t.amplitudes["Glu"] == 0.0
    assert "Glu" in t.metabolites
    assert not np.any(t.unit_curves["Glu"])       # no division by zero
    assert np.all(np.isfinite(t.spectrum()))


def test_artefact_components_are_excluded_from_the_scored_set(tmp_path):
    path, _ = _synthetic_coord(tmp_path)
    t = truth_from_coord(read_coord(path))
    assert "NAA" in t.measured
    assert all(a not in t.measured for a in ARTEFACT_COMPONENTS)


def test_a_coord_without_a_fit_section_is_refused(tmp_path):
    path, _ = _synthetic_coord(tmp_path)
    text = path.read_text().replace(" NY points of the fit to the data follow", " x")
    bad = tmp_path / "bad.COORD"
    bad.write_text(text)
    with pytest.raises(ValueError, match="fit"):
        read_coord(bad)


# --- alternative non-metabolite backgrounds (RH's creatine-study construction) ---

def test_the_gaussian_background_sits_on_the_creatine_ch2_pair():
    """RH's 25 Hz Gaussian at 3.85 ppm is the *adversarial* position for the
    Cre/PCr split, and the numbers say why: its half-max spans 3.75-3.95, which
    covers the CH2 pair at 3.913/3.930 — the resonances carrying 0.017 ppm of
    separation against CH3's 0.005. The fit trades CH2 against the background."""
    from mrsi_pipeline.sim.truth import (GAUSSIAN_BACKGROUND_FWHM_HZ,
                                         GAUSSIAN_BACKGROUND_PPM,
                                         gaussian_background)

    hzppm = 127.798625
    ppm = np.linspace(4.3, 0.1, 800)
    curve = gaussian_background(ppm, hzppm=hzppm)
    half = ppm[curve >= 0.5 * curve.max()]
    assert half.min() < 3.913 and half.max() > 3.930    # covers both CH2 lines
    assert half.min() > 3.10                             # and neither CH3 line
    fwhm_ppm = GAUSSIAN_BACKGROUND_FWHM_HZ / hzppm
    assert abs(half.max() - half.min()) == pytest.approx(fwhm_ppm, rel=0.05)
    assert curve.argmax() == abs(ppm - GAUSSIAN_BACKGROUND_PPM).argmin()


def test_area_matching_a_narrow_background_is_not_physical(tmp_path):
    """Matching a 0.196 ppm Gaussian's *area* to a composite spanning the whole
    fitted range makes it ~9x the composite's peak, which swamps the spectrum —
    measured knots collapsed to 9 and every metabolite read -100 %. Peak
    matching is the usable normalisation; the ratio is the warning."""
    from mrsi_pipeline.sim.truth import gaussian_background, with_background

    path, _ = _synthetic_coord(tmp_path)
    truth = truth_from_coord(read_coord(path))
    curve = gaussian_background(truth.ppm, hzppm=127.798625)
    by_area = with_background(truth, curve, match="area")
    by_peak = with_background(truth, curve, match="peak")
    assert by_peak.composite.max() == pytest.approx(truth.composite.max())
    assert by_area.composite.sum() == pytest.approx(truth.composite.sum())
    assert by_area.composite.max() > 3 * by_peak.composite.max()


def test_swapping_the_background_leaves_the_metabolites_alone():
    """Only the non-metabolite term changes, so any bias difference is the
    background — which is the whole point of swapping it."""
    ppm = np.linspace(4.3, 0.1, 200)
    truth = GroundTruth(ppm=ppm, amplitudes={"NAA": 2.0},
                        unit_curves={"NAA": np.ones_like(ppm)},
                        composite=np.full_like(ppm, 0.5))
    from mrsi_pipeline.sim.truth import with_background

    swapped = with_background(truth, np.linspace(0.0, 1.0, 200))
    assert swapped.amplitudes == truth.amplitudes
    assert swapped.unit_curves["NAA"] is not None
    assert not np.allclose(swapped.composite, truth.composite)


def test_analytic_composite_is_full_band_and_decays():
    """The point is a background that reaches zero on its own, not one moved."""
    import numpy as np

    from mrsi_pipeline.sim.phantom import WATER_PPM
    from mrsi_pipeline.sim.truth import GroundTruth, analytic_composite

    ppm = np.linspace(0.1, 4.3, 881)
    # Composite-shaped: broad humps on a slow roll, still 20-40 % of peak at
    # both ends -- which is the problem -- but rolling rather than a flat
    # pedestal, as the measured one is. A true pedestal is unrepresentable by
    # decaying Gaussians and the tail guard refuses it, which is correct.
    comp = (1.0 * np.exp(-((ppm - 1.3) ** 2) / (2 * 0.35 ** 2))
            + 0.8 * np.exp(-((ppm - 2.1) ** 2) / (2 * 0.30 ** 2))
            + 0.6 * np.exp(-((ppm - 3.9) ** 2) / (2 * 0.40 ** 2))
            + 0.5 * np.exp(-((ppm - 2.2) ** 2) / (2 * 1.6 ** 2)))
    truth = GroundTruth(ppm=ppm, amplitudes={"NAA": 1.0},
                        unit_curves={"NAA": np.exp(-((ppm - 2.01) ** 2) / 2e-4)},
                        composite=comp)
    out = analytic_composite(truth, points=4096, dwell=2e-4, hzppm=127.8)

    assert out.ppm.min() < 0.0 and out.ppm.max() > 4.3, "not the full band"
    inside = (out.ppm >= 0.1) & (out.ppm <= 4.3)
    want = np.interp(out.ppm[inside], ppm, comp)
    assert np.abs(out.composite[inside] - want).max() < 0.03 * comp.max()
    far = np.abs(out.ppm - WATER_PPM) > 12.0
    assert np.abs(out.composite[far]).max() < 1e-6 * comp.max(), "does not decay"
    assert set(out.unit_curves) == {"NAA"}
    assert out.amplitudes == {"NAA": 1.0}


def test_analytic_composite_refuses_a_bad_fit():
    """A background that does not match is a different experiment."""
    import numpy as np
    import pytest

    from mrsi_pipeline.sim.truth import GroundTruth, analytic_composite

    ppm = np.linspace(0.1, 4.3, 881)
    rng = np.random.default_rng(0)
    truth = GroundTruth(ppm=ppm, amplitudes={"NAA": 1.0},
                        unit_curves={"NAA": np.zeros_like(ppm)},
                        composite=rng.normal(0.0, 1.0, ppm.size))
    with pytest.raises(ValueError, match="fits to only"):
        analytic_composite(truth, points=4096, dwell=2e-4, hzppm=127.8, k=2)


def test_composite_from_keeps_metabolites_and_the_donors_relative_size():
    """RH 2026-10-13: one metabolite set against several real backgrounds. Only
    the composite changes, and it arrives at the donor's own size relative to
    the donor's metabolites, on the truth's ppm axis."""
    from mrsi_pipeline.sim.truth import composite_from

    ppm = np.linspace(4.3, 0.1, 400)
    naa = np.exp(-((ppm - 2.01) / 0.02) ** 2)
    truth = GroundTruth(ppm=ppm, amplitudes={"NAA": 10.0}, unit_curves={"NAA": naa},
                        composite=np.full_like(ppm, 0.1))
    dppm = np.linspace(4.31, 0.09, 437)          # a slightly different axis
    dnaa = np.exp(-((dppm - 2.01) / 0.02) ** 2)
    lip = np.exp(-((dppm - 1.3) / 0.1) ** 2)
    donor = GroundTruth(ppm=dppm, amplitudes={"NAA": 2.0}, unit_curves={"NAA": dnaa},
                        composite=3.0 * lip)
    out = composite_from(truth, donor)
    assert out.amplitudes == truth.amplitudes
    assert out.unit_curves["NAA"] is truth.unit_curves["NAA"] or np.array_equal(
        out.unit_curves["NAA"], naa)
    area = lambda y, x: abs(np.trapezoid(y, x))  # noqa: E731
    donor_ratio = area(donor.composite, dppm) / area(2.0 * dnaa, dppm)
    here_ratio = area(out.composite, ppm) / area(10.0 * naa, ppm)
    assert here_ratio == pytest.approx(donor_ratio, rel=1e-3)
    assert ppm[out.composite.argmax()] == pytest.approx(1.3, abs=0.02)


def test_composite_from_refuses_a_donor_that_does_not_cover_the_window():
    from mrsi_pipeline.sim.truth import composite_from

    ppm = np.linspace(4.3, 0.1, 50)
    truth = GroundTruth(ppm=ppm, amplitudes={"NAA": 1.0},
                        unit_curves={"NAA": np.ones_like(ppm)}, composite=np.ones_like(ppm))
    dppm = np.linspace(3.0, 0.1, 50)
    donor = GroundTruth(ppm=dppm, amplitudes={"NAA": 1.0},
                        unit_curves={"NAA": np.ones_like(dppm)}, composite=np.ones_like(dppm))
    with pytest.raises(ValueError, match="donor covers"):
        composite_from(truth, donor)


def test_extend_composite_keeps_the_window_and_decays_to_zero():
    from mrsi_pipeline.sim.truth import extend_composite

    ppm = np.linspace(4.3, 0.1, 300)
    t = GroundTruth(ppm=ppm, amplitudes={"NAA": 2.0},
                    unit_curves={"NAA": np.exp(-((ppm - 2.0) / 0.03) ** 2)},
                    composite=0.2 + 0.1 * ppm)
    e = extend_composite(t, 0.4)
    inside = (e.ppm >= 0.1 - 1e-9) & (e.ppm <= 4.3 + 1e-9)
    np.testing.assert_allclose(np.sort(e.ppm[inside]), np.sort(ppm))
    order = np.argsort(ppm)
    np.testing.assert_allclose(e.composite[inside], t.composite[order])
    assert e.ppm.min() < 0.1 - 0.39 and e.ppm.max() > 4.3 + 0.39
    assert abs(e.composite[0]) < 1e-3 and abs(e.composite[-1]) < 1e-3
    assert not np.any(e.unit_curves["NAA"][~inside])
