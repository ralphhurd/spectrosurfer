"""Ground truth from the 9x9 sum fit, via the .COORD.

The properties that matter: the decomposition closes, an unscaled rebuild *is*
LCModel's own fit (which is what makes the null test exact), and a titration is
linear and touches nothing else.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.coord import Coord, read_coord
from mrsi_pipeline.sim.truth import ARTEFACT_COMPONENTS, truth_from_coord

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
    assert c.residual() == pytest.approx(np.ones(NY))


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
