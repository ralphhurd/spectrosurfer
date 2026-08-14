"""The two-compartment single-voxel model.

These pin the parts that, when wrong, produce a simulation that looks fine and
answers the wrong question. Two of them are regressions for bugs that did
exactly that.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrsi_pipeline.sim.svs_voxel import (DEFAULT_VOXEL_MM, build_frames,
                                         build_voxel, water_csf_fraction)


def _truth(points=256):
    """A tiny GroundTruth: two metabolites and a flat background."""
    from mrsi_pipeline.sim.truth import GroundTruth

    ppm = np.linspace(4.3, 0.1, points)
    def peak(centre, width=0.05):
        return np.exp(-0.5 * ((ppm - centre) / width) ** 2)
    return GroundTruth(
        ppm=ppm,
        amplitudes={"NAA": 100.0, "Cre": 60.0, "PCr": 40.0},
        unit_curves={"NAA": peak(2.01), "Cre": peak(3.03), "PCr": peak(3.93)},
        composite=0.05 * np.ones_like(ppm),
    )


# --- the boundary model ---------------------------------------------------

def test_zero_displacement_is_an_exact_control():
    """δ = 0 must return the fraction unchanged, not approximately.

    The whole experiment rests on δ = 0 being the co-localised case: CSF
    present, water and metabolites still sampling the same volume. An
    approximation there would put the control and the treatment on different
    footings.
    """
    for f in (0.0, 0.12, 0.36, 0.9):
        assert water_csf_fraction(f, 0.0) == f


def test_displacement_moves_only_the_waters_fraction():
    """+δ carries water into the CSF, −δ out of it, by δ/L."""
    f, d = 0.12, 0.56
    step = d / DEFAULT_VOXEL_MM
    assert water_csf_fraction(f, d) == pytest.approx(f + step)
    assert water_csf_fraction(f, -d) == pytest.approx(f - step)
    # 0.56 mm on a 13 mm box is the measured 4.3 %
    assert step == pytest.approx(0.043, abs=0.001)


def test_fraction_is_clipped_to_a_physical_range():
    assert water_csf_fraction(0.95, 5.0) == 1.0
    assert water_csf_fraction(0.02, -5.0) == 0.0


def test_voxel_size_must_be_positive():
    with pytest.raises(ValueError, match="voxel_mm"):
        water_csf_fraction(0.1, 0.5, voxel_mm=0.0)


# --- the compartments -----------------------------------------------------

def test_csf_contributes_no_metabolites():
    """Metabolite signal scales as (1 − f) — CSF holds none."""
    kw = dict(points=256, dwell=1 / 5000.0, hzppm=127.8)
    clean = build_voxel(_truth(), csf_fraction=0.0, **kw)
    half = build_voxel(_truth(), csf_fraction=0.5, **kw)
    assert np.allclose(half.metabolites, 0.5 * clean.metabolites)


def test_reference_carries_the_metabolites_so_W_minus_S_is_water():
    """🔑 Regression: the reference is NOT water-only.

    Water suppression does not remove metabolites, so the unsuppressed
    reference holds them at full amplitude — which is exactly why ``W - S``
    cancels them and leaves water. Modelling the reference as water alone makes
    ``W - S`` contain *minus* the metabolites, so pure water subtraction ADDS
    metabolite signal. That version fitted the noiseless null cell at NAA −92 %.
    """
    voxel = build_voxel(_truth(), points=256, dwell=1 / 5000.0, hzppm=127.8,
                        csf_fraction=0.2)
    difference = voxel.reference - voxel.suppressed
    assert np.allclose(difference, (1 - voxel.suppression) * voxel.water)


def test_displacement_changes_the_reference_shape_not_just_its_size():
    """Tissue and CSF water differ in T2, so their mixture changes shape.

    If displacement only rescaled the reference, ECC and PWS would be immune to
    it and the experiment would have nothing to measure.
    """
    kw = dict(points=512, dwell=1 / 5000.0, hzppm=127.8, csf_fraction=0.2)
    a = build_voxel(_truth(512), displacement_mm=0.0, **kw)
    b = build_voxel(_truth(512), displacement_mm=2.0, **kw)
    ratio = np.abs(b.water) / np.abs(a.water)
    assert ratio.std() > 1e-3, "reference merely rescaled; no shape change"


# --- the frames -----------------------------------------------------------

def test_water_frames_carry_the_measured_phase_cycle():
    """The simulated reference must need de-cycling, as the real one does.

    Building the 8 frames in phase would skip the step that broke the first
    working recon, and phase-cycle handling is part of what this simulation is
    meant to exercise.
    """
    from mrsi_pipeline.svs.recon import align_frames, coherence

    voxel = build_voxel(_truth(), points=256, dwell=1 / 5000.0, hzppm=127.8)
    water, metab = build_frames(voxel, n_average=4, sigma=0.0)
    assert water.shape[0] == 8 and metab.shape[0] == 4
    assert coherence(water) < 0.2                       # cancels as acquired
    assert coherence(align_frames(water)) == pytest.approx(1.0)


def test_noise_is_drawn_per_frame():
    """Per-frame noise is what makes 196 averages worth more than one."""
    voxel = build_voxel(_truth(), points=256, dwell=1 / 5000.0, hzppm=127.8)
    _, metab = build_frames(voxel, n_average=8, sigma=1e3, seed=3)
    spread = np.abs(metab - metab.mean(axis=0)).mean()
    assert spread > 0, "every average is identical; noise was not per frame"


def test_a_csf_fraction_of_one_is_refused():
    """All-CSF has no metabolites at all and no ratio to report."""
    with pytest.raises(ValueError, match="csf_fraction"):
        build_voxel(_truth(), points=256, dwell=1 / 5000.0, hzppm=127.8,
                    csf_fraction=1.0)
