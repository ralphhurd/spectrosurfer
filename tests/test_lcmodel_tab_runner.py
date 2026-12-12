"""LCModel `.tab` parsing, and driving the binary.

Tests that need the reference files or the LCModel binary skip when those are
absent, so the suite still runs on a server or a machine without the build.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from mrsi_pipeline.lcmodel.control import LCModelControl
from mrsi_pipeline.lcmodel.runner import LCModelError, default_binary, fit, run_control
from mrsi_pipeline.lcmodel.tab import UNDEFINED_SD, parse_tab

BENCH = Path(
    os.environ.get("MRSI_TEST_BENCH", Path.home() / "Desktop/local_lcmodel/bench")
)
BASIS = Path(
    os.environ.get(
        "MRSI_TEST_BASIS",
        Path.home()
        / "Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22.basis",
    )
)
REF_TAB = BENCH / "bench_base.tab"
REF_RAW = BENCH / "bench_base.RAW"

needs_tab = pytest.mark.skipif(
    not REF_TAB.exists(), reason=f"reference .tab not found: {REF_TAB}"
)
needs_binary = pytest.mark.skipif(
    not (default_binary().exists() and REF_RAW.exists() and BASIS.exists()),
    reason="LCModel binary, reference .RAW, or basis set not available",
)


# --- .tab parsing --------------------------------------------------------


@needs_tab
def test_parse_reference_tab():
    r = parse_tab(REF_TAB)
    # $$CONC declares 43 lines = 42 metabolites + the column header.
    assert len(r.concentrations) == 42
    assert r.fwhm_ppm == pytest.approx(0.053)
    assert r.snr == pytest.approx(19.0)
    assert r.version.startswith("LCModel")

    d = r.by_metabolite()
    assert d["NAA"].pct_sd == pytest.approx(3.0)
    assert d["Cre"].ratio == pytest.approx(0.498)
    # Compound names carry '+' and must survive intact.
    assert "MM14+Lip13a+Lip13b+MM12" in d
    # 999 is the "undefined fit" sentinel, not a real CRLB.
    assert d["Crn"].pct_sd == UNDEFINED_SD and d["Crn"].is_undefined
    assert not d["NAA"].is_undefined
    # Diagnostics are captured rather than discarded.
    assert any("MYBASI" in line for line in r.diagnostics)


def _tab(body: str) -> str:
    return " LCModel (Version 6.3-1N)\n title\n\n" + body


def test_fwhm_snr_found_regardless_of_position(tmp_path):
    """The MATLAB code assumed FWHM was the first $$MISC line; don't."""
    p = tmp_path / "a.tab"
    p.write_text(_tab(
        "$$CONC 2 lines\n"
        "    Conc.  %SD /Cre+PC  Metabolite\n"
        " 1.00E-01   5%   1.000 NAA\n"
        "$$MISC  3 lines in following misc. output table\n"
        "  Data shift = 0.024 ppm\n"
        "  FWHM = 0.071 ppm    S/N =  42\n"
        "  2 inflections.\n"
    ))
    r = parse_tab(p)
    assert (r.fwhm_ppm, r.snr) == (pytest.approx(0.071), pytest.approx(42.0))


def test_fwhm_snr_survive_width_shifts(tmp_path):
    """A wider field would break character-offset parsing; the regex must not care."""
    p = tmp_path / "a.tab"
    p.write_text(_tab(
        "$$CONC 2 lines\n"
        "    Conc.  %SD /Cre+PC  Metabolite\n"
        " 1.00E-01   5%   1.000 NAA\n"
        "$$MISC  1 lines\n"
        "  FWHM =    0.1234 ppm         S/N = 1234\n"
    ))
    r = parse_tab(p)
    assert (r.fwhm_ppm, r.snr) == (pytest.approx(0.1234), pytest.approx(1234.0))


def test_malformed_conc_row_raises(tmp_path):
    """A format change must fail loudly, not silently drop metabolites."""
    p = tmp_path / "a.tab"
    p.write_text(_tab(
        "$$CONC 2 lines\n"
        "    Conc.  %SD /Cre+PC  Metabolite\n"
        " 1.00E-01 this-is-not-a-row\n"
    ))
    with pytest.raises(ValueError, match="unparsable"):
        parse_tab(p)


def test_name_abutting_the_ratio_is_parsed(tmp_path):
    """LCModel does not reliably put a space between the ratio and the name.

    A short ratio leaves the fixed-width field's last column holding a `+`, so
    the row reads `4.588+-CrCH2`. Both spellings below name the same
    metabolite. Requiring whitespace there aborted an entire study on the one
    sub-voxel where the Cr-CH2 subtraction came out large.
    """
    p = tmp_path / "a.tab"
    p.write_text(_tab(
        "$$CONC 4 lines\n"
        "    Conc.  %SD /Cre+PC  Metabolite\n"
        "    0.189 659% 1.6E-02 -CrCH2\n"
        "    3.276  16%   4.588+-CrCH2\n"
        "    1.337  27%   1.872 NAA+NAAG\n"
    ))
    conc = {c.metabolite: c for c in parse_tab(p).concentrations}
    assert set(conc) == {"-CrCH2", "NAA+NAAG"}  # not '+-CrCH2'
    assert conc["-CrCH2"].ratio == pytest.approx(4.588)  # the later row wins
    assert conc["-CrCH2"].pct_sd == pytest.approx(16.0)
    # A '+' *inside* a name is a real combination and must survive.
    assert conc["NAA+NAAG"].ratio == pytest.approx(1.872)


def test_baseline_parameterisation_is_recorded(tmp_path):
    """Knot count decides which solution branch a fit landed on.

    On testcsi53's centre voxel a 0.026% HZPPPM change flipped 29 -> 28 knots
    and moved every concentration ~7%. A fit that does not record it cannot be
    compared with another, because a branch flip looks exactly like an effect.
    """
    p = tmp_path / "a.tab"
    p.write_text(_tab(
        "$$CONC 2 lines\n"
        "    Conc.  %SD /Cre+PC  Metabolite\n"
        "    0.517   8%   1.000 NAA\n"
        "$$MISC 5 lines\n"
        "  FWHM = 0.057 ppm    S/N =  12\n"
        "  Data shift = 0.029 ppm\n"
        "  Ph:   0 deg      -1.5 deg/ppm\n"
        "  alphaB,S = 1.6E-02,   1.0E+02\n"
        "   29 spline knots.   Ns = 6(2)\n"
    ))
    r = parse_tab(p)
    assert r.n_knots == 29
    assert r.ns == 6
    assert r.alpha_b == pytest.approx(0.016)
    assert r.alpha_s == pytest.approx(100.0)
    assert r.data_shift_ppm == pytest.approx(0.029)
    assert r.phase0_deg == pytest.approx(0.0)
    assert r.phase1_deg_per_ppm == pytest.approx(-1.5)


def test_a_tab_without_the_extra_misc_lines_still_parses(tmp_path):
    """Older reports carry only FWHM/SNR; the extras must be optional."""
    p = tmp_path / "a.tab"
    p.write_text(_tab(
        "$$CONC 2 lines\n"
        "    Conc.  %SD /Cre+PC  Metabolite\n"
        "    0.517   8%   1.000 NAA\n"
        "$$MISC 1 lines\n"
        "  FWHM = 0.057 ppm    S/N =  12\n"
    ))
    r = parse_tab(p)
    assert r.n_knots is None and math.isnan(r.alpha_b)
    assert r.fwhm_ppm == pytest.approx(0.057)


def test_hzpppm_follows_the_basis_not_the_scanner(tmp_path):
    """The control's ppm frame must be the basis', or every peak misaligns.

    Substituting the P-file header's measured 127.798625 for the basis'
    127.765091 — 0.026%, which reads as negligible — moved testcsi53's centre
    voxel by +7 to +13% and broadened FWHM 0.057 -> 0.067 ppm.
    """
    from mrsi_pipeline.lcmodel.control import DEFAULT_HZPPPM, basis_hzpppm

    b = tmp_path / "fake.basis"
    b.write_text(" $SEQPAR\n FWHMBA = 0.013,\n HZPPPM =  123.456789,\n $END\n")
    assert basis_hzpppm(b) == pytest.approx(123.456789)

    # A basis without the field, and a missing file, both fall back rather than
    # stopping a study from fitting.
    bare = tmp_path / "bare.basis"
    bare.write_text(" $SEQPAR\n SEQ = 'sLase'\n $END\n")
    assert basis_hzpppm(bare) == DEFAULT_HZPPPM
    assert basis_hzpppm(tmp_path / "nope.basis") == DEFAULT_HZPPPM


def test_overflowed_snr_field_is_not_an_error(tmp_path):
    """A noiseless spectrum overflows Fortran's S/N field into asterisks.

    That is precisely what the bias study's null test feeds in, so raising
    would make the one case with no noise the one case that cannot be read.
    """
    p = tmp_path / "a.tab"
    p.write_text(_tab(
        "$$CONC 2 lines\n"
        "    Conc.  %SD /Cre+PC  Metabolite\n"
        "    0.517   0%   1.000 NAA\n"
        "$$MISC 1 lines\n"
        "  FWHM = 0.014 ppm    S/N =****\n"
    ))
    result = parse_tab(p)
    assert result.fwhm_ppm == pytest.approx(0.014)
    assert math.isnan(result.snr)


def test_missing_conc_section_raises(tmp_path):
    p = tmp_path / "a.tab"
    p.write_text(_tab("$$MISC 1 lines\n  FWHM = 0.05 ppm    S/N = 10\n"))
    with pytest.raises(ValueError, match=r"\$\$CONC"):
        parse_tab(p)


def test_missing_fwhm_line_raises(tmp_path):
    """$$MISC present but no FWHM line means the report format moved."""
    p = tmp_path / "a.tab"
    p.write_text(_tab(
        "$$CONC 2 lines\n"
        "    Conc.  %SD /Cre+PC  Metabolite\n"
        " 1.00E-01   5%   1.000 NAA\n"
        "$$MISC 1 lines\n"
        "  Data shift = 0.024 ppm\n"
    ))
    with pytest.raises(ValueError, match="FWHM"):
        parse_tab(p)


def test_absent_misc_section_leaves_nan(tmp_path):
    """No $$MISC at all is tolerable — the fit still has concentrations."""
    p = tmp_path / "a.tab"
    p.write_text(_tab(
        "$$CONC 2 lines\n"
        "    Conc.  %SD /Cre+PC  Metabolite\n"
        " 1.00E-01   5%   1.000 NAA\n"
    ))
    r = parse_tab(p)
    assert math.isnan(r.fwhm_ppm) and math.isnan(r.snr)
    assert r.by_metabolite()["NAA"].concentration == pytest.approx(0.1)


# --- runner --------------------------------------------------------------


def test_runner_reports_missing_binary(tmp_path):
    ctl = LCModelControl(basis=tmp_path / "b", raw=tmp_path / "a", title="t")
    with pytest.raises(LCModelError, match="binary not found"):
        run_control(ctl, binary=tmp_path / "nope")


@needs_binary
def test_runner_reports_missing_inputs(tmp_path):
    ctl = LCModelControl(basis=BASIS, raw=tmp_path / "absent.RAW", title="t")
    with pytest.raises(LCModelError, match="RAW not found"):
        run_control(ctl)

    ctl = LCModelControl(basis=tmp_path / "absent.basis", raw=REF_RAW, title="t")
    with pytest.raises(LCModelError, match="basis set not found"):
        run_control(ctl)


@needs_binary
def test_fit_reproduces_the_reference_result(tmp_path):
    """End-to-end gate: our control + the reference .RAW == the reference .tab.

    Same binary, same basis, same input, so this is exact — any drift is a bug
    in our control writer, not a version difference.
    """
    from mrsi_pipeline.lcmodel.control import MM30_CHRATO, MM30_CHSIMU, MM30_NSIMUL

    ctl = LCModelControl(
        basis=BASIS, raw=REF_RAW, title="P88064.7_16_16.out Calib= 1.00",
        tab=tmp_path / "r.tab", csv=tmp_path / "r.csv", ps=tmp_path / "r.PS",
        # The reference predates dropping the MM30 simulation, so reinstate it
        # here — this must stay a test of the driver, not of that decision.
        nsimul=MM30_NSIMUL, chsimu=MM30_CHSIMU, chrato=MM30_CHRATO,
        omit=(),          # the reference fitted GSSG (0.11.4-0.11.7 omitted it by default)
        ratio_priors=True,  # ...with the metabolite priors on (off by default since 0.11.7)
    )
    got = fit(ctl)
    ref = parse_tab(REF_TAB)

    assert got.fwhm_ppm == pytest.approx(ref.fwhm_ppm)
    assert got.snr == pytest.approx(ref.snr)
    # Declaring NCOMBI adds a reported SUM; it does not change the fit. So every
    # row the reference had must still be there with identical values, and the
    # only additions are total choline, Gly+MYO and (this basis has GSSG) GSH+GSSG --
    # reported sums.
    assert set(ref.metabolites) < set(got.metabolites)
    assert set(got.metabolites) - set(ref.metabolites) == {"GPC+Pch", "Gly+MYO", "GSH+GSSG"}
    for name, c in got.by_metabolite().items():
        if name not in ref.by_metabolite():
            continue
        r = ref.by_metabolite()[name]
        assert c.concentration == pytest.approx(r.concentration), name
        assert c.pct_sd == pytest.approx(r.pct_sd), name
        assert c.ratio == pytest.approx(r.ratio), name


@needs_binary
def test_plot_is_suppressed_without_changing_the_fit(tmp_path):
    """LPS=0 is how per-voxel .PS is turned off.

    Omitting FILPS instead is a fatal error ('MYCONT 3') because plotting
    defaults on — the fit is unaffected either way.
    """
    common = dict(basis=BASIS, raw=REF_RAW, title="no plot")
    quiet = fit(LCModelControl(**common, tab=tmp_path / "q.tab"))
    assert not (tmp_path / "q.PS").exists()

    plotted = fit(LCModelControl(
        **common, tab=tmp_path / "p.tab", ps=tmp_path / "p.PS"))
    assert (tmp_path / "p.PS").exists()
    assert quiet.by_metabolite()["NAA"].concentration == pytest.approx(
        plotted.by_metabolite()["NAA"].concentration
    )


def test_runner_raises_when_outputs_are_not_produced(tmp_path, monkeypatch):
    """A zero exit with no output must still be an error.

    LCModel reports some control-file problems as 'FATAL ERROR' on stdout while
    still exiting 0 — observed live when FILPS is absent with plotting enabled
    ('MYCONT 3'). Without this check the run looks successful and the missing
    voxel surfaces much later, so the guard is simulated here rather than left
    to whichever LCModel quirk happens to trigger it.
    """
    import subprocess

    binary = tmp_path / "fake-lcmodel"
    binary.write_text("")
    (tmp_path / "in.RAW").write_text("")
    (tmp_path / "b.basis").write_text("")

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args, returncode=0, stdout="***      FATAL ERROR  MYCONT  3\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    ctl = LCModelControl(
        basis=tmp_path / "b.basis", raw=tmp_path / "in.RAW", title="t",
        tab=tmp_path / "never-written.tab",
    )
    with pytest.raises(LCModelError, match="did not write"):
        run_control(ctl, binary=binary)


def test_runner_surfaces_nonzero_exit(tmp_path, monkeypatch):
    import subprocess

    binary = tmp_path / "fake-lcmodel"
    binary.write_text("")
    (tmp_path / "in.RAW").write_text("")
    (tmp_path / "b.basis").write_text("")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, returncode=2, stdout="", stderr="boom"))

    ctl = LCModelControl(basis=tmp_path / "b.basis", raw=tmp_path / "in.RAW",
                         title="t", tab=tmp_path / "x.tab")
    with pytest.raises(LCModelError, match="exited 2"):
        run_control(ctl, binary=binary)
