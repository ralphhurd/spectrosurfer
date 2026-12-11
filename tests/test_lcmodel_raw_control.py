"""LCModel `.RAW` and `.CONTROL` writers, checked against the reference files.

The reference pair in ``~/Desktop/local_lcmodel/bench`` was produced by the same
local LCModel build we drive, so reproducing it byte-for-byte is an exact,
unconfounded gate: any difference is our bug, not a version or basis difference.
Tests needing those files skip when they are absent (they hold subject-derived
spectra and live outside the repo).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mrsi_pipeline.lcmodel.control import LCModelControl, ShiftDamping
from mrsi_pipeline.lcmodel.raw import LINE_WIDTH, read_raw, write_raw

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
REF_RAW = BENCH / "bench_base.RAW"
REF_CONTROL = BENCH / "bench_base.CONTROL"

needs_bench = pytest.mark.skipif(
    not REF_RAW.exists(), reason=f"reference files not found: {BENCH}"
)


# --- .RAW ----------------------------------------------------------------


def test_raw_roundtrip_preserves_fid(tmp_path):
    rng = np.random.default_rng(0)
    fid = rng.normal(size=256) + 1j * rng.normal(size=256)
    fid *= 1e4  # realistic magnitude

    write_raw(tmp_path / "a.RAW", fid, "unit")
    back, header = read_raw(tmp_path / "a.RAW")

    assert header.ident == "unit"
    # The file carries 5 decimals, so equality is to that precision, not float64.
    assert np.allclose(back, fid, atol=1e-4)


def test_raw_rejects_unwritable_input(tmp_path):
    with pytest.raises(ValueError, match="complex"):
        write_raw(tmp_path / "a.RAW", np.arange(4.0), "real-only")
    with pytest.raises(ValueError, match="1-D"):
        write_raw(tmp_path / "a.RAW", np.zeros((2, 2), dtype=complex), "2d")
    with pytest.raises(ValueError, match="NaN or Inf"):
        write_raw(tmp_path / "a.RAW", np.array([complex(np.nan, 0)]), "nan")


def test_raw_rejects_values_that_would_overflow_their_field(tmp_path):
    """A too-wide value must fail loudly, not silently shift the columns.

    LCModel reads two fixed E30.5 fields; a number that pushes the imaginary
    part past column 60 is read as a *different number*, not as an error.
    """
    with pytest.raises(ValueError, match="columns"):
        write_raw(tmp_path / "a.RAW", np.array([complex(1e25, 1.0)]), "huge")


def test_raw_line_geometry(tmp_path):
    """Every data line must be exactly the width LCModel's format expects."""
    fid = np.array([complex(-334.21982, 213.39882), complex(99576.54688, 9193.01758)])
    path = write_raw(tmp_path / "a.RAW", fid, "geom")
    data = [ln for ln in path.read_text().splitlines()[6:] if ln.strip()]
    assert {len(ln) for ln in data} == {LINE_WIDTH}
    # Real part inside columns 1-30, imaginary inside 31-60 — parsed by field,
    # the way Fortran reads it, not by splitting on whitespace.
    assert [float(ln[:30]) for ln in data] == pytest.approx([-334.21982, 99576.54688])
    assert [float(ln[30:]) for ln in data] == pytest.approx([213.39882, 9193.01758])


@needs_bench
def test_raw_reproduces_reference_byte_for_byte(tmp_path):
    fid, header = read_raw(REF_RAW)
    out = write_raw(
        tmp_path / "rt.RAW", fid, header.ident,
        volume=header.volume, tramp=header.tramp,
    )
    assert out.read_text() == REF_RAW.read_text()


# --- .CONTROL ------------------------------------------------------------


def _reference_control() -> LCModelControl:
    """The legacy control — which *did* simulate MM30, so pass it explicitly."""
    from mrsi_pipeline.lcmodel.control import MM30_CHRATO, MM30_CHSIMU, MM30_NSIMUL

    return LCModelControl(
        basis=BASIS,
        raw=BENCH / "bench_base.RAW",
        title="P88064.7_16_16.out Calib= 1.00",
        ps=BENCH / "bench_base.PS",
        tab=BENCH / "bench_base.tab",
        csv=BENCH / "bench_base.csv",
        nsimul=MM30_NSIMUL, chsimu=MM30_CHSIMU, chrato=MM30_CHRATO,
        # The legacy control declared no NCOMBI, so it took LCModel's built-in
        # combinations. Ours declares them explicitly to add GPC+Pch, which the
        # default list misses on a spelling mismatch — so reproducing the legacy
        # file byte for byte means switching that off, not weakening the check.
        combinations=(),
        # The legacy control fitted GSSG; it has been omitted by default since 2026-12-09.
        omit=(),
        # ...and kept LCModel's metabolite ratio priors (off by default since 0.11.7).
        ratio_priors=True,
    )


@needs_bench
def test_control_reproduces_reference_byte_for_byte():
    assert _reference_control().render() == REF_CONTROL.read_text()


def test_control_defaults_carry_the_tuned_fit_parameters(tmp_path):
    """These implement Table S2 of MRM 95:1896 — regressions here change fits."""
    text = LCModelControl(basis=tmp_path / "b.basis", raw=tmp_path / "a.RAW",
                          title="t").render()
    assert " DKNTMN=     0.02\n" in text
    assert " sddegz=     3.0\n" in text and " sddegp=     3.0\n" in text
    # Cre and PCr are shift-pinned together; the PCr/Cre split is an endpoint.
    assert " NSDSH=     2\n" in text
    assert "CHSDSH(1)='Cre'" in text and "CHSDSH(2)='PCr'" in text


def test_mm30_is_not_simulated_by_default(tmp_path):
    """MM30 at 3.00 ppm competes with Cre at 3.03 — the separation is an endpoint.

    Excluding it also gives the 40-component set the lab's analyses use.
    """
    text = LCModelControl(basis=tmp_path / "b", raw=tmp_path / "a", title="t").render()
    for absent in ("NSIMUL", "CHSIMU", "CHRATO", "MM30"):
        assert absent not in text


def test_mm30_can_be_reinstated_for_reproduction(tmp_path):
    """A legacy run that did simulate it must still be reproducible."""
    from mrsi_pipeline.lcmodel.control import MM30_CHRATO, MM30_CHSIMU, MM30_NSIMUL

    text = LCModelControl(
        basis=tmp_path / "b", raw=tmp_path / "a", title="t",
        nsimul=MM30_NSIMUL, chsimu=MM30_CHSIMU, chrato=MM30_CHRATO,
    ).render()
    assert " NSIMUL = 15\n" in text
    assert "CHSIMU(15) = 'MM30 @ 3.00" in text
    assert "CHRATO(14) = 'MM30/MM09= 0.5 +- 0.55' \n" in text


def test_control_fits_one_voxel_per_invocation(tmp_path):
    """Grid position is the caller's job — LCModel always reports 1,1."""
    text = LCModelControl(basis=tmp_path / "b", raw=tmp_path / "a", title="t").render()
    for name in ("NDCOLS", "NDROWS", "ICOLST", "ICOLEN", "IROWST", "IROWEN"):
        assert f" {name}= 1\n" in text


def test_control_omits_outputs_that_were_not_requested(tmp_path):
    """No FILTAB means no LTABLE — the unit number is what enables the table."""
    text = LCModelControl(basis=tmp_path / "b", raw=tmp_path / "a", title="t").render()
    for absent in ("FILPS", "FILTAB", "FILCSV", "LTABLE", "LCSV"):
        assert absent not in text

    text = LCModelControl(basis=tmp_path / "b", raw=tmp_path / "a", title="t",
                          tab=tmp_path / "o.tab").render()
    assert "FILTAB=" in text and " LTABLE=7\n" in text
    assert "LCSV" not in text


def test_control_eccdon_is_explicit(tmp_path):
    """Must be settable — LCModel must not silently apply a second ECC."""
    kw = dict(basis=tmp_path / "b", raw=tmp_path / "a", title="t")
    assert " ECCDON=.TRUE.\n" in LCModelControl(**kw).render()
    assert " ECCDON=.FALSE.\n" in LCModelControl(**kw, eccdon=False).render()


def test_control_key_can_be_dropped(tmp_path):
    kw = dict(basis=tmp_path / "b", raw=tmp_path / "a", title="t")
    assert " KEY= 210387309\n" in LCModelControl(**kw).render()
    assert "KEY" not in LCModelControl(**kw, key=None).render()


def test_control_rejects_quote_in_title(tmp_path):
    """A quote would close the namelist string early and corrupt the parse."""
    with pytest.raises(ValueError, match="single quote"):
        LCModelControl(basis=tmp_path / "b", raw=tmp_path / "a",
                       title="Ralph's scan")


def test_control_shift_damping_is_configurable(tmp_path):
    text = LCModelControl(
        basis=tmp_path / "b", raw=tmp_path / "a", title="t",
        shift_damping=(ShiftDamping("NAA", 0.002),),
    ).render()
    assert " NSDSH=     1\n" in text
    assert "CHSDSH(1)='NAA'" in text and " ALSDSH(1)=   0.002\n" in text


def test_basis_falls_back_but_honours_the_environment(tmp_path, monkeypatch):
    """A basis set is a ~10 MB binary that cannot live in the repo.

    The built-in default is the development machine's Desktop layout, so every
    other host — server, second laptop, another site — has to be able to say
    where its copy is without editing code.
    """
    from mrsi_pipeline.recon.cli import BASIS_ENV_VAR, DEFAULT_BASIS, _default_basis

    monkeypatch.delenv(BASIS_ENV_VAR, raising=False)
    assert _default_basis() == DEFAULT_BASIS

    elsewhere = tmp_path / "basis-sets" / "sequence.basis"
    monkeypatch.setenv(BASIS_ENV_VAR, str(elsewhere))
    assert _default_basis() == elsewhere

    monkeypatch.setenv(BASIS_ENV_VAR, "~/basis-sets/sequence.basis")
    assert _default_basis().is_absolute()  # ~ expanded, not passed to LCModel raw


def test_ratio_priors_off_drops_only_the_metabolite_priors(tmp_path):
    """Priors on: nothing written. Off: NNORAT/NORATO names the metabolite priors
    (GSH, GABA, ...) and NRATIO is never written, so the Lip/MM priors stay on."""
    from mrsi_pipeline.lcmodel.control import MM30_CHRATO, METABOLITE_PRIORS
    kw = dict(basis=tmp_path / "b", raw=tmp_path / "a", title="t")
    on = LCModelControl(**kw, ratio_priors=True).render()
    assert "NRATIO" not in on and "NORATO" not in on
    text = LCModelControl(**kw).render()               # off by default since 0.11.7
    assert "NRATIO" not in text
    assert f" NNORAT={len(METABOLITE_PRIORS)}\n" in text
    assert " NORATO(6)='GSH'\n" in text and " NORATO(2)='GABA'\n" in text
    assert "-CrCH2" not in METABOLITE_PRIORS          # the Cr CH2 prior always stays on
    assert not any(n.startswith(("Lip", "MM")) for n in METABOLITE_PRIORS)
    assert text.index("NNORAT=") < text.index("DKNTMN=")
    with pytest.raises(ValueError):
        LCModelControl(**kw, ratio_priors=False, chrato=(1, "GSH/Gln+GSH = .286 +- .126"))
    # an MM prior is still allowed alongside
    assert "MM30/MM09" in LCModelControl(**kw, ratio_priors=False, chrato=MM30_CHRATO).render()
