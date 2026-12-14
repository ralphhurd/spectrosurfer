"""Add a simulated metabolite (e.g. 2HG) to the measured sLASER TE30 basis (RH, 2026-12-14).

    uv run python scripts/basis_sim/slaser_add_metabolite.py --add 2HG \
        ~/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_std.basis \
        ~/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_2HG.basis

``slaser_30ms_37c_std.basis`` is mostly MEASURED 50 mM phantom spectra at 37 C (four
entries -- Cre, PCr, NAAG, SCY -- are already simulated and Voigt-broadened). A new
metabolite has no phantom, so it is simulated and made to look like its measured
neighbors:

1. **Sequence.** Ideal-pulse sLASER at TE 30 (:func:`densitymatrix.slaser_events`):
   90x - t1 - 180 - a - 180 - b - 180 - a - 180 - t3, a = TE/4. The GE inter-pulse
   timing is unknown here, so ``t1``/``b`` are FITTED: the coupled measured entries
   (``REFERENCE``) are simulated on a grid and the timing with the best mean spectral
   correlation is used (``--fit-timing``), or given with ``--t1/--b``.
2. **Lineshape.** For every reference entry, the simulation is fitted to the measured
   spectrum (0.5-4.2 ppm) with a Voigt (Lorentz + Gauss FWHM), a frequency shift and a
   complex amplitude. The new metabolite gets the MEDIAN Lorentz and Gauss widths and
   the median phase.
3. **Scaling.** The fitted amplitude per simulated unit is the basis's scale for a
   50 mM solution; the new metabolite uses the median over ``SCALE_REFERENCE`` (the
   entries whose scales agree; GABA/Asp/Tau sit ~1.2-1.8x higher and are reported but
   not used). The spread is printed as the scaling uncertainty.
4. **Written** at its true chemical shifts with ``ISHIFT = 0`` (the measured entries
   are stored ``ISHIFT`` points low; LCModel shifts them on reading), CONC 50, after a
   byte copy of the input. Every original block is checked byte-identical.

FID-A spin systems: 2HG is ``sysbHG`` (Bal et al. shifts 4.022/1.825/1.977/2.221/2.272).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from densitymatrix import simulate_fid, slaser_events, voigt  # noqa: E402

#: Our basis name -> FID-A spin system.
FIDA = {"NAA": "NAA", "Cre": "Cr", "Glu": "Glu", "Gln": "Gln", "GABA": "GABA",
        "Lac": "Lac", "ASP": "Asp", "GSH": "GSH", "MYO": "Ins", "Tau": "Tau",
        "2HG": "bHG", "Suc": None}
#: Coupled measured entries the timing and lineshape are matched against.
REFERENCE = ("NAA", "Glu", "Gln", "GABA", "Lac", "ASP", "MYO", "GSH", "Tau")
#: Entries whose amplitude per simulated unit agree (see module docstring).
SCALE_REFERENCE = ("NAA", "Cre", "Glu", "Gln", "Lac", "MYO")
TE = 30.0
WINDOW_PPM = (0.5, 4.2)
_METABO = re.compile(r"^\s*METABO\s*=\s*'([^']*)'", re.M)


def _ppm_axis(basis):
    f = np.fft.fftfreq(basis.ndatab, basis.badelt)
    return 4.65 - f / basis.hzppm


def measured_true(basis, name):
    """A measured entry moved to its true ppm (undo the stored ISHIFT)."""
    m = basis.metabolites[name]
    return np.roll(m.spectrum, -m.ishift)


def fit_entry(basis, name, events, sim=None):
    """Voigt + shift + complex amplitude of the simulation onto the measured entry."""
    ppm = _ppm_axis(basis)
    win = (ppm > WINDOW_PPM[0]) & (ppm < WINDOW_PPM[1])
    if sim is None:
        sim = simulate_fid(FIDA[name], events, hzppm=basis.hzppm, dwell=basis.badelt,
                           points=basis.ndatab)
    meas = measured_true(basis, name)[win]

    def model(p):
        return np.fft.fft(voigt(sim, basis.badelt, abs(p[0]), abs(p[1]), p[2]))[win]

    def res(p):
        s = model(p)
        a = np.vdot(s, meas) / np.vdot(s, s)
        r = meas - a * s
        return np.concatenate([r.real, r.imag])

    sol = least_squares(res, [1.0, 2.0, 0.0])
    s = model(sol.x)
    a = np.vdot(s, meas) / np.vdot(s, s)
    corr = abs(np.vdot(s, meas)) / np.linalg.norm(s) / np.linalg.norm(meas)
    return {"lorentz_hz": float(abs(sol.x[0])), "gauss_hz": float(abs(sol.x[1])),
            "shift_hz": float(sol.x[2]), "scale": float(abs(a)), "phase": float(np.angle(a)),
            "corr": float(corr)}


def fit_timing(basis, t1_grid, b_grid):
    best = None
    for t1 in t1_grid:
        for b in b_grid:
            if TE / 2 - t1 - b < 0.5:
                continue
            ev = slaser_events(TE, t1, b)
            c = np.mean([fit_entry(basis, n, ev)["corr"] for n in REFERENCE])
            if best is None or c > best[2]:
                best = (float(t1), float(b), float(c))
    return best


def e13(x: float) -> str:
    if x == 0:
        return "  0.00000E+00"
    e = int(np.floor(np.log10(abs(x)))) + 1
    m = abs(x) / 10.0 ** e
    if round(m, 5) >= 1.0:
        m /= 10.0
        e += 1
    body = f"0.{int(round(m * 1e5)):05d}E{e:+03d}"
    return (("-" if x < 0 else " ") + body).rjust(13)


def block_lines(name: str, spectrum: np.ndarray, filraw: str, nmused_template: list[str]) -> list[str]:
    out = []
    for line in nmused_template:
        out.append(line)
    out += [" $BASIS", " ID = ' ',", f" METABO = '{name}',", " CONC =  50.,", " TRAMP =  1.,",
            " VOLUME =  1.,", " ISHIFT = 0", " $END"]
    vals = np.empty(2 * len(spectrum))
    vals[0::2], vals[1::2] = spectrum.real, spectrum.imag
    for i in range(0, len(vals), 6):
        out.append("".join(e13(v) for v in vals[i:i + 6]))
    # FILRAW is the second line of the template: replace its path
    for i, line in enumerate(out):
        if line.strip().startswith("'") and line.strip().endswith(".RAW'"):
            out[i] = f" '{filraw}'"
            break
    return out


def nmused_of(lines: list[str], name: str) -> list[str]:
    """The ``$NMUSED ... $END`` namelist that precedes metabolite ``name``."""
    idx = next(i for i, ln in enumerate(lines) if _METABO.match(ln) and _METABO.match(ln).group(1) == name)
    start = max(i for i in range(idx) if lines[i].strip().startswith("$NMUSED"))
    end = next(i for i in range(start, idx) if lines[i].strip().startswith("$END"))
    return lines[start:end + 1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("basis_in", type=Path)
    ap.add_argument("basis_out", type=Path)
    ap.add_argument("--add", default="2HG", choices=[k for k, v in FIDA.items() if v])
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--b", type=float, default=None)
    ap.add_argument("--report", type=Path, default=None, help="JSON of the matching (default: next to OUT)")
    a = ap.parse_args()

    from mrs_core.basis import read_basis
    basis = read_basis(a.basis_in)
    if a.add in basis.metabolites:
        raise SystemExit(f"{a.add} is already in {a.basis_in}")

    if a.t1 is None or a.b is None:
        t1, b, c = fit_timing(basis, np.arange(2.5, 6.01, 0.25), np.arange(4.0, 9.01, 0.5))
        print(f"fitted timing t1={t1} b={b} t3={TE / 2 - t1 - b} ms (mean corr {c:.4f})")
    else:
        t1, b = a.t1, a.b
    ev = slaser_events(TE, t1, b)

    fits = {n: fit_entry(basis, n, ev) for n in dict.fromkeys(REFERENCE + SCALE_REFERENCE)}
    for n, r in fits.items():
        print(f"  {n:5s} corr {r['corr']:.4f}  L {r['lorentz_hz']:.2f} Hz  G {r['gauss_hz']:.2f} Hz"
              f"  shift {r['shift_hz']:+.2f} Hz  scale {r['scale']:.1f}  phase {r['phase']:+.3f}")
    lw = [fits[n] for n in REFERENCE if n != "GSH"]  # GSH matches poorly (FID-A model), see report
    L = float(np.median([r["lorentz_hz"] for r in lw]))
    G = float(np.median([r["gauss_hz"] for r in lw]))
    ph = float(np.median([r["phase"] for r in fits.values()]))
    scales = [fits[n]["scale"] for n in SCALE_REFERENCE]
    s = float(np.median(scales))
    print(f"-> {a.add}: Lorentz {L:.2f} Hz, Gauss {G:.2f} Hz, phase {ph:+.3f} rad, "
          f"scale {s:.1f} (range {min(scales):.1f}-{max(scales):.1f}, "
          f"{100 * (max(scales) - min(scales)) / s:.0f} % spread)")

    sim = simulate_fid(FIDA[a.add], ev, hzppm=basis.hzppm, dwell=basis.badelt, points=basis.ndatab)
    spec = s * np.exp(1j * ph) * np.fft.fft(voigt(sim, basis.badelt, L, G))

    text = a.basis_in.read_text()
    lines = text.splitlines()
    tmpl = nmused_of(lines, "Cre")
    filraw = (f"simulated FID-A sys{FIDA[a.add]} sLASER TE{TE:g} ideal t1 {t1:g} b {b:g} ms "
              f"Voigt L{L:.2f} G{G:.2f} Hz scale {s:.0f}")
    new = block_lines(a.add, spec, filraw, tmpl)
    a.basis_out.write_text(text.rstrip("\n") + "\n" + "\n".join(new) + "\n")

    # check: originals untouched, the new entry reads back
    out = read_basis(a.basis_out)
    assert list(out.metabolites)[:-1] == list(basis.metabolites), "metabolite order changed"
    for n, m in basis.metabolites.items():
        assert np.array_equal(out.metabolites[n].spectrum, m.spectrum), n
    back = out.metabolites[a.add].spectrum
    assert np.allclose(back, spec, rtol=1e-4, atol=1e-6 * np.abs(spec).max()), "round trip"
    assert a.basis_out.read_text().startswith(text.rstrip("\n")), "prefix not byte-identical"

    report = a.report or a.basis_out.with_suffix(".match.json")
    report.write_text(json.dumps({"added": a.add, "te": TE, "t1": t1, "b": b, "t3": TE / 2 - t1 - b,
                                  "lorentz_hz": L, "gauss_hz": G, "phase": ph, "scale": s,
                                  "scale_reference": dict(zip(SCALE_REFERENCE, scales)),
                                  "fits": fits}, indent=1))
    print(f"wrote {a.basis_out} ({len(out.metabolites)} metabolites) and {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
