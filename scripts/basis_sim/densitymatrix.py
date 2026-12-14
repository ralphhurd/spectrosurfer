"""Density-matrix simulation of ideal-pulse spin echoes from FID-A spin systems.

A generic core for the basis scripts in this folder: a sequence is a 90x excitation
followed by a list of ``(delay_ms, pulse)`` events, each pulse an ideal 180 about y,
then acquisition. That covers PRESS (two refocusing pulses) and sLASER with ideal
refocusing (four: each AFP pair acts as two 180s).

Conventions (match :mod:`press_stopband_basis` and the LCModel basis files here):

* the frequency of a spin at ``delta`` ppm is ``f = (water - delta) * hzppm``, so with
  ``spectrum = fft(fid)`` a metabolite sits at ``ppm = water - f / hzppm``;
* each proton contributes 0.5 to the first point of a fully refocused singlet before any
  ``scaleFactor`` (FID-A's sub-system weighting);
* FID-A marks heteronuclei (31P in GPC / PCh / PE) with shifts >= 20 ppm: they couple
  weakly to the protons and are never pulsed or detected.

Usage from another script::

    from densitymatrix import simulate_fid, slaser_events
    fid = simulate_fid("bHG", slaser_events(te=30, t1=3.75, b=7.5), hzppm=127.765,
                       dwell=1e-4, points=16384)
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

SPIN_SYSTEMS = Path.home() / "Desktop/FID-A/simulationTools/metabolites/spinSystems.mat"


@functools.lru_cache(maxsize=1)
def _spin_mat():
    import scipy.io
    return scipy.io.loadmat(SPIN_SYSTEMS, squeeze_me=True, struct_as_record=False)


def subsystems(name: str) -> list:
    """FID-A ``sys<name>`` as a list of sub-systems (shifts, J, scaleFactor)."""
    s = _spin_mat()[f"sys{name}"]
    return list(s) if isinstance(s, np.ndarray) else [s]


def _spin_ops(n: int):
    sx = np.array([[0, .5], [.5, 0]], complex)
    sy = np.array([[0, -.5j], [.5j, 0]])
    sz = np.diag([.5, -.5]).astype(complex)
    eye = np.eye(2)

    def op(single, k):
        out = np.array([[1.0 + 0j]])
        for j in range(n):
            out = np.kron(out, single if j == k else eye)
        return out
    return ([op(sx, k) for k in range(n)], [op(sy, k) for k in range(n)],
            [op(sz, k) for k in range(n)])


def _expm_herm(A: np.ndarray) -> np.ndarray:
    """exp(-i A) for Hermitian A."""
    w, v = np.linalg.eigh(A)
    return (v * np.exp(-1j * w)) @ v.conj().T


def slaser_events(te: float, t1: float, b: float) -> list[tuple[float, str]]:
    """Ideal-pulse sLASER: 90x - t1 - 180 - a - 180 - b - 180 - a - 180 - t3 - acquire.

    The two AFP pairs are symmetric (equal spacing ``a`` inside each pair). The echo
    condition (chemical shift refocused at acquisition) is ``t1 - a + b - a + t3 = 0``
    and ``TE = t1 + 2a + b + t3``, which fixes ``a = TE / 4`` and
    ``t3 = TE / 2 - t1 - b``. ``t1`` and ``b`` are the free timings, in ms.
    """
    a = te / 4.0
    t3 = te / 2.0 - t1 - b
    if min(t1, b, t3) < 0:
        raise ValueError(f"impossible sLASER timing t1={t1} b={b} -> t3={t3}")
    return [(t1, "180"), (a, "180"), (b, "180"), (a, "180"), (t3, "acq")]


def press_events(te: float, te1: float) -> list[tuple[float, str]]:
    """Ideal-pulse PRESS: 90x - TE1/2 - 180 - (TE1+TE2)/2 - 180 - TE2/2 - acquire."""
    te2 = te - te1
    return [(te1 / 2, "180"), ((te1 + te2) / 2, "180"), (te2 / 2, "acq")]


def simulate_fid(name: str, events: list[tuple[float, str]], *, hzppm: float,
                 dwell: float, points: int, water: float = 4.65,
                 lw_hz: float = 0.0) -> np.ndarray:
    """The complex FID of metabolite ``name`` after ``events``.

    Full strong-coupling Hamiltonian; ideal pulses applied as rotations of the proton
    subspace. ``lw_hz`` adds a Lorentzian (0 = none; broaden afterwards instead).
    """
    t = np.arange(points) * dwell
    total = np.zeros(points, complex)
    for sysk in subsystems(name):
        cs = np.atleast_1d(np.asarray(sysk.shifts, float))
        J = np.atleast_2d(np.asarray(sysk.J, float))
        n = len(cs)
        Ix, Iy, Iz = _spin_ops(n)
        proton = cs < 20
        w = 2 * np.pi * (water - cs) * hzppm
        H = sum(w[k] * Iz[k] for k in range(n) if proton[k])
        for i in range(n):
            for j in range(i + 1, n):
                jij = J[i, j] if J[i, j] else J[j, i]
                if not jij:
                    continue
                if proton[i] and proton[j]:
                    H = H + 2 * np.pi * jij * (Ix[i] @ Ix[j] + Iy[i] @ Iy[j] + Iz[i] @ Iz[j])
                else:
                    H = H + 2 * np.pi * jij * (Iz[i] @ Iz[j])
        E, V = np.linalg.eigh(H)

        def U(tau_ms):
            return (V * np.exp(-1j * E * tau_ms / 1000.0)) @ V.conj().T
        Fx = sum(Ix[k] for k in range(n) if proton[k])
        Fy = sum(Iy[k] for k in range(n) if proton[k])
        Fz = sum(Iz[k] for k in range(n) if proton[k])
        rho = Fz
        R90 = _expm_herm(np.pi / 2 * Fx)
        R180 = _expm_herm(np.pi * Fy)
        rho = R90 @ rho @ R90.conj().T
        for delay, pulse in events:
            u = U(delay)
            rho = u @ rho @ u.conj().T
            if pulse == "180":
                rho = R180 @ rho @ R180.conj().T
        r = V.conj().T @ rho @ V
        Fm = V.conj().T @ (Fx - 1j * Fy) @ V
        dE = E[:, None] - E[None, :]
        amp = r * Fm.T
        nz = np.abs(amp) > 1e-12
        fid = (amp[nz][:, None] * np.exp(-1j * dE[nz][:, None] * t[None, :])).sum(0)
        scale = float(np.atleast_1d(sysk.scaleFactor)[0]) / 2 ** (n - 1)
        total += scale * fid
    # Tr(rho(t) F-) rotates at -f; conjugate so a spin at delta sits at +f, i.e. at
    # ppm = water - f / hzppm in fft(fid), the LCModel basis-file convention here.
    total = np.conj(total)
    if lw_hz:
        total *= np.exp(-np.pi * lw_hz * t)
    return total


def voigt(fid: np.ndarray, dwell: float, lorentz_hz: float, gauss_hz: float,
          shift_hz: float = 0.0, phase_rad: float = 0.0) -> np.ndarray:
    """Apply a Voigt (Lorentzian FWHM ``lorentz_hz`` x Gaussian FWHM ``gauss_hz``),
    a frequency shift and a zero-order phase to a FID."""
    t = np.arange(len(fid)) * dwell
    env = np.exp(-np.pi * lorentz_hz * t) * np.exp(-(np.pi * gauss_hz * t) ** 2 / (4 * np.log(2)))
    return fid * env * np.exp(1j * (2 * np.pi * shift_hz * t + phase_rad))
