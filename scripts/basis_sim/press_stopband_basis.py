"""A GE PRESS TE 35 LCModel basis with the water-suppression stopband (RH, 2026-11-11).

an outside PRESSCSI TE 35 session fitted with the stock LCModel PRESS
TE 35 basis need a large -CrCH2 term (0.25-0.45 of tCr; ~0 in our sLASER studies).
RH's reading: CHESS saturates a band wide enough to take signal from 3.9-4.1 ppm (the
Cr CH2 at 3.91, mI 4.05, ...), which no basis models. This simulates one that does.

* Spin systems: FID-A's ``spinSystems.mat`` (Govindaraju et al.), every metabolite the
  stock basis has plus PCr, GSH, Gly, PE.
* PRESS with ideal pulses: 90x - TE1/2 - 180y - (TE1+TE2)/2 - 180y - TE2/2 - acquire,
  density-matrix evolution under the full strong-coupling Hamiltonian at B0 from the
  data (HZPPPM 127.722).
* The stopband acts before excitation, on each spin's longitudinal magnetization: the
  initial density matrix is sum_i a(delta_i) Iz_i. The signal is linear in it, so each
  spin is simulated once (per TE1) and any stopband is a weighted sum:
  a(delta) = 1 - exp(-ln2 * (2 |delta - 4.68| * HZPPPM / W)^4), i.e. 50 % saturation at
  |offset| = W/2 Hz, flat inside (a super-Gaussian, a stand-in for the unknown CHESS
  profile).
* Written in LCModel basis format under OUR names (Cre, PCr, GPC, Pch, MYO, Gly ...),
  so the usual sums form; fit it with CHOMIT='-CrCH2' (the stopband models that loss).

Usage:
    uv run python scripts/basis_sim/press_stopband_basis.py OUT_DIR --te1 14 --width 200 [--width 0 ...]
"""
from __future__ import annotations

import argparse
import functools
from pathlib import Path

import numpy as np

SPIN_SYSTEMS = Path.home() / "Desktop/FID-A/simulationTools/metabolites/spinSystems.mat"
HZPPPM = 127.722099          # that session's ps_mps_freq
SW, N = 5000.0, 4096         # basis sampling (data: 5000 Hz, 2048 points)
TE = 35.0
WATER = 4.68
LW_HZ = 1.0                  # basis Lorentzian linewidth
#: FID-A system -> our basis name
METABS = {"Ala": "Ala", "Asp": "Asp", "Cr": "Cre", "PCr": "PCr", "GABA": "GABA", "Glc": "Glc",
          "Gln": "Gln", "Glu": "Glu", "GPC": "GPC", "PCh": "Pch", "GSH": "GSH", "Gly": "Gly",
          "Ins": "MYO", "Lac": "Lac", "NAA": "NAA", "NAAG": "NAAG", "PE": "PE", "Scyllo": "Scyllo",
          "Tau": "Tau"}


def _spin_ops(n):
    sx = np.array([[0, .5], [.5, 0]], complex); sy = np.array([[0, -.5j], [.5j, 0]]); sz = np.diag([.5, -.5]).astype(complex)
    eye = np.eye(2)

    def op(single, k):
        out = np.array([[1.0 + 0j]])
        for j in range(n):
            out = np.kron(out, single if j == k else eye)
        return out
    return [op(sx, k) for k in range(n)], [op(sy, k) for k in range(n)], [op(sz, k) for k in range(n)]


def _subsystems(name):
    import scipy.io
    m = scipy.io.loadmat(SPIN_SYSTEMS, squeeze_me=True, struct_as_record=False)
    s = m[f"sys{name}"]
    return list(s) if isinstance(s, np.ndarray) else [s]


def simulate_per_spin(name: str, te1: float) -> tuple[np.ndarray, np.ndarray]:
    """(shifts_ppm [n_spins], fids [n_spins, N]): the PRESS signal from each spin's own
    initial z magnetization, scaled by its subsystem's scaleFactor, in our convention
    (frequency f = (4.68 - delta) * HZPPPM, so NAA sits at +f)."""
    te2 = TE - te1
    t = np.arange(N) / SW
    shifts, fids = [], []
    for sysk in _subsystems(name):
        cs = np.atleast_1d(np.asarray(sysk.shifts, float))
        J = np.atleast_2d(np.asarray(sysk.J, float))
        n = len(cs)
        Ix, Iy, Iz = _spin_ops(n)
        # FID-A marks heteronuclei (the 31P of GPC / PCh / PE) with shifts of 40 or 100 ppm:
        # coupled to the protons (weakly: J Iz Iz), but never pulsed or detected
        proton = cs < 20
        w = 2 * np.pi * (WATER - cs) * HZPPPM          # rad/s
        H = sum(w[k] * Iz[k] for k in range(n) if proton[k])
        for a in range(n):
            for b in range(a + 1, n):
                jab = J[a, b] if J[a, b] else J[b, a]
                if not jab:
                    continue
                if proton[a] and proton[b]:
                    H = H + 2 * np.pi * jab * (Ix[a] @ Ix[b] + Iy[a] @ Iy[b] + Iz[a] @ Iz[b])
                else:
                    H = H + 2 * np.pi * jab * (Iz[a] @ Iz[b])
        E, V = np.linalg.eigh(H)

        def U(tau):
            return (V * np.exp(-1j * E * tau)) @ V.conj().T
        Fx = sum(Ix[k] for k in range(n) if proton[k]); Fy = sum(Iy[k] for k in range(n) if proton[k])
        Rx90 = _expm(-1j * np.pi / 2 * Fx)
        Ry180 = _expm(-1j * np.pi * Fy)
        U1, U2, U3 = U(te1 / 2000), U((te1 + te2) / 2000), U(te2 / 2000)
        seq = U3 @ Ry180 @ U2 @ Ry180 @ U1 @ Rx90
        Fm = V.conj().T @ (Fx - 1j * Fy) @ V           # detection operator in the eigenbasis
        dE = E[:, None] - E[None, :]
        decay = np.exp(-np.pi * LW_HZ * t)
        # Tr over the 2^n space grows with n: normalise so each proton gives 0.5
        scale = float(np.atleast_1d(sysk.scaleFactor)[0]) / 2 ** (n - 1)
        for k in range(n):
            if not proton[k]:
                continue
            rho = seq @ Iz[k] @ seq.conj().T
            r = V.conj().T @ rho @ V
            amp = r * Fm.T                               # Tr(rho(t) F-) = sum_kl r_kl F-_lk e^{-i dE_kl t}
            nz = np.abs(amp) > 1e-12
            fid = (amp[nz][:, None] * np.exp(-1j * dE[nz][:, None] * t[None, :])).sum(0)
            fids.append(scale * fid * decay)
            shifts.append(cs[k])
    return np.asarray(shifts), np.asarray(fids)


def _expm(A):
    w, v = np.linalg.eig(A)
    return (v * np.exp(w)) @ np.linalg.inv(v)


def attenuation(shifts_ppm, width_hz: float):
    if width_hz <= 0:
        return np.ones_like(shifts_ppm)
    off = np.abs(shifts_ppm - WATER) * HZPPPM
    return 1 - np.exp(-np.log(2) * (2 * off / width_hz) ** 4)


@functools.lru_cache(maxsize=None)
def _cached(name, te1):
    return simulate_per_spin(name, te1)


def metabolite_fid(name: str, te1: float, width_hz: float) -> np.ndarray:
    shifts, fids = _cached(name, te1)
    return (attenuation(shifts, width_hz)[:, None] * fids).sum(0)


def global_phase(te1: float) -> complex:
    """The phase that makes a singlet's (Cr CH3) FID start real and positive; ideal
    pulses give every metabolite the same one."""
    shifts, fids = _cached("Cr", te1)
    f0 = fids[np.argmin(np.abs(shifts - 3.027))][0]
    return np.conj(f0) / abs(f0)


def write_basis(path: Path, te1: float, width_hz: float, sign: int = 1) -> list[str]:
    """LCModel basis: each entry the FFT of our-convention FID (``sign=-1``: conjugated)."""
    ph = global_phase(te1)
    lines = [" $SEQPAR", f" FWHMBA = {LW_HZ / HZPPPM:.6f},", f" HZPPPM = {HZPPPM:.6f},",
             f" ECHOT = {TE:.2f},", " SEQ = 'PRESS'", " $END", " $BASIS1",
             f" IDBASI = 'SpectroSurfer GE PRESS TE{TE:g} TE1 {te1:g} stopband {width_hz:g} Hz',",
             " FMTBAS = '(2E15.6)',", f" BADELT = {1 / SW:.6f},", f" NDATAB = {N}", " $END"]
    names = []
    for sysname, ours in METABS.items():
        fid = metabolite_fid(sysname, te1, width_hz) * ph
        if sign < 0:
            fid = np.conj(fid)
        spec = np.fft.fft(fid)
        lines += [" $NMUSED", " XTRASH = 0.00", " $END", " $BASIS", f" ID = '{ours}',", f" METABO = '{ours}',",
                  " CONC = 1.,", " TRAMP = 1.,", " VOLUME = 1.,", " ISHIFT = 0", " $END"]
        lines += [f" {v.real:.6e}  {v.imag:.6e}" for v in spec]
        names.append(ours)
    path.write_text("\n".join(lines) + "\n")
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--te1", type=float, nargs="+", default=[14.0])
    ap.add_argument("--width", type=float, nargs="+", default=[0.0])
    ap.add_argument("--sign", type=int, default=1)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for te1 in a.te1:
        for w in a.width:
            p = a.out_dir / f"ge_press_te35_te1_{te1:g}_stop{w:g}.basis"
            write_basis(p, te1, w, a.sign)
            print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
