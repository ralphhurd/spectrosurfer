"""Osprey-MRSI basis sets (``BASIS_*.mat``) as LCModel ``.basis`` files (RH, 2026-11-02).

FID-A's own ``io_writelcmBASIS`` (shipped with Osprey) selects metabolites by their
position in Osprey's default list, which on ``BASIS_Siemens_UnEdited_PRESS_GABA35_noMM``
wrote its first 15 entries (moiety fragments included) and dropped PCr, PCh, mI, PE, Tau
and sI. This writes the same spectra the same way (shift to 4.68 ppm, conjugate, FFT;
no MM: LCModel adds its own) for the whole-molecule entries only, under our metabolite
names, so the pipeline's sums (``Cre+PCr``, ``GPC+Pch``, ...) apply. Checked against
FID-A's output for the entries both contain (relative difference < 1e-10).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: Osprey name -> ours (slaser_30ms_37c_no_mm_pol_Oct_22.basis)
RENAME = {"Cr": "Cre", "PCh": "Pch", "mI": "MYO", "Asp": "ASP", "Asc": "ASC", "sI": "SCY"}
#: whole-molecule spectra kept from Osprey's basis (its *_only moiety parts, H2O dropped)
KEEP = ("Asc", "Asp", "Cr", "GABA", "GPC", "GSH", "Gln", "Glu", "Lac", "NAA", "NAAG", "PCh", "PCr", "PE",
        "Tau", "mI", "sI", "CrCH2")


def basis_from_osprey(mat: Path, dst: Path) -> list[str]:
    """Osprey BASIS .mat -> LCModel .basis, as FID-A io_writelcmBASIS writes it (shift to
    4.68 ppm, conjugate, FFT; no MM), with our metabolite names.

    Written here, not by io_writelcmBASIS: that selects by position in Osprey's default
    list, which on this basis gave its first 15 entries (moiety fragments included) and
    dropped PCr, PCh, mI, PE, Tau and sI.
    """
    import scipy.io
    b = scipy.io.loadmat(mat, squeeze_me=True, struct_as_record=False)["BASIS"]
    names = [str(n) for n in b.name]
    hzpppm = float(b.Bo) * 42.577
    t = np.asarray(b.t, float)
    shift = np.exp(-1j * t * (4.68 - float(b.centerFreq)) * hzpppm * 2 * np.pi)
    lines = [" $SEQPAR", f" FWHMBA = {float(b.linewidth) / hzpppm:.6f},", f" HZPPPM = {hzpppm:.6f},",
             f" ECHOT = {float(b.te):.2f},", " SEQ = 'PRESS'", " $END", " $BASIS1",
             f" IDBASI = 'Osprey {mat.stem}',", " FMTBAS = '(2E15.6)',", f" BADELT = {float(b.dwelltime):.6f},",
             f" NDATAB = {len(t)}", " $END"]
    kept = []
    for k, n in enumerate(names):
        if n not in KEEP:
            continue
        ours = "-CrCH2" if n == "CrCH2" else RENAME.get(n, n)
        spec = np.fft.fft(np.conj(np.asarray(b.fids[:, k]) * shift))
        lines += [" $NMUSED", " XTRASH = 0.00", " $END", " $BASIS", f" ID = '{ours}',", f" METABO = '{ours}',",
                  " CONC = 1.,", " TRAMP = 1.,", " VOLUME = 1.,", " ISHIFT = 0", " $END"]
        lines += [f" {v.real:.6e}  {v.imag:.6e}" for v in spec]
        kept.append(ours)
    dst.write_text("\n".join(lines) + "\n")
    return kept
