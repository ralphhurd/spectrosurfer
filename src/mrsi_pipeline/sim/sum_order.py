"""Does a phase correction keep LCModel's %SD honest? Before vs after a sum.

ECC multiplies a FID by a unit-modulus phase. On one FID with white noise that
cannot change the noise statistics, so per-voxel %SD should stay honest. The
calibration study found it doesn't always (per-coil ECC 0.85-0.88 per voxel,
overdiscrete 0.71-0.93, regional sums after ZF-ECC 0.56-0.89), which suggests
the cause is WHERE the correction sits relative to a summation (RH, 2026-10-11).

Two mechanisms can make a correction applied BEFORE a sum dishonest:

* **shared noise** -- if the signals summed share noise (zero-filled
  sub-voxels; coils with correlated noise), rotating each by a different phase
  decorrelates it, so the noise variance of the sum changes with time;
* **reference noise** -- if each phase is estimated from that signal's own
  noisy water, the correction carries noise correlated with the data.

The arms here apply the SAME correction at each point in the chain, with the
phase either estimated (as the recon does) or taken from the noiseless phantom
(the oracle), which removes the reference-noise mechanism and leaves only the
shared-noise one:

==========================  ====================================================
``bs_none``                 coils -> combine -> zero-fill, no ECC
``bs_after[_oracle]``       ... -> zero-fill -> ECC (after every sum)
``bs_before_interp[...]``   combine -> ECC on the acquired grid -> zero-fill
``bs_before_coil[...]``     ECC per coil -> combine -> zero-fill
==========================  ====================================================

Every step is a pipeline function (``apply_fermi``, ``kspace_to_image``,
``combine_coils``, ``zerofill_image``, ``ecc_phase``); only their order differs.
Per-coil phases use the production per-coil reference (taper), the combined
stages the smooth model, as ``mrsi-recon`` does.
"""

from __future__ import annotations

import numpy as np

SUM_ORDER_KINDS = ("bs_none",
                   "bs_after", "bs_after_oracle",
                   "bs_before_interp", "bs_before_interp_oracle",
                   "bs_before_coil", "bs_before_coil_oracle")

#: Oracle phases per setup (noiseless), computed once: id(setup) -> {stage: phase}.
_ORACLE: dict[int, dict] = {}


def _phase(fid, sw, reference):
    from ..recon.ecc import ecc_phase
    return ecc_phase(fid, sw, extrapolation="linear", reference=reference)


def _chain(setup, coil_kspace, kind, oracle=None):
    """Run the chain for ``kind``; ``oracle`` supplies phases (stage -> array)."""
    from ..recon.fermi import apply_fermi
    from ..recon.recon import combine_coils
    from ..recon.spatial import kspace_to_image, zerofill_image

    sw = 1.0 / setup.dwell
    stage = kind.replace("bs_", "").replace("_oracle", "")
    phases = {} if oracle is None else oracle

    # As the recon passes them: kt only when set.
    fermi = {"cutoff": setup.cutoff, **({} if setup.kt is None else {"kt": setup.kt})}
    images = [kspace_to_image(apply_fermi(k, **fermi)) for k in coil_kspace]
    if stage == "before_coil":
        ph = phases.get("coil") or [_phase(im, sw, "taper") for im in images]
        phases["coil"] = ph
        images = [im * np.exp(-1j * p) for im, p in zip(images, ph)]
    combined = combine_coils(iter(images), what="sum-order sim")
    if stage == "before_interp":
        ph = phases.get("acquired")
        if ph is None:
            ph = phases["acquired"] = _phase(combined, sw, "smooth")
        combined = combined * np.exp(-1j * ph)
    volume = zerofill_image(combined, setup.size)
    if stage == "after":
        ph = phases.get("zf")
        if ph is None:
            ph = phases["zf"] = _phase(volume, sw, "smooth")
        volume = volume * np.exp(-1j * ph)
    return volume, phases


def oracle_phases(setup, kind) -> dict:
    """The phases ``kind``'s chain estimates on the NOISELESS phantom."""
    key = (id(setup), kind.replace("_oracle", ""))
    if key not in _ORACLE:
        _, phases = _chain(setup, setup.phantom.kspace, kind.replace("_oracle", ""))
        _ORACLE[key] = phases
    return _ORACLE[key]


def sum_order_volume(setup, kind: str, replicate: int, sigma: float) -> np.ndarray:
    """One draw through ``kind`` (noise ``replicate``, none for -1), zero-filled."""
    if kind not in SUM_ORDER_KINDS:
        raise ValueError(f"unknown sum-order kind {kind!r}")
    if not setup.multicoil:
        raise ValueError("the sum-order arms need the multi-coil phantom (--multicoil)")
    from .multicoil import coil_noise

    k = setup.phantom.kspace
    if replicate >= 0:
        k = k + coil_noise(k.shape, setup.coils.chol, setup.reference * sigma, replicate)
    oracle = oracle_phases(setup, kind) if kind.endswith("_oracle") else None
    volume, _ = _chain(setup, k, kind, oracle)
    return volume
