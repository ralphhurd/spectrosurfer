"""Fit one spectrum per anatomical region — the average-then-fit estimator.

Per-sub-voxel fitting answers "what is in this voxel?"; this answers "what is in
this structure?", by combining the region's sub-voxels with their tissue
fractions as weights and fitting the sum once. ``docs/recon-plan.md`` §3.7 calls
the resulting ``.PS`` the primary deliverable: a structured residual under a peak
is visible there and invisible in a table of numbers.

The two estimators are **different quantities** and will differ systematically
(§3.1): per-voxel fitting then averaging gives a *mean of ratios*, this gives a
*ratio of means*. They agree only when Cre+PCr is uniform across the region.

**Gating.** One sub-voxel set per region, not per metabolite: a combined spectrum
has no metabolite to gate on yet. Following §3.2's Kreis caveat, selection uses
only concentration-independent indicators — tissue fraction and the CRLB of the
stable reference (Cre+PCr). Gating on the CRLB of the metabolite under study
would preferentially discard exactly the cases a study is trying to detect.

Weights are written alongside as a CSV. §3.7 flags this as the irrecoverable
artefact: "which sub-voxels went into this putamen number, at what weights, and
why were the others excluded" is a question that gets asked later, and the
combination is a derived product that cannot be reconstructed from the spectrum.
"""

from __future__ import annotations

import csv
import dataclasses
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..analysis.gates import region_min
from ..io.config import Gates
from ..reporting.writer import decimals_for
from ..segmentation.structures import Segmentation
from .control import LCModelControl
from .raw import write_raw
from .runner import run_control
from .basis_names import read_tab as parse_tab
from .tab import TabResult


@dataclass
class RegionCombination:
    """One region's combined FID, and the record of how it was built."""

    region: str
    fid: np.ndarray
    mask_values: list[int]
    weights: list[float]
    #: Circular spread of the phase rotations align_phase had to apply, 0..1.
    #: 0 means the sub-voxels already agreed. Anything appreciable means the
    #: straight complex sum would have cancelled signal — report it, do not
    #: just silently fix it.
    misalignment: float = 0.0
    excluded: dict[int, str] = field(default_factory=dict)
    #: Unsuppressed water reference for absolute (water-scaled) quantification.
    #: When set, ``fit_regions`` writes a ``.H2O`` and turns on LCModel's DOWS
    #: water scaling with ``wconc``/``atth2o``/``attmet``. ``None`` (the default)
    #: leaves the fit tCr-referenced, exactly as before — MRSI regional fits and
    #: single-voxel acquisitions without a water reference are unaffected.
    water: np.ndarray | None = None
    wconc: float | None = None
    atth2o: float = 1.0
    attmet: float = 1.0

    @property
    def n_voxels(self) -> int:
        return len(self.mask_values)

    @property
    def effective_voxels(self) -> float:
        return float(sum(self.weights))

    def weights_frame(self) -> pd.DataFrame:
        """Every candidate sub-voxel: weight if used, reason if not."""
        rows = [
            {"mask_value": mv, "weight": w, "included": True, "exclude_reason": ""}
            for mv, w in zip(self.mask_values, self.weights)
        ]
        rows += [
            {"mask_value": mv, "weight": 0.0, "included": False, "exclude_reason": why}
            for mv, why in sorted(self.excluded.items())
        ]
        return pd.DataFrame(rows).sort_values("mask_value").reset_index(drop=True)


#: Spectral window the alignment is measured in, ppm. Water is excluded.
METAB_BAND_PPM = (0.5, 4.0)


def _band_value(stack: np.ndarray, sw: float, hzppm: float,
                band: tuple[float, float]) -> np.ndarray:
    """Complex sum over a ppm band, per sub-voxel."""
    points = stack.shape[-1]
    spec = np.fft.fftshift(np.fft.fft(stack, axis=-1), axes=-1)
    hz = np.fft.fftshift(np.fft.fftfreq(points, d=1.0 / sw))
    ppm = 4.7 - hz / hzppm
    keep = (ppm >= band[0]) & (ppm <= band[1])
    return spec[..., keep].sum(axis=-1)


def align_phase(stack: np.ndarray, weights: np.ndarray, *,
                sw: float | None = None, hzppm: float | None = None
                ) -> tuple[np.ndarray, float]:
    """Rotate each sub-voxel onto the weighted mean's phase before summing.

    🔑 This is a COMPLEX sum. Sub-voxels whose metabolites sit 180 deg apart
    subtract rather than add, and before T1/B1-insensitive water suppression was
    designed in, that is a thing that happens: the residual water's phase varies
    with T1 and B1, ECC transfers it onto the metabolites, and neighbouring
    sub-voxels end up out of phase with each other. On testcsi50 series 8 the
    straight sum keeps only **0.76** of the NAA it should.

    Each sub-voxel is rotated by the phase of its inner product with the
    weighted mean, so the alignment is matched-filter rather than peak-picking
    and needs no metabolite to be identified.

    ⚠️ **Rotation is RELATIVE to the mean, not to zero.** A study whose
    sub-voxels already agree gets rotations of 0 and comes out bit-for-bit
    unchanged, which is the property that makes this safe to apply by default.
    The returned misalignment is 1 - |R|, the circular spread of the rotations:
    0 when they agree, and worth reporting when it does not.
    """
    if len(stack) < 2:
        return stack, 0.0
    if not np.any((stack * weights[:, None]).sum(axis=0)):
        return stack, 0.0

    if sw and hzppm:
        # ⚠️ MEASURE ON THE METABOLITES, never the whole FID. Residual water is
        # comparable to or larger than the metabolites, so a whole-FID inner
        # product locks onto WATER -- and after ECC the water is coherent by
        # construction. Measured that way on testcsi50 series 8 it reported
        # misalignment 0.000 while the metabolite band's spread was 0.368: it
        # would have declared the study aligned and done nothing.
        value = _band_value(stack, sw, hzppm, METAB_BAND_PPM)
        reference = np.average(value, weights=weights)
        theta = np.angle(value * np.conj(reference))
    else:
        reference = (stack * weights[:, None]).sum(axis=0)
        theta = np.angle(np.einsum("ij,j->i", stack, np.conj(reference)))
    if np.allclose(theta, 0.0):
        return stack, 0.0
    aligned = stack * np.exp(-1j * theta)[:, None]
    misalignment = 1.0 - float(np.abs(np.average(np.exp(1j * theta),
                                                 weights=weights)))
    return aligned, misalignment


def combine_regions(
    fids: np.ndarray,
    segmentation: Segmentation,
    gates: Gates,
    denom_sd: pd.Series | None = None,
    *,
    sw: float | None = None,
    hzppm: float | None = None,
) -> list[RegionCombination]:
    """Tissue-weighted sum of each region's sub-voxels.

    ``fids`` is ``(n_subvoxels, n_points)`` in ``mask_value`` order (i.e. what
    :meth:`mrsi_pipeline.recon.recon.ReconResult.fids` returns). ``denom_sd`` is
    the Cre+PCr CRLB per ``mask_value``; when omitted, only the tissue gate
    applies.
    """
    fids = np.asarray(fids)
    combinations: list[RegionCombination] = []

    for region, tissue in segmentation.structures.items():
        used_mv: list[int] = []
        used_w: list[float] = []
        excluded: dict[int, str] = {}

        floor = region_min(region, gates)
        for mask_value, fraction in tissue.items():
            index = int(mask_value) - 1
            if not 0 <= index < len(fids):
                continue
            if not fraction > floor:
                continue  # not in the structure at all; not an exclusion
            if denom_sd is not None:
                sd = denom_sd.get(mask_value, np.nan)
                if not (sd < gates.denom_crlb_limit):
                    excluded[int(mask_value)] = (
                        f"Cre+PCr %SD {sd:.0f} >= {gates.denom_crlb_limit:.0f}"
                    )
                    continue
            used_mv.append(int(mask_value))
            used_w.append(float(fraction))

        if not used_mv:
            combinations.append(RegionCombination(
                region=region, fid=np.zeros(fids.shape[1], dtype=complex),
                mask_values=[], weights=[], excluded=excluded,
                misalignment=0.0))
            continue

        weights = np.array(used_w)
        stack = fids[[mv - 1 for mv in used_mv]]
        stack, misalignment = align_phase(stack, weights, sw=sw, hzppm=hzppm)
        combined = (stack * weights[:, None]).sum(axis=0) / weights.sum()
        combinations.append(RegionCombination(
            region=region, fid=combined, mask_values=used_mv,
            weights=used_w, excluded=excluded, misalignment=misalignment))

    return combinations


def _title(scan_id: str, item: RegionCombination, note: str = "") -> str:
    """Stamp the plot with what it is and what produced it (§3.7).

    LCModel prints TITLE at the top of the page, so every sheet is
    self-documenting — which matters when a plot outlives the run that made it.
    """
    text = (f"{scan_id} {item.region} n={item.n_voxels} "
            f"eff={item.effective_voxels:.2f}")
    if note:
        text = f"{text} {note}"
    return text.replace("'", "")[:120]


def fit_regions(
    combinations: list[RegionCombination],
    template: LCModelControl,
    out_dir: str | Path,
    *,
    scan_id: str = "scan",
    binary: str | Path | None = None,
    note: str = "",
    render: bool = True,
    dpi: int = 150,
    workers: int = 1,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, TabResult]:
    """Fit each region and write ``.RAW``/``.CONTROL``/``.tab``/``.csv``/``.PS``.

    Unlike the per-sub-voxel path, plotting is **on**: the regional plot is the
    artefact worth looking at, and it is the diagnostic for whether the
    combination worked — imperfect alignment shows as structured residual under
    the peaks rather than as a worse CRLB (§3.7).

    Rendering to PNG is best-effort: a missing Ghostscript leaves the ``.PS``
    files rather than failing a run that has already done the expensive part.

    ``progress`` is called ``(done, total, region)`` after each region.

    ``workers`` > 1 fits regions concurrently. As with the per-sub-voxel grid,
    regions are independent — distinct file stems, and each LCModel run gets its
    own scratch directory — so results do not depend on it. Regions are a third
    of a run's wall clock and there are only a handful of them, so one thread
    each is the usual choice.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fittable = [c for c in combinations if c.n_voxels > 0]

    def work(item: RegionCombination) -> tuple[str, TabResult]:
        stem = f"{scan_id}_{item.region}"
        raw = write_raw(out_dir / f"{stem}.RAW", item.fid, stem)
        water_kw: dict = {}
        if item.water is not None:
            # Absolute water scaling: an unsuppressed reference alongside the
            # metabolite RAW turns on LCModel's DOWS. wconc/atth2o carry the
            # tissue-water content and water relaxation; attmet stays 1 (the
            # per-metabolite T2 correction is applied to the output, not here).
            h2o = write_raw(out_dir / f"{stem}.H2O", item.water, stem)
            water_kw = dict(filh2o=h2o, wconc=item.wconc,
                            atth2o=item.atth2o, attmet=item.attmet)
        control = dataclasses.replace(
            template,
            raw=raw,
            tab=out_dir / f"{stem}.tab",
            csv=out_dir / f"{stem}.csv",
            ps=out_dir / f"{stem}.PS",
            title=_title(scan_id, item, note),
            **water_kw,
        )
        control.write(out_dir / f"{stem}.CONTROL")
        run_control(control, binary=binary)
        result = parse_tab(control.tab)

        item.weights_frame().to_csv(out_dir / f"{stem}_weights.csv", index=False)

        if render:
            try:
                from .plots import ps_to_pdf, ps_to_png

                ps_to_png(control.ps, out_dir / f"{stem}.png", dpi=dpi)
                ps_to_pdf(control.ps, out_dir / f"{stem}.pdf")
            except Exception:
                pass  # .PS is still there; previews are a convenience
        return item.region, result

    results: dict[str, TabResult] = {}

    def collect(pairs) -> None:
        for done, (region, result) in enumerate(pairs, start=1):
            results[region] = result
            if progress:
                progress(done, len(fittable), region)

    # ``map`` submits everything at once but yields in submission order, so the
    # dict follows the caller's region order however the threads interleave —
    # the summary frame and the manifest must not reshuffle with the worker
    # count — while progress still arrives during the run rather than after it.
    if workers > 1 and len(fittable) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(fittable))) as pool:
            collect(pool.map(work, fittable))
    else:
        collect(work(item) for item in fittable)

    return results


#: Composition columns, in output order: ``<class>_frac`` per tissue class.
TISSUE_CLASSES = ("gm", "wm", "csf")


def region_tissue(item: RegionCombination, tissue: dict[str, pd.Series]) -> dict[str, float]:
    """``{gm_frac, wm_frac, csf_frac}`` of the sub-voxels a regional fit used.

    Weighted exactly as the spectra were combined (``sum w*f / sum w`` over the
    region's mask_values), so it is the composition of the fitted spectrum, not
    of the anatomical label. NaN for a class with no percentages file (CSF
    before re-projection) or a region that used no sub-voxels.
    """
    out = {}
    w = np.asarray(item.weights, float)
    for cls in TISSUE_CLASSES:
        series = tissue.get(cls)
        if series is None or not len(w) or w.sum() <= 0:
            out[f"{cls}_frac"] = np.nan
            continue
        f = series.reindex(item.mask_values).to_numpy(float)
        out[f"{cls}_frac"] = round(float(np.dot(w, f) / w.sum()), 3)
    return out


def summary_frame(
    combinations: list[RegionCombination],
    results: dict[str, TabResult],
    metabolites: list[str] | None = None,
    tissue: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Per-region fit results, suffixed ``_af`` per §3.3.

    Suffixes rather than a ``method`` column: a method column doubles the row
    count, and any existing consumer doing a groupby without filtering would
    silently double-count. With ``tissue`` (``Segmentation.tissue``) each row
    also carries its region's ``gm_frac`` / ``wm_frac`` / ``csf_frac``
    (:func:`region_tissue`); without it the frame is exactly as before.
    """
    by_region = {c.region: c for c in combinations}
    rows: list[dict] = []
    for region, tab in results.items():
        item = by_region[region]
        comp = region_tissue(item, tissue) if tissue is not None else {}
        table = tab.by_metabolite()
        names = metabolites or tab.metabolites
        for metabolite in names:
            entry = table.get(metabolite)
            if entry is None:
                continue
            rows.append({
                "structure": region,
                "metabolite": metabolite,
                "ratio_af": entry.ratio,
                "crlb_af": entry.pct_sd,
                "fwhm_af": tab.fwhm_ppm,
                "snr_af": tab.snr,
                "n_voxels": item.n_voxels,
                "effective_voxels": item.effective_voxels,
                **comp,
            })
    return pd.DataFrame(rows)


def write_manifest(path: str | Path, combinations, results) -> Path:
    """One row per region: what went in, and what came out."""
    path = Path(path)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        # Knot count and alphaB/S travel with every regional fit: a change in
        # baseline parameterisation moves concentrations ~7% on this data, so a
        # comparison that does not record it cannot tell a branch flip from a
        # real effect. RH's single-voxel bias study found the same.
        writer.writerow(["region", "n_voxels", "effective_voxels", "excluded",
                         "fwhm_ppm", "snr", "n_knots", "alpha_b", "alpha_s"])
        for item in combinations:
            tab = results.get(item.region)
            writer.writerow([
                item.region, item.n_voxels,
                f"{item.effective_voxels:.{decimals_for('effective_voxels')}f}",
                len(item.excluded),
                "" if tab is None else f"{tab.fwhm_ppm:.3f}",
                "" if tab is None else f"{tab.snr:.0f}",
                "" if tab is None or tab.n_knots is None else tab.n_knots,
                "" if tab is None else f"{tab.alpha_b:.2e}",
                "" if tab is None else f"{tab.alpha_s:.2e}",
            ])
    return path
