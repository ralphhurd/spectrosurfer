"""Shot-to-shot residual-water phase in the existing SVS, by region.

Helms & Piringer (MRM 2001;46:395) showed the residual water's phase swings
with the cardiac cycle (up to 40 deg) and that CSF moving against the tissue
spoils it as a reference. Greitz (Neuroradiology 1992;34:370) puts the motion
in the deep grey matter and brainstem, with fast CSF in the Sylvian fissure and
aqueduct, and almost none in the cortical periphery. The GE SVS P-files keep
every average (196 suppressed frames), so the effect can be measured in data we
already have: per-shot phase and frequency of each frame's residual water,
thalamus and insula against ACC / PCC / DLPFC.

No PPU was recorded and TR 2 s aliases the cardiac cycle, so this measures the
SCATTER, not its cardiac phase:

* ``phase_sd``   -- per-shot zero-order water phase, detrended (quadratic in
  shot number, which removes drift), SD in degrees;
* ``noise_sd``   -- the phase SD that thermal noise alone gives at this water
  amplitude (measured on the frame's own off-resonance noise);
* ``excess_sd``  -- sqrt(phase_sd² - noise_sd²): what is physiological;
* ``freq_sd``    -- per-shot water frequency (2-40 ms), detrended, Hz;
* ``amp_cv``     -- the residual water's amplitude CV across shots.

    uv run --extra imaging python scripts/csf_null/svs_shot_phase.py
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np

GUI = Path.home() / "Desktop/GUI_output"
DATA = Path.home() / "Desktop/MRS_data/cni/spectrowips"
OUT = Path.home() / "Desktop/csf_null_work/svs_shot_phase.csv"
#: Rejected spectral studies (inverted water reference): [[rejected-studies]].
#: testcsi49 added 2026-10-27 (RH): MRSI FOV 240 mm, not 140 / 160 for its 14x14 / 16x16 arrays.
REJECTED = {"testcsi23", "testcsi38", "testcsi48", "testcsi49", "testcsi50"}
REGION_RE = [("thalamus", r"Thalamus"), ("insula", r"Insula"), ("acc", r"\bACC\b"),
             ("pcc", r"\bPCC\b"), ("dlpfc", r"DLPFC"), ("bg_chess", r"\bBG\b.*CHESS"),
             ("hippo", r"[Hh]ippo")]
PHASE_PTS = (2, 100)        # 0.4-20 ms: where the residual water dominates
FREQ_PTS = (10, 200)        # 2-40 ms


def region_of(desc: str) -> str | None:
    for name, pat in REGION_RE:
        if re.search(pat, desc):
            return name
    return None


def frames_combined(pfile: Path):
    """Coil-combined suppressed averages (n, t) and the mean water reference."""
    from mrsi_pipeline.svs.pfile import read_coil_frames, read_svs_layout

    lay = read_svs_layout(pfile)
    acc = None
    for c in range(lay.n_coils):
        fr = read_coil_frames(pfile, c, lay)
        water, met = fr[:lay.n_water], fr[lay.n_water:]
        # Weight and phase-align each coil on its unsuppressed water (the
        # SVS recon's convention, the robust reference), then sum.
        w = np.conj(water[:, 2].mean()) if lay.n_water else np.conj(met[:, 2].mean())
        acc = met * w if acc is None else acc + met * w
    return acc, lay


def shot_metrics(frames: np.ndarray, sw: float) -> dict:
    from mrsi_pipeline.recon.ecc import water_reference

    W = water_reference(frames, sw, shape="taper")
    a, b = PHASE_PTS
    ref = W[:, a:b].mean(axis=0)
    proj = (W[:, a:b] * np.conj(ref)).sum(axis=1)
    phase = np.unwrap(np.angle(proj))
    fa, fb = FREQ_PTS
    lag = (W[:, fa + 1:fb] * np.conj(W[:, fa:fb - 1])).sum(axis=1)
    freq = np.angle(lag) * sw / (2 * np.pi)
    amp = np.abs(W[:, a:b]).mean(axis=1)
    n = np.arange(len(phase))

    def detrend(x):
        return x - np.polyval(np.polyfit(n, x, 2), n)

    # Thermal phase noise of the projection estimator: noise of W (low-passed
    # frame noise) against the reference's energy. The frame noise comes from
    # its own off-resonance tail (last 25 % of the FID, past the water).
    tail = frames[:, -frames.shape[1] // 4:]
    sigma = np.sqrt(np.mean(np.abs(tail - tail.mean(axis=0)) ** 2) / 2)
    rng = np.random.default_rng(0)
    probe = sigma * (rng.normal(size=(8, frames.shape[1])) + 1j * rng.normal(size=(8, frames.shape[1])))
    sigma_w = np.sqrt(np.mean(np.abs(water_reference(probe, sw, shape="taper")[:, a:b]) ** 2) / 2)
    noise_rad = sigma_w * np.sqrt(np.sum(np.abs(ref) ** 2)) / np.sum(np.abs(ref) ** 2)
    phase_sd = float(np.degrees(detrend(phase).std()))
    noise_sd = float(np.degrees(noise_rad))
    return dict(n_shots=len(phase), phase_sd=phase_sd, noise_sd=noise_sd,
                excess_sd=float(np.sqrt(max(phase_sd ** 2 - noise_sd ** 2, 0.0))),
                diff_sd=float(np.degrees(np.diff(phase).std() / np.sqrt(2))),
                freq_sd=float(detrend(freq).std()),
                amp_cv=float(amp.std() / amp.mean()),
                water_snr=float(np.abs(ref).mean() / sigma_w) if sigma_w else float("nan"))


def composition(study: str, structure: str) -> dict:
    path = GUI / f"{study}_{structure}_composition.csv"
    if not path.exists():
        return {}
    out = {}
    for r in csv.reader(open(path)):
        if len(r) == 2:
            try:
                out[r[0]] = float(r[1])
            except ValueError:
                pass
    return out


def run() -> list[dict]:
    from mrsi_pipeline.io.sources import resolve_data_dir
    from mrsi_pipeline.svs.cli import discover_svs
    from mrsi_pipeline.svs.pfile import read_svs_layout

    rows = []
    for vox in sorted(GUI.glob("testcsi*_svs_voxels.csv")):
        study = vox.name.split("_")[0]
        if study in REJECTED or not (DATA / study).exists():
            continue
        desc = {r["structure"]: r["series_desc"] for r in csv.DictReader(open(vox))}
        try:
            _, staged, _ = resolve_data_dir(DATA / study)
        except Exception as exc:              # noqa: BLE001 -- report and move on
            print(f"# {study}: {exc}", file=sys.stderr)
            continue
        for series, pfile in discover_svs(staged):
            structure = f"svs{series}"
            region = region_of(desc.get(structure, ""))
            if region is None:
                continue
            frames, lay = frames_combined(pfile)
            m = shot_metrics(frames, lay.spectral_width)
            comp = composition(study, structure)
            rows.append(dict(study=study, structure=structure, region=region,
                             desc=desc[structure], csf=comp.get("csf", float("nan")),
                             csf_vent=comp.get("csf_ventricular", float("nan")), **m))
            print(f"  {study:10s} {structure:7s} {region:9s} phase {m['phase_sd']:5.2f}° "
                  f"(noise {m['noise_sd']:4.2f}, excess {m['excess_sd']:5.2f}) "
                  f"freq {m['freq_sd']:.2f} Hz  amp CV {m['amp_cv']:.3f}  "
                  f"CSF {comp.get('csf', float('nan')):.2f}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}")
    return rows


def summarise(rows: list[dict]) -> None:
    from scipy import stats

    print("\nregion      n   excess phase SD (deg)   freq SD (Hz)   amp CV    CSF    noise SD")
    for reg in ("thalamus", "insula", "bg_chess", "hippo", "acc", "pcc", "dlpfc"):
        r = [x for x in rows if x["region"] == reg]
        if not r:
            continue
        g = lambda k: np.array([x[k] for x in r])                # noqa: E731
        print(f"  {reg:9s} {len(r):3d}   {np.median(g('excess_sd')):5.2f} "
              f"[{np.percentile(g('excess_sd'), 25):.2f}-{np.percentile(g('excess_sd'), 75):.2f}]"
              f"          {np.median(g('freq_sd')):.3f}        {np.median(g('amp_cv')):.3f}   "
              f"{np.nanmedian(g('csf')):.2f}   {np.median(g('noise_sd')):.2f}")
    deep = [x["excess_sd"] for x in rows if x["region"] in ("thalamus", "insula")]
    cort = [x["excess_sd"] for x in rows if x["region"] in ("acc", "pcc", "dlpfc")]
    if deep and cort:
        u = stats.mannwhitneyu(deep, cort)
        print(f"\nthalamus+insula vs ACC+PCC+DLPFC excess phase SD: median {np.median(deep):.2f} "
              f"vs {np.median(cort):.2f} deg, Mann-Whitney p = {u.pvalue:.2g}")
    ok = [x for x in rows if np.isfinite(x["csf"])]
    if len(ok) > 5:
        rho = stats.spearmanr([x["csf"] for x in ok], [x["excess_sd"] for x in ok])
        print(f"excess phase SD vs voxel CSF fraction (all regions): Spearman rho "
              f"{rho.statistic:+.2f}, p = {rho.pvalue:.2g} (n = {len(ok)})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarise":
        rows = [{k: (float(v) if k not in ("study", "structure", "region", "desc") else v)
                 for k, v in r.items()} for r in csv.DictReader(open(OUT))]
    else:
        rows = run()
    summarise(rows)
