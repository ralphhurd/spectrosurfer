"""The simulated 7x7 spectra behind the non-metabolite background study.

For each background — testcsi53's own and the three swapped in with
``--composite-from`` (25_14 acc, 25_14 wm75, 34_9 wm75) — and each linewidth
(0.03 ppm at centre-voxel S/N 16, 0.05 ppm at S/N 8, the two lock-down
conditions), one noise draw of the default recon's (per-coil ECC + smooth ZF-ECC,
32 coils) 7x7 sum, with the noiseless sum and its non-metabolite part
(spline + MM + lipid) overlaid. The noise sigma is each run's own (its
manifest), so these are the spectra LCModel fitted.

The non-metabolite trace is the noiseless full phantom minus a noiseless
metabolites-only phantom through the same recon; the water and so every phase
correction are identical in the two.

    uv run python scripts/multicoil/truth_spectra.py
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mrsi_pipeline.recon.cli import _default_basis  # noqa: E402
from mrsi_pipeline.sim import calibration as cal  # noqa: E402
from mrsi_pipeline.sim.basis import read_basis  # noqa: E402
from mrsi_pipeline.sim.coord import read_coord  # noqa: E402
from mrsi_pipeline.sim.truth import composite_from, truth_from_coord  # noqa: E402

TRUTH = Path.home() / "Desktop" / "truth"
SIM = Path.home() / "Desktop" / "sim_calibration"
TEMPLATE = Path.home() / "Desktop" / "mrsi_data" / "testcsi_test"
OUT = Path("reports") / "figures"
POINTS, SW, HZPPM = 4096, 5000.0, 127.798625
KIND, EST, DRAW = "mc_default", "sum7x7", 0

BACKGROUNDS = {  # label -> (donor COORD or None, run dir for lw030 / lw050)
    "testcsi53 own (subcortical)": (None, "lockdown/t53_{c}"),
    "25_14 acc": ("testcsi25_14_acc", "nonmetab/t53_comp_25_14_acc_{c}"),
    "25_14 wm75": ("testcsi25_14_wm75", "nonmetab/t53_comp_25_14_wm75_{c}"),
    "34_9 wm75": ("testcsi34_9_wm75", "nonmetab/t53_comp_34_9_wm75_{c}"),
}
CONDITIONS = (("lw030_snr16", 0.03, "0.03 ppm, centre-voxel S/N 16"),
              ("lw050_snr8", 0.05, "0.05 ppm, centre-voxel S/N 8"))


def multicoil():
    from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
    from mrsi_pipeline.io.config import discover_pfile
    from mrsi_pipeline.recon.pfile_data import read_layout
    from mrsi_pipeline.sim.multicoil import coil_model

    template = Path(discover_pfile(TEMPLATE))
    coils = coil_model(template, cache=SIM / "lockdown" / f"coil_model_{template.stem}.npz")
    return dict(coils=coils, layout=read_layout(template),
                geometry=read_mrsi_geometry(template), coil_freq_sd_hz=0.25)


def spectrum(fid):
    return np.fft.fftshift(np.fft.fft(fid))


def main() -> None:
    basis = read_basis(_default_basis().expanduser())
    base = truth_from_coord(read_coord(TRUTH / "testcsi53_sum.COORD"))
    mc = multicoil()
    freqs = np.fft.fftshift(np.fft.fftfreq(POINTS, 1.0 / SW))
    ppm = 4.7 - freqs / HZPPM
    window = (ppm >= 0.1) & (ppm <= 4.3)
    naa = (ppm > 1.95) & (ppm < 2.08)
    tail = (ppm > -2.0) & (ppm < -0.5)

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(BACKGROUNDS), len(CONDITIONS), figsize=(13, 12),
                             sharex=True)
    rows = []
    for i, (label, (donor, run)) in enumerate(BACKGROUNDS.items()):
        truth = base if donor is None else composite_from(
            base, truth_from_coord(read_coord(TRUTH / f"{donor}.COORD")))
        metabolites_only = replace(truth, composite=np.zeros_like(truth.composite))
        for j, (cond, lw, cond_label) in enumerate(CONDITIONS):
            sigma = json.loads((SIM / run.format(c=cond) / "calibration_manifest.json")
                               .read_text())["sigma_relative"]
            kw = dict(basis=basis, points=POINTS, dwell=1.0 / SW, hzppm=HZPPM,
                      linewidth_ppm=lw, intravoxel_field=True, **mc)
            setup = cal.build_setup(truth, **kw)
            dry = cal.build_setup(metabolites_only, **kw)

            def sum7(s, replicate):
                vol = cal._process(s, KIND, replicate, sigma)
                return cal.estimators(vol, s.centre, 3)[EST]

            noisy, clean = spectrum(sum7(setup, DRAW)), spectrum(sum7(setup, -1))
            background = clean - spectrum(sum7(dry, -1))
            peak = float(clean.real[naa].max())
            noise_sd = float((noisy - clean).real[tail].std())
            snr = peak / noise_sd
            ax = axes[i, j]
            ax.plot(ppm[window], noisy.real[window] / peak, color="#868e96", lw=0.6,
                    label="simulated 7×7 sum (one draw)")
            ax.plot(ppm[window], clean.real[window] / peak, color="#0072B2", lw=1.0,
                    label="ground truth (noiseless)")
            ax.fill_between(ppm[window], 0, background.real[window] / peak, color="#E69F00",
                            alpha=0.35, lw=0)
            ax.plot(ppm[window], background.real[window] / peak, color="#D55E00", lw=1.2,
                    label="non-metabolite part (spline + MM + lipid)")
            ax.axhline(0, color="#adb5bd", lw=0.6)
            ax.set_xlim(4.3, 0.1)
            ax.set_ylim(-0.25, 1.25)
            ax.set_title(f"{label} — {cond_label}; 7×7 S/N {snr:.0f}", fontsize=9.5,
                         loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("signal / NAA peak")
            rows.append(dict(background=label, condition=cond, sigma=sigma,
                             snr_7x7=round(snr, 1),
                             background_area_fraction=round(float(
                                 np.trapezoid(background.real[window])
                                 / np.trapezoid(clean.real[window])), 3)))
            print(f"{label:28s} {cond}: 7x7 S/N {snr:.0f}", flush=True)
    for ax in axes[-1]:
        ax.set_xlabel("ppm")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, fontsize=9, loc="upper center",
               bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Simulated 7×7 spectra by non-metabolite background (testcsi53 "
                 "metabolites, default recon, 32 coils)", fontsize=11, y=0.998)
    fig.text(0.01, 0.004, "Real part after the default recon (per-coil ECC + smooth ZF-ECC, "
             "HSVD); each run's own noise sigma; scaled to the noiseless NAA peak. S/N = "
             "NAA peak / SD of the noise between −2 and −0.5 ppm. The non-metabolite trace "
             "is the noiseless phantom minus a metabolites-only phantom through the same "
             "recon.", fontsize=7.5, color="#5c6773", wrap=True, va="bottom")
    fig.tight_layout(rect=(0, 0.025, 1, 0.965))
    fig.savefig(OUT / "truth_spectra_7x7.png", dpi=170)
    with (OUT / "truth_spectra_7x7.json").open("w") as f:
        json.dump(rows, f, indent=1)
    print(f"wrote {OUT / 'truth_spectra_7x7.png'}")


if __name__ == "__main__":
    main()
