"""Sub-voxel spectra INCLUDING the residual water, per region."""
import csv, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from mrsi_pipeline.recon.recon import reconstruct
from mrsi_pipeline.recon.ecc import ECCSettings
from mrsi_pipeline.lcmodel.study import positions

f = next((Path.home()/"Desktop/MRS_data/testcsi50").glob("30917_8_1_pfile.7/P*.7"))
r = reconstruct(f, ecc=None, ecc_zf=ECCSettings())
fids = r.fids(); n = fids.shape[-1]
spec = np.fft.fftshift(np.fft.fft(fids, axis=-1), axes=-1)
hz = np.fft.fftshift(np.fft.fftfreq(n, d=1.0/r.layout.spectral_width))
ppm = 4.7 - hz / r.hzppm
pos = positions(r.physical_grid()); idx = {p: i for i, p in enumerate(pos)}
rows = list(csv.DictReader((Path.home()/"Desktop/GUI_out/testcsi50_8_voxel_gates.csv").open()))

regions = ["acc", "pcc", "supfront", "rmidfront"]
fig, axes = plt.subplots(2, len(regions), figsize=(4.6*len(regions), 8.4),
                         layout="constrained")
show = (ppm >= 0.2) & (ppm <= 6.2)
for k, region in enumerate(regions):
    sel = [(int(x["col"]), int(x["row"])) for x in rows
           if x["structure"] == region and float(x.get("tissue_frac") or 0) > 0.1]
    ii = np.array([idx[p] for p in sel if p in idx])
    if not ii.size:
        continue
    sub = spec[ii][:, show]
    x = ppm[show]
    scale = np.abs(sub).max()

    ax = axes[0, k]
    for row in sub:
        ax.plot(x, np.real(row)/scale, lw=0.5, alpha=0.45)
    ax.plot(x, np.real(sub.sum(axis=0))/np.abs(sub.sum(axis=0)).max(),
            color="k", lw=1.4, label="sum")
    ax.axvspan(4.3, 5.4, color="tab:blue", alpha=0.10)
    ax.text(4.85, 0.92, "residual\nwater", ha="center", va="top", fontsize=8,
            color="tab:blue", transform=ax.get_xaxis_transform())
    ax.set_xlim(6.2, 0.2), ax.set_title(f"{region}  n={len(ii)}", fontsize=11)
    ax.set_ylabel("real, scaled") if k == 0 else None
    ax.legend(fontsize=7, frameon=False)

    ax2 = axes[1, k]
    band = (ppm >= 1.7) & (ppm <= 2.3)
    fhz = hz[band]
    peak = fhz[np.argmax(np.abs(spec[ii][:, band]), axis=1)]
    ax2.hist(peak, bins=20, color="tab:red", alpha=0.8)
    ax2.set_xlabel("NAA peak offset (Hz)")
    ax2.set_title(f"spread {peak.max()-peak.min():.1f} Hz "
                  f"(one voxel is ~3.7 Hz wide)", fontsize=9)
    if k == 0:
        ax2.set_ylabel("sub-voxels")

fig.suptitle("testcsi50 series 8 — sub-voxel spectra with the residual water, "
             "and the frequency spread the region sum has to swallow", fontsize=12)
out = Path.home()/"Desktop/slides/testcsi50_8_water_and_freq.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print("wrote", out)
