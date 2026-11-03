"""Representative Osprey-MRSI fits next to SpectroSurfer's LCModel fits, as a PDF (RH, 2026-11-02).

From a ``speed_benchmark.py`` run (Osprey's default model and GE basis on our NIfTI-MRS
box export): Osprey's own per-voxel fit export (``nii-export/fit_raw_metab``: data,
fit, baseline, residual, each basis function; amplitude and CRLB maps) and, for the
same cells, an LCModel refit of SpectroSurfer's sub-voxel ``.RAW`` with its own
``.CONTROL`` plus COORD output.

* Osprey's voxel order: matched to our cells by the NAA / Cr / Cho / lipid maps over the
  8 flip and transpose combinations (its export flips x).
* Osprey's ppm axis: calibrated so its NAA basis component peaks at 2.008 ppm.
* Voxels: the cell with the most ACC, the most superior frontal, the most WM, and the
  median-S/N cell; or ``--cells c,r ...``.

    uv run --extra imaging python scripts/benchmark/osprey_fit_pdf.py --scan testcsi35_8

Writes ``<run>/osprey_vs_lcmodel_fits_<scan>.pdf``. Subject data: keep out of git.
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from mrs_core.lcmodel.coord import read_coord  # noqa: E402
from mrsi_pipeline.io.nifti_mrs import read_mrsi  # noqa: E402
from mrsi_pipeline.lcmodel.tab import parse_tab  # noqa: E402

RUNS = Path("~/Desktop/benchmark_speed").expanduser()
LCMODEL = Path("~/LCModel/LCModel").expanduser()
#: shown component -> (Osprey parts, LCModel parts)
GROUPS = {"tNAA": (("NAA", "NAAG"), ("NAA", "NAAG")), "tCr": (("Cr", "PCr", "CrCH2"), ("Cre", "PCr", "-CrCH2")),
          "tCho": (("GPC", "PCh"), ("GPC", "Pch")), "Glu": (("Glu",), ("Glu",)), "Gln": (("Gln",), ("Gln",)),
          "mI (+Gly)": (("mI",), ("MYO", "Gly")), "GSH": (("GSH",), ("GSH",)),
          "MM + lipid": (("MM20", "MM31", "MM37", "MM38", "MM40", "Lip20"),
                         ("MM09", "MM12", "MM14", "MM17", "MM20", "Lip09", "Lip13a", "Lip13b", "Lip20"))}
RATIOS = {"tNAA": (("NAA", "NAAG"), ("NAA", "NAAG")), "tCho": (("GPC", "PCh"), ("GPC", "Pch")),
          "Glu": (("Glu",), ("Glu",)), "Gln": (("Gln",), ("Gln",)), "Glx": (("Glu", "Gln"), ("Glu", "Gln")),
          "mI": (("mI",), ("MYO",)), "GSH": (("GSH",), ("GSH",)), "GABA": (("GABA",), ("GABA",))}


def spectra(nii: Path) -> np.ndarray:
    """(x, y, n) spectra from one of Osprey's fit exports (written as fids = ifft(ifftshift(specs)))."""
    f = np.asarray(nib.load(str(nii)).dataobj)[:, :, 0]
    return np.fft.fftshift(np.fft.fft(f, axis=-1), axes=-1)


def osprey_axis(naa: np.ndarray, sw: float, mhz: float) -> np.ndarray:
    n = naa.shape[-1]
    k0 = np.unravel_index(np.argmax(np.abs(naa).sum(-1)), naa.shape[:2])
    s = naa[k0].real
    for sign in (1, -1):
        ppm = 4.68 + sign * (np.arange(n) - n // 2) * (sw / n) / mhz
        w = (ppm > 1.6) & (ppm < 2.4)
        if w.any():
            pk = ppm[w][np.argmax(s[w])]
            if abs(pk - 2.008) < 0.15:
                return ppm + (2.008 - pk)
    raise SystemExit("could not calibrate Osprey's ppm axis from its NAA component")


def band_maps(spec, ppm):
    out = []
    for lo, hi in ((1.95, 2.07), (2.95, 3.08), (3.15, 3.26), (1.2, 1.45)):
        m = np.abs(spec[..., (ppm > lo) & (ppm < hi)]).max(-1)
        out.append((m - m.mean()) / (m.std() + 1e-12))
    return np.stack(out)


def match_cells(osp_data, osp_ppm, box, c0, r0, mhz, sw):
    """Osprey (x, y) -> our (col, row)."""
    n = box.shape[-1]
    ours_ppm = 4.68 - np.fft.fftshift(np.fft.fftfreq(n, 1 / sw)) / mhz        # our convention: NAA at +f
    ours = np.fft.fftshift(np.fft.fft(box, axis=-1), axes=-1)                   # (row, col, n)
    a = band_maps(osp_data, osp_ppm)                                            # (4, x, y)
    b = band_maps(ours, ours_ppm)                                               # (4, row, col)
    best, rs = None, []
    for t in (False, True):
        for fx in (False, True):
            for fy in (False, True):
                x = np.transpose(a, (0, 2, 1)) if t else a
                if x.shape != b.shape:
                    continue
                x = x[:, ::-1] if fx else x
                x = x[:, :, ::-1] if fy else x
                r = np.corrcoef(x.ravel(), b.ravel())[0, 1]
                rs.append(r)
                if best is None or r > best[0]:
                    best = (r, t, fx, fy)
    r, t, fx, fy = best
    nr, nc = box.shape[:2]
    print(f"# Osprey -> our cells: transpose {t}, flip {fx}/{fy}, map r = {r:.3f} (next best {sorted(rs)[-2]:.3f})")

    # the same operations on Osprey's index grids give, for each of our cells, its Osprey (x, y)
    ox = np.indices(a.shape[1:])                     # Osprey (x, y) grids
    xs, ys = ox[0], ox[1]
    xs = np.transpose(xs) if t else xs
    ys = np.transpose(ys) if t else ys
    xs = xs[::-1] if fx else xs
    ys = ys[::-1] if fx else ys
    xs = xs[:, ::-1] if fy else xs
    ys = ys[:, ::-1] if fy else ys
    table = {}
    for i in range(nr):
        for j in range(nc):
            table[(j + c0, i + r0)] = (int(xs[i, j]), int(ys[i, j]))
    return table, r


def lcmodel_refit(fits: Path, scan: str, col: int, row: int, out: Path) -> Path:
    ctl = (fits / f"{scan}_c{col:02d}_r{row:02d}.CONTROL").read_text()
    stem = out / f"{scan}_c{col:02d}_r{row:02d}"
    ctl = re.sub(r"\s*FILTAB=.*\n", f"\n FILTAB='{stem}.tab'\n", ctl)
    ctl = re.sub(r"\s*FILCSV=.*\n", f"\n FILCSV='{stem}.csv'\n", ctl)
    ctl = ctl.replace(" LPS=0", f" LPS=7\n FILPS='{stem}.PS'\n LCOORD=9\n FILCOO='{stem}.COORD'")
    (out / f"{stem.name}.CONTROL").write_text(ctl)
    subprocess.run([str(LCMODEL)], input=ctl, text=True, capture_output=True, check=True)
    return Path(f"{stem}.COORD")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scan", default="testcsi35_8")
    ap.add_argument("--cells", nargs="*", help="col,row cells (default: ACC, supfront, WM, median S/N)")
    a = ap.parse_args()
    run = RUNS / a.scan
    osp = run / "osprey" / f"{a.scan}_mrsi_box" / "nii-export" / "fit_raw_metab"
    ss = run / "spectrosurfer"
    out = run / "fit_pdf"
    out.mkdir(exist_ok=True)
    box, _aff, info = read_mrsi(run / "prep" / f"{a.scan}_mrsi_box.nii.gz")
    c0, r0 = info["geometry"]["first_cell_col_row"]
    nr, nc = box.shape[:2]
    mhz, sw = info["spectrometer_frequency_mhz"], 1.0 / info["dwell_s"]
    data = spectra(osp / "fit" / "data.nii.gz")
    fit = spectra(osp / "fit" / "fit.nii.gz")
    base = spectra(osp / "fit" / "baseline.nii.gz")
    metabs = {p.name[:-7]: spectra(p) for p in sorted((osp / "fit" / "metabs").glob("*.nii.gz"))}
    ppm = osprey_axis(metabs["NAA"], sw, mhz)
    table, rmap = match_cells(data, ppm, box, c0, r0, mhz, sw)
    amp = {p.name[:-7]: np.asarray(nib.load(str(p)).dataobj) for p in (osp.parent / "fit_raw_metab" / "concs" / "amplitudes").glob("*.nii.gz")}
    crlb = {p.name[: -len("_CRLBs.nii.gz")]: np.asarray(nib.load(str(p)).dataobj)
            for p in (osp / "concs" / "CRLBs").glob("*_CRLBs.nii.gz")}           # Osprey's relative CRLB, %

    def pct(tok):
        lines = (ss / f"{a.scan}_percentages_{tok}.txt").read_text().splitlines()[1:]
        v = np.array([float(x.split()[1]) for x in lines if x.strip()])[: nr * nc]
        return v.reshape(nr, nc)
    if a.cells:
        cells = [tuple(int(v) for v in c.split(",")) for c in a.cells]
        why = ["chosen"] * len(cells)
    else:
        cells, why = [], []
        for tok, lab in (("acc", "most ACC"), ("supfront", "most superior frontal"), ("wm", "most WM")):
            i, j = np.unravel_index(np.argmax(pct(tok)), (nr, nc))
            cells.append((j + c0, i + r0))
            why.append(f"{lab} ({pct(tok)[i, j]:.0%})")
        snr = {}
        for (col, row) in table:
            t = ss / f"{a.scan}_fits" / f"{a.scan}_c{col:02d}_r{row:02d}.tab"
            if t.is_file():
                snr[(col, row)] = parse_tab(t).snr
        med = np.median(list(snr.values()))
        cells.append(min(snr, key=lambda k: abs(snr[k] - med)))
        why.append(f"median LCModel S/N ({med:.0f})")
    pdf_path = run / f"osprey_vs_lcmodel_fits_{a.scan}.pdf"
    with PdfPages(pdf_path) as pdf:
        for (col, row), reason in zip(cells, why):
            x, y = table[(col, row)]
            coord = read_coord(lcmodel_refit(ss / f"{a.scan}_fits", a.scan, col, row, out))
            tab = parse_tab(out / f"{a.scan}_c{col:02d}_r{row:02d}.tab")
            fig = plt.figure(figsize=(11, 8.5))
            gs = fig.add_gridspec(2, 2, width_ratios=(3.2, 1), hspace=0.32, wspace=0.08)
            for k, (label, P, D, F, B, comps) in enumerate((
                    ("Osprey-MRSI (default model, its GE sLASER TE 30 basis, parametric MM)", ppm,
                     data[x, y].real, fit[x, y].real, base[x, y].real,
                     {g: sum(metabs[p][x, y].real for p in parts if p in metabs) for g, (parts, _) in GROUPS.items()}),
                    ("SpectroSurfer: LCModel (our measured 37 °C basis, LCModel MM/lipids, DKNTMN 0.02)", coord.ppm,
                     coord.data, coord.fit, coord.background,
                     {g: sum(coord.contribution(p) for p in parts if p in coord.curves)
                      for g, (_, parts) in GROUPS.items()}))):
                ax = fig.add_subplot(gs[k, 0])
                w = (P > 0.2) & (P < 4.2)
                scale = np.nanmax(np.abs(D[w]))
                D, F, B = D / scale, F / scale, B / scale
                res = D - F
                ax.plot(P, D, color="#343a40", lw=0.7, label="data")
                ax.plot(P, F, color="#c92a2a", lw=1.0, label="fit")
                ax.plot(P, B, color="#868e96", lw=0.9, label="baseline")
                top = np.nanmax(D[w])
                ax.plot(P, res + top * 1.15 - np.nanmin(res[w]), color="#343a40", lw=0.6)
                ax.text(4.15, top * 1.2, "residual", fontsize=7, color="#5c6773")
                off = -0.05
                for g, c in comps.items():
                    if np.ndim(c) == 0:
                        continue
                    c = c / scale
                    off -= max(0.18, np.nanmax(np.abs(c[w])) * 1.1)
                    ax.plot(P, c + off, color="#1c7ed6", lw=0.8)
                    ax.text(0.15, off + 0.03, g, fontsize=6.5, color="#1c7ed6", ha="right")
                ax.set_xlim(4.2, 0.2)
                ax.set_yticks([])
                ax.set_title(label, fontsize=8.5, loc="left")
                ax.legend(fontsize=6.5, frameon=False, loc="upper right")
                if k == 1:
                    ax.set_xlabel("ppm")
            # ratio table
            tx = fig.add_subplot(gs[:, 1])
            tx.axis("off")
            lc = {c.metabolite: c for c in tab.concentrations}
            ltcr = sum(lc[p].concentration for p in ("Cre", "PCr") if p in lc)
            otcr = sum(float(amp[p][x, y]) for p in ("Cr", "PCr") if p in amp)
            lines = [f"cell col {col}, row {row}", reason, f"Osprey voxel ({x + 1}, {y + 1})", "",
                     "ratio to tCr      Osprey   LCModel", ""]
            for name, (op, lp) in RATIOS.items():
                o = sum(float(amp[p][x, y]) for p in op if p in amp) / otcr if otcr else np.nan
                lv = sum(lc[p].concentration for p in lp if p in lc) / ltcr if ltcr else np.nan
                lines.append(f"{name:<10s} {o:>9.2f} {lv:>9.2f}")
            lines += ["", "%SD / relative CRLB (NAA)", f"  Osprey  {float(crlb['NAA'][x, y]):.0f} %",
                      f"  LCModel {lc['NAA'].pct_sd if 'NAA' in lc else float('nan'):.0f} %", "",
                      f"LCModel S/N {tab.snr:.0f}, FWHM {tab.fwhm_ppm:.3f} ppm", "",
                      "Same spectrum: SpectroSurfer's", "recon (Fermi 75/40, x2 zero-fill,",
                      "smooth ECC); Osprey then applies", "its own processing (L2 water and",
                      "lipid removal, alignment, phase).", "", f"voxel match r = {rmap:.2f}"]
            tx.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=7.5)
            fig.suptitle(f"{a.scan}: Osprey-MRSI vs SpectroSurfer/LCModel, one sub-voxel", fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)
    print("wrote", pdf_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
