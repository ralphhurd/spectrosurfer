"""An Osprey-MRSI example (Siemens TE 35; Philips TE 15 with --name philips15 ...) fitted by
SpectroSurfer as well (RH, 2026-11-02).

For a multi-slice example (Philips TE 15, 5 slices) ``osprey_example_run.m`` fits one slice
(``zSlice``); the input is Osprey's own NIfTI-MRS export of the data it loaded
(``nii-export/raw/raw.nii.gz``), and the matching slice is cut out by FID match.

Takes ``osprey_example_run.m``'s output folder and:

1. **basis**: Osprey's PRESS TE 35 basis written as an LCModel .basis (FID-A's
   conversion, done here), metabolite names as ours (Cr -> Cre, PCh -> Pch, mI -> MYO, ...),
   so the pipeline's sums and tables apply. Both fitters then use the same metabolite
   spectra; LCModel adds its own simulated MM/lipids, Osprey its parametric ones.
2. **grids**: the example's input (console recon, RDA -> spec2nii) as shipped, and
   Osprey's processed spectra (after OspreyProcess: water/lipid removal, alignment,
   first-point phase) written as NIfTI-MRS with the input's header. The FID-A arrays
   are mapped back onto the file's voxel order and sign by matching the raw FIDs.
3. **geometry sidecars** (``mrsi-nifti-geometry``): acquired matrix 16 x 16 (the file
   is not zero-filled) and, as the RDA carries no PRESS box, the excited block: from
   Osprey's processed NAA map (cells >= ``--box-frac`` of the maximum) or ``--press-cells``
   (TE 35: 4 11 4 11, an 8 x 8 block; a few bright edge voxels lie outside it).
4. **fits** (``mrsi-recon --no-regions``; no segmentation, the anatomy is a T2w):
   * ``<name>_input``: our processing (post-zero-fill ECC from the residual water);
   * ``<name>_osprey``: Osprey's processed spectra, ``--no-ecc-zf`` (no water left).
5. **scores** per voxel inside the block: ratios to tCr, %SD vs relCRLB, S/N and FWHM,
   for LCModel on each grid and Osprey's own fit.

    uv run --extra imaging python scripts/benchmark/siemens_example_compare.py \\
        --osprey-out ~/Desktop/benchmark_speed/osprey_examples/siemens_te35

Outputs are subject data (public example, but the JSON carries site and subject
fields): keep them out of git.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io  # noqa: E402

from mrsi_pipeline.io.osprey_basis import basis_from_osprey  # noqa: E402,F401
from mrsi_pipeline.lcmodel.tab import parse_tab  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_sim_grids import _voxel_map  # noqa: E402

INPUT = Path("~/Desktop/osprey-mrsi/exampledata/mrsi/Siemens/TE_35/mrs_nii/1sl_metabolite_mrsi_raw_act.nii.gz")
#: Osprey name -> ours (slaser_30ms_37c_no_mm_pol_Oct_22.basis)
#: shown -> (LCModel parts, Osprey parts)
SHOW = {"tNAA": (("NAA", "NAAG"), ("NAA", "NAAG")), "tCho": (("GPC", "Pch"), ("GPC", "PCh")),
        "Glu": (("Glu",), ("Glu",)), "Gln": (("Gln",), ("Gln",)), "Glx": (("Glu", "Gln"), ("Glu", "Gln")),
        "mI": (("MYO",), ("mI",)), "GSH": (("GSH",), ("GSH",)), "GABA": (("GABA",), ("GABA",))}
TCR = {"lcmodel": ("Cre", "PCr"), "osprey": ("Cr", "PCr")}


def _match(raw, ref):
    """The transpose / flips / conjugation that take Osprey's FID-A array (t, x, y) onto
    the file's (t, x, y): ``(max relative error, function, description)``."""
    best = None
    for t in (False, True):
        for fx in (False, True):
            for fy in (False, True):
                for cj in (False, True):
                    def f(a, t=t, fx=fx, fy=fy, cj=cj):
                        a = np.transpose(a, (0, 2, 1)) if t else a
                        a = a[:, ::-1] if fx else a
                        a = a[:, :, ::-1] if fy else a
                        return np.conj(a) if cj else a
                    if f(raw).shape != ref.shape:
                        continue
                    err = np.abs(f(raw) - ref).max() / np.abs(ref).max()
                    if best is None or err < best[0]:
                        best = (err, f, (t, fx, fy, cj))
    return best


def _save_like(img, data, dst, affine=None):
    cls = nib.Nifti2Image if isinstance(img, nib.Nifti2Image) else nib.Nifti1Image
    hdr = img.header.copy()
    nib.save(cls(data, img.affine if affine is None else affine, hdr), str(dst))


def input_slice(o: Path, src: Path, dst: Path) -> None:
    """The input grid as a 2D NIfTI-MRS: the file itself, or -- for a multi-slice file --
    the slice Osprey fitted, found by matching Osprey's raw FIDs, its origin moved there."""
    img = nib.load(str(src))
    data = np.asarray(img.dataobj)                            # (x, y, z, t)
    if data.shape[2] == 1:
        dst.write_bytes(src.read_bytes())
        return
    raw = scipy.io.loadmat(o / "osprey_spectra.mat")["raw_fids"]
    fits = [(_match(raw, np.moveaxis(data[:, :, k, :], -1, 0)), k) for k in range(data.shape[2])]
    (err, _f, how), k = min(fits, key=lambda x: x[0][0])
    if err > 1e-3:
        raise SystemExit(f"no slice of {src.name} matches Osprey's raw FIDs (best rel. error {err:.2g})")
    aff = img.affine.copy()
    aff[:3, 3] = (img.affine @ [0, 0, k, 1])[:3]
    _save_like(img, data[:, :, k:k + 1, :], dst, aff)
    print(f"# {src.name}: slice {k} of {data.shape[2]} is Osprey's fitted slice ({how}, error {err:.1e})")


def write_processed(o: Path, inp: Path, dst: Path) -> None:
    """Osprey's processed FIDs as NIfTI-MRS in the input file's voxel order and sign."""
    m = scipy.io.loadmat(o / "osprey_spectra.mat")
    raw, proc = m["raw_fids"], m["proc_fids"]                 # (t, x, y)
    img = nib.load(str(inp))
    data = np.asarray(img.dataobj)                            # (x, y, 1, t)
    err, f, how = _match(raw, np.moveaxis(data[:, :, 0, :], -1, 0))
    if err > 1e-3:
        raise SystemExit(f"Osprey's raw FIDs do not match the input file (best rel. error {err:.2g})")
    print(f"# Osprey raw -> file: transpose/flip x/flip y/conjugate = {how}, max rel. error {err:.1e}")
    if proc.shape[0] != data.shape[-1]:
        raise SystemExit(f"processed spectra have {proc.shape[0]} points, the input {data.shape[-1]}")
    _save_like(img, np.moveaxis(f(proc), 0, -1)[:, :, None, :].astype(data.dtype), dst)


def box_cells(nii: Path, frac: float) -> tuple[int, int, int, int]:
    from mrsi_pipeline.io.nifti_mrs import NiftiMRS
    h = NiftiMRS(nii)
    d = np.asarray(nib.load(str(nii)).dataobj)[:, :, 0, :]
    n = d.shape[-1]
    ppm = 4.68 - np.fft.fftshift(np.fft.fftfreq(n, h.dwell_s)) / h.spectrometer_frequency_mhz   # NAA at +f
    s = np.fft.fftshift(np.fft.fft(d, axis=-1), axes=-1)
    naa = np.abs(s[..., (ppm > 1.95) & (ppm < 2.07)]).max(-1) - np.abs(s[..., (ppm > 2.15) & (ppm < 2.25)]).mean(-1)
    on = naa >= frac * naa.max()
    xs, ys = np.where(on)
    print(f"# NAA map (>= {frac:.0%} of max): {on.sum()} cells, x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}")
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def run(cmd):
    print("$", " ".join(map(str, cmd)), file=sys.stderr)
    subprocess.run(list(map(str, cmd)), check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--osprey-out", type=Path, required=True)
    ap.add_argument("--input", type=Path, default=INPUT)
    ap.add_argument("--basis-mat", type=Path,
                    default=Path("~/Desktop/osprey-mrsi/fit/basissets/mrsi/BASIS_Siemens_UnEdited_PRESS_GABA35_noMM.mat"))
    ap.add_argument("--box-frac", type=float, default=0.3)
    ap.add_argument("--press-cells", type=int, nargs=4, metavar=("COL0", "COL1", "ROW0", "ROW1"),
                    help="the excited block in file voxel indices, overriding the NAA-map estimate "
                         "(Siemens TE 35: 4 11 4 11 from the NAA map)")
    ap.add_argument("--acquired-matrix", type=int, nargs=2, metavar=("NX", "NY"),
                    help="k-space matrix (default: the grid, i.e. not zero-filled)")
    ap.add_argument("--name", default="siemens35", help="scan-id prefix (<name>_input, <name>_osprey)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip-fits", action="store_true")
    a = ap.parse_args()
    o = a.osprey_out.expanduser()
    ss = o / "ss"
    ss.mkdir(exist_ok=True)
    basis = ss / f"{a.basis_mat.stem}_ournames.basis"
    print("# basis metabolites:", " ".join(basis_from_osprey(a.basis_mat.expanduser(), basis)))
    name = a.name
    inp = ss / f"{name}_input.nii.gz"
    input_slice(o, a.input.expanduser(), inp)
    proc = ss / f"{name}_osprey.nii.gz"
    write_processed(o, inp, proc)
    c0, c1, r0, r1 = box_cells(proc, a.box_frac)
    if a.press_cells:
        c0, c1, r0, r1 = a.press_cells
        print(f"# PRESS block set: cols {c0}-{c1}, rows {r0}-{r1}")
    mx, my = a.acquired_matrix or nib.load(str(inp)).shape[:2]
    for nii in (inp, proc):
        run(["uv", "run", "--extra", "imaging", "mrsi-nifti-geometry", nii, "--acquired-matrix", mx, my,
             "--press-cells", c0, c1, r0, r1])
    if not a.skip_fits:
        for nii, scan, extra in ((inp, f"{name}_input", []), (proc, f"{name}_osprey", ["--no-ecc-zf"])):
            run(["uv", "run", "--extra", "imaging", "mrsi-recon", "--pfile", nii, "--data-dir", ss, "--scan-id", scan,
                 "--out-dir", ss, "--basis", basis, "--workers", a.workers, "--no-regions", "--quality-gate", "off",
                 *extra])
    score(o, ss, inp, name)
    return 0


def score(o: Path, ss: Path, inp: Path, name: str) -> None:
    from mrsi_pipeline.io.nifti_mrs import NiftiMRS
    # a foreign grid: file voxel (i, j) is recon cell (col, row) (recon/nifti_grid.py)
    n = NiftiMRS(inp)
    box = np.ascontiguousarray(np.asarray(n.data[:, :, 0]).transpose(1, 0, 2))   # (row, col, t)
    ov = pd.read_csv(o / "osprey_voxels.csv")
    vmap = _voxel_map(name, ov, box, 0, 0)
    qm = pd.read_csv(o / "osprey_qm.csv")
    amp = ov.pivot_table(index=["x", "y"], columns="metabolite", values="amplitude")
    crlb = ov.pivot_table(index=["x", "y"], columns="metabolite", values="relCRLB")
    mhz = n.spectrometer_frequency_mhz
    rows = []
    for (x, y), aa in amp.iterrows():
        col, row = vmap[(x, y)]
        rec = dict(x=x, y=y, col=col, row=row)
        to = sum(aa.get(p, 0.0) for p in TCR["osprey"])
        for met, (_, op) in SHOW.items():
            rec[f"osprey_{met}"] = sum(aa.get(p, 0.0) for p in op) / to if to else np.nan
        rec["osprey_crlb_NAA"] = crlb.loc[(x, y)].get("NAA", np.nan)
        q = qm[(qm.x == x) & (qm.y == y)].iloc[0]
        rec.update(osprey_snr_raw=q.snr_raw, osprey_fwhm_raw_hz=q.fwhm_raw_hz,
                   osprey_snr_proc=q.snr_proc, osprey_fwhm_proc_hz=q.fwhm_proc_hz)
        for scan, key in ((f"{name}_input", "lcm_input"), (f"{name}_osprey", "lcm_osprey")):
            tab = ss / f"{scan}_fits" / f"{scan}_c{col:02d}_r{row:02d}.tab"
            if not tab.is_file():
                continue
            t = parse_tab(tab)
            c = {k.metabolite: k for k in t.concentrations}
            tl = sum(c[p].concentration for p in TCR["lcmodel"] if p in c)
            for met, (lp, _) in SHOW.items():
                rec[f"{key}_{met}"] = sum(c[p].concentration for p in lp if p in c) / tl if tl else np.nan
            rec[f"{key}_crlb_NAA"] = c["NAA"].pct_sd if "NAA" in c else np.nan
            rec[f"{key}_snr"], rec[f"{key}_fwhm_hz"] = t.snr, t.fwhm_ppm * mhz
        rows.append(rec)
    d = pd.DataFrame(rows).dropna(subset=["lcm_input_tNAA"])
    d.to_csv(ss / f"{name}_compare_voxels.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    summ = []
    for met in SHOW:
        summ.append(dict(metabolite=met, **{f"median_{k}": d[f"{k}_{met}"].median()
                                             for k in ("lcm_input", "lcm_osprey", "osprey")},
                         r_lcm_input_vs_osprey=d[[f"lcm_input_{met}", f"osprey_{met}"]].corr(method="spearman").iloc[0, 1],
                         r_lcm_osprey_vs_osprey=d[[f"lcm_osprey_{met}", f"osprey_{met}"]].corr(method="spearman").iloc[0, 1]))
    s = pd.DataFrame(summ).set_index("metabolite")
    s.to_csv(ss / f"{name}_compare_summary.csv", float_format="%.3f")
    print(f"\n{len(d)} voxels in the block; ratio to tCr, medians and Spearman r:")
    print(s.round(3).to_string())
    q = d[[c for c in d if c.endswith(("_snr", "_fwhm_hz", "snr_raw", "snr_proc", "fwhm_raw_hz", "fwhm_proc_hz",
                                       "crlb_NAA"))]].median()
    print("\nmedians: S/N, FWHM (Hz), NAA %SD / relCRLB")
    print(q.round(2).to_string())
    fig, axes = plt.subplots(1, len(SHOW), figsize=(2.6 * len(SHOW), 2.9))
    for ax, met in zip(axes, SHOW):
        ax.scatter(d[f"osprey_{met}"], d[f"lcm_input_{met}"], s=9, color="#2b6cb0", label="LCModel, input spectra")
        if f"lcm_osprey_{met}" in d:
            ax.scatter(d[f"osprey_{met}"], d[f"lcm_osprey_{met}"], s=9, color="#dd6b20",
                       label="LCModel, Osprey-processed")
        v = d[[f"osprey_{met}", f"lcm_input_{met}"]].to_numpy()
        lim = [np.nanmin(v), np.nanmax(v)]
        ax.plot(lim, lim, color="#343a40", lw=0.8)
        ax.set_title(met, fontsize=9)
        ax.set_xlabel("Osprey (/tCr)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("LCModel (/tCr)", fontsize=8)
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"Osprey-MRSI example {name}: {len(d)} voxels, both fitters on Osprey's basis for it", fontsize=9)
    fig.tight_layout()
    fig.savefig(ss / f"{name}_compare.png", dpi=150)
    print("wrote", ss / f"{name}_compare.png")


if __name__ == "__main__":
    raise SystemExit(main())
