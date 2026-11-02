"""Osprey-MRSI's Siemens TE 35 example fitted by SpectroSurfer as well (RH, 2026-11-02).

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
   * ``siemens35_input``: our processing (post-zero-fill ECC from the residual water);
   * ``siemens35_osprey``: Osprey's processed spectra, ``--no-ecc-zf`` (no water left).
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

from mrsi_pipeline.lcmodel.tab import parse_tab  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_sim_grids import _voxel_map  # noqa: E402

INPUT = Path("~/Desktop/osprey-mrsi/exampledata/mrsi/Siemens/TE_35/mrs_nii/1sl_metabolite_mrsi_raw_act.nii.gz")
#: Osprey name -> ours (slaser_30ms_37c_no_mm_pol_Oct_22.basis)
RENAME = {"Cr": "Cre", "PCh": "Pch", "mI": "MYO", "Asp": "ASP", "Asc": "ASC", "sI": "SCY"}
#: shown -> (LCModel parts, Osprey parts)
SHOW = {"tNAA": (("NAA", "NAAG"), ("NAA", "NAAG")), "tCho": (("GPC", "Pch"), ("GPC", "PCh")),
        "Glu": (("Glu",), ("Glu",)), "Gln": (("Gln",), ("Gln",)), "Glx": (("Glu", "Gln"), ("Glu", "Gln")),
        "mI": (("MYO",), ("mI",)), "GSH": (("GSH",), ("GSH",)), "GABA": (("GABA",), ("GABA",))}
TCR = {"lcmodel": ("Cre", "PCr"), "osprey": ("Cr", "PCr")}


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


def write_processed(o: Path, inp: Path, dst: Path) -> None:
    """Osprey's processed FIDs as NIfTI-MRS in the input file's voxel order and sign."""
    m = scipy.io.loadmat(o / "osprey_spectra.mat")
    raw, proc = m["raw_fids"], m["proc_fids"]                 # (t, x, y)
    img = nib.load(str(inp))
    data = np.asarray(img.dataobj)                            # (x, y, 1, t)
    ref = np.moveaxis(data[:, :, 0, :], -1, 0)                # (t, x, y)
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
    err, f, how = best
    if err > 1e-3:
        raise SystemExit(f"Osprey's raw FIDs do not match the input file (best rel. error {err:.2g})")
    print(f"# Osprey raw -> file: transpose/flip x/flip y/conjugate = {how}, max rel. error {err:.1e}")
    out = np.moveaxis(f(proc), 0, -1)[:, :, None, :].astype(data.dtype)
    new = nib.Nifti2Image(out, img.affine, img.header) if isinstance(img, nib.Nifti2Image) else \
        nib.Nifti1Image(out, img.affine, img.header)
    nib.save(new, str(dst))


def box_cells(nii: Path, frac: float) -> tuple[int, int, int, int]:
    d = np.asarray(nib.load(str(nii)).dataobj)[:, :, 0, :]
    n = d.shape[-1]
    sw = 1200.4801920768307
    ppm = 4.68 - np.fft.fftshift(np.fft.fftfreq(n, 1 / sw)) / 123.141257   # our convention: NAA at +f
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
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip-fits", action="store_true")
    a = ap.parse_args()
    o = a.osprey_out.expanduser()
    ss = o / "ss"
    ss.mkdir(exist_ok=True)
    basis = ss / "osprey_press35_ournames.basis"
    print("# basis metabolites:", " ".join(basis_from_osprey(a.basis_mat.expanduser(), basis)))
    inp = ss / "siemens35_input.nii.gz"
    if not inp.is_file():
        inp.write_bytes(a.input.expanduser().read_bytes())
    proc = ss / "siemens35_osprey.nii.gz"
    write_processed(o, inp, proc)
    c0, c1, r0, r1 = box_cells(proc, a.box_frac)
    if a.press_cells:
        c0, c1, r0, r1 = a.press_cells
        print(f"# PRESS block set: cols {c0}-{c1}, rows {r0}-{r1}")
    for nii in (inp, proc):
        run(["uv", "run", "--extra", "imaging", "mrsi-nifti-geometry", nii, "--acquired-matrix", 16, 16,
             "--press-cells", c0, c1, r0, r1])
    if not a.skip_fits:
        for nii, scan, extra in ((inp, "siemens35_input", []), (proc, "siemens35_osprey", ["--no-ecc-zf"])):
            run(["uv", "run", "--extra", "imaging", "mrsi-recon", "--pfile", nii, "--data-dir", ss, "--scan-id", scan,
                 "--out-dir", ss, "--basis", basis, "--workers", a.workers, "--no-regions", "--quality-gate", "off",
                 *extra])
    score(o, ss, inp)
    return 0


def score(o: Path, ss: Path, inp: Path) -> None:
    from mrsi_pipeline.io.nifti_mrs import NiftiMRS
    # a foreign grid: file voxel (i, j) is recon cell (col, row) (recon/nifti_grid.py)
    n = NiftiMRS(inp)
    box = np.ascontiguousarray(np.asarray(n.data[:, :, 0]).transpose(1, 0, 2))   # (row, col, t)
    ov = pd.read_csv(o / "osprey_voxels.csv")
    vmap = _voxel_map("siemens35", ov, box, 0, 0)
    qm = pd.read_csv(o / "osprey_qm.csv")
    amp = ov.pivot_table(index=["x", "y"], columns="metabolite", values="amplitude")
    crlb = ov.pivot_table(index=["x", "y"], columns="metabolite", values="relCRLB")
    mhz = 123.141257
    rows = []
    for (x, y), aa in amp.iterrows():
        col, row = vmap[(x, y)]
        rec = dict(x=x, y=y, col=col, row=row)
        to = sum(aa.get(p, 0.0) for p in TCR["osprey"])
        for name, (_, op) in SHOW.items():
            rec[f"osprey_{name}"] = sum(aa.get(p, 0.0) for p in op) / to if to else np.nan
        rec["osprey_crlb_NAA"] = crlb.loc[(x, y)].get("NAA", np.nan)
        q = qm[(qm.x == x) & (qm.y == y)].iloc[0]
        rec.update(osprey_snr_raw=q.snr_raw, osprey_fwhm_raw_hz=q.fwhm_raw_hz,
                   osprey_snr_proc=q.snr_proc, osprey_fwhm_proc_hz=q.fwhm_proc_hz)
        for scan, key in (("siemens35_input", "lcm_input"), ("siemens35_osprey", "lcm_osprey")):
            tab = ss / f"{scan}_fits" / f"{scan}_c{col:02d}_r{row:02d}.tab"
            if not tab.is_file():
                continue
            t = parse_tab(tab)
            c = {k.metabolite: k for k in t.concentrations}
            tl = sum(c[p].concentration for p in TCR["lcmodel"] if p in c)
            for name, (lp, _) in SHOW.items():
                rec[f"{key}_{name}"] = sum(c[p].concentration for p in lp if p in c) / tl if tl else np.nan
            rec[f"{key}_crlb_NAA"] = c["NAA"].pct_sd if "NAA" in c else np.nan
            rec[f"{key}_snr"], rec[f"{key}_fwhm_hz"] = t.snr, t.fwhm_ppm * mhz
        rows.append(rec)
    d = pd.DataFrame(rows).dropna(subset=["lcm_input_tNAA"])
    d.to_csv(ss / "siemens35_compare_voxels.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    summ = []
    for name in SHOW:
        summ.append(dict(metabolite=name, **{f"median_{k}": d[f"{k}_{name}"].median()
                                             for k in ("lcm_input", "lcm_osprey", "osprey")},
                         r_lcm_input_vs_osprey=d[[f"lcm_input_{name}", f"osprey_{name}"]].corr(method="spearman").iloc[0, 1],
                         r_lcm_osprey_vs_osprey=d[[f"lcm_osprey_{name}", f"osprey_{name}"]].corr(method="spearman").iloc[0, 1]))
    s = pd.DataFrame(summ).set_index("metabolite")
    s.to_csv(ss / "siemens35_compare_summary.csv", float_format="%.3f")
    print(f"\n{len(d)} voxels in the block; ratio to tCr, medians and Spearman r:")
    print(s.round(3).to_string())
    q = d[[c for c in d if c.endswith(("_snr", "_fwhm_hz", "snr_raw", "snr_proc", "fwhm_raw_hz", "fwhm_proc_hz",
                                       "crlb_NAA"))]].median()
    print("\nmedians: S/N, FWHM (Hz), NAA %SD / relCRLB")
    print(q.round(2).to_string())
    fig, axes = plt.subplots(1, len(SHOW), figsize=(2.6 * len(SHOW), 2.9))
    for ax, name in zip(axes, SHOW):
        ax.scatter(d[f"osprey_{name}"], d[f"lcm_input_{name}"], s=9, color="#2b6cb0", label="LCModel, input spectra")
        if f"lcm_osprey_{name}" in d:
            ax.scatter(d[f"osprey_{name}"], d[f"lcm_osprey_{name}"], s=9, color="#dd6b20",
                       label="LCModel, Osprey-processed")
        v = d[[f"osprey_{name}", f"lcm_input_{name}"]].to_numpy()
        lim = [np.nanmin(v), np.nanmax(v)]
        ax.plot(lim, lim, color="#343a40", lw=0.8)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Osprey (/tCr)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("LCModel (/tCr)", fontsize=8)
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"Osprey-MRSI Siemens TE 35 example: {len(d)} voxels, same basis (Osprey PRESS TE 35)", fontsize=9)
    fig.tight_layout()
    fig.savefig(ss / "siemens35_compare.png", dpi=150)
    print("wrote", ss / "siemens35_compare.png")


if __name__ == "__main__":
    raise SystemExit(main())
