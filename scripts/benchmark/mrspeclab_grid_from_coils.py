"""Per-coil hand-off of a simulated MRSI grid to MRSpecLAB (RH, 2026-11-30).

MRSpecLAB has no spatial reconstruction and no GE reader, and its NIfTI loader refuses
multi-voxel files; its one MRSI route is a Siemens .rda that is already reconstructed
and coil-combined. To put its OWN processing chain (adaptive coil combination,
alignment, ECC, bad-average removal, averaging, LCModel) on our data, this writes the
centre 5 x 5 ACQUIRED voxels of a sim_cortical P-file as one single-voxel NIfTI-MRS per
voxel with every channel kept (``[1, 1, 1, n, n_coils]``, DIM_COIL).

Only the spatial Fourier transform is ours: the P-file's k-space per channel ->
``recon.spatial.kspace_to_image`` -> ``reorient_freq_dir``. No Fermi filter, no
zero-fill, no ECC, no prewhitening, no combination.

Grid correspondence: acquired voxel ``a`` is zero-filled sub-voxel ``2a`` (zero-fill
interpolates, it keeps the acquired samples on the even sub-voxels). The 5 x 5 block
at acquired 6..10 (both axes) is centred on the analysed grid's centre (16, 16), and
its footprint is sub-voxels 11..21 (an acquired voxel covers 2a-1..2a+1, the edge
sub-voxels shared half-and-half). ``voxels.json`` records each voxel's footprint and
its GM/WM fractions, averaged from the scan's ``<scan>_percentages_{gm,wm}.txt``.

Also written, for the hand-off check: ``combined_ours.npy`` -- our own combination
(``recon.combine.combine_coils``) of the same per-coil acquired voxels, (5, 5, n).

    uv run --extra imaging python scripts/benchmark/mrspeclab_grid_from_coils.py --series 8 9 10 11 12 13
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mrsi_pipeline.imaging.pfile import _read_header, read_mrsi_geometry
from mrsi_pipeline.recon.combine import combine_coils
from mrsi_pipeline.recon.pfile_data import iter_coil_kspace, read_layout
from mrsi_pipeline.recon.spatial import kspace_to_image, reorient_freq_dir

SIMS = Path("~/Desktop/MRS_data/mrsi_sims/sim_cortical").expanduser()
GUI = Path("~/Desktop/GUI_output").expanduser()
OUT = Path("~/Desktop/ideal_ref/sim_cortical_nifti/mrspeclab_coils/inputs").expanduser()
ACQ = range(6, 11)                    # acquired indices of the centre 5 x 5 (both axes)


def pfile_for(series: int) -> Path:
    return next((SIMS / f"9901_{series}_1_pfile.7").glob("P*.7"))


def fractions(scan: str) -> dict[tuple[int, int], tuple[float, float]]:
    """(row, col) sub-voxel -> (gm, wm), from the pipeline's percentages files."""
    import pandas as pd
    grid = pd.read_csv(GUI / f"{scan}_r_subcort.csv", skipinitialspace=True)
    grid.columns = [c.strip() for c in grid.columns]
    c0, r0, nc = grid.Col.min(), grid.Row.min(), grid.Col.max() - grid.Col.min() + 1

    def read(tok):
        v = {}
        for line in (GUI / f"{scan}_percentages_{tok}.txt").read_text().splitlines()[1:]:
            mv, f = line.split()
            v[int(mv)] = float(f)
        return v
    gm, wm = read("gm"), read("wm")
    out = {}
    for mv in gm:
        r, c = divmod(mv - 1, nc)
        out[(r + r0, c + c0)] = (gm[mv], wm[mv])
    return out


def footprint(a: int) -> list[tuple[int, float]]:
    """Sub-voxel indices and weights covered by acquired index ``a``."""
    return [(2 * a - 1, 0.5), (2 * a, 1.0), (2 * a + 1, 0.5)]


def write_coils(path: Path, fid: np.ndarray, *, dwell_s, hzppm, te_s, tr_s, psd, original) -> None:
    """``[1, 1, 1, n, n_coils, 2]`` (DIM_COIL, DIM_DYN): the coil data twice.

    ⚠️ MRSpecLAB's ``load_nifti`` (f3ba60f) cannot read a single-voxel file with only a
    coil dimension: ``numpy.prod(())`` is a float and its reshape fails. With a third
    dimension after the coils it works -- its axis order is computed as ``None``
    (``[..].append(0)``), so ``transpose`` reverses the axes, which is right only for
    ``(n, coil, dyn)``. A singleton is dropped on save, so the transient is stored
    twice; its averaging of two identical transients returns the same spectrum, and
    its alignment and bad-average removal are identities on them."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs_hdr_ext

    from mrsi_pipeline.io.nifti_mrs import NO_POSITION, _hdr_ext
    data = np.repeat(fid.T.reshape(1, 1, 1, fid.shape[1], fid.shape[0], 1), 2, axis=5)
    meta = _hdr_ext(hzppm, "1H", te_s, tr_s, original, None, psd, "GE")
    meta.set_dim_info(0, "DIM_COIL")
    meta.set_dim_info(1, "DIM_DYN")
    gen_nifti_mrs_hdr_ext(data.astype(np.complex128), float(dwell_s), meta, affine=NO_POSITION,
                          nifti_version=2, no_conj=True).save(path)


def export(series: int) -> Path:
    scan = f"sim_cortical_{series}"
    pfile = pfile_for(series)
    layout = read_layout(pfile)
    geom = read_mrsi_geometry(pfile)
    if geom.zerofill != 2 * layout.matrix[0]:
        raise SystemExit(f"{scan}: zero-fill {geom.zerofill} is not 2 x {layout.matrix}")
    hdr = _read_header(pfile)
    te_s = float(hdr.rhi_te) * 1e-6
    tr_s = float(hdr.rhi_tr) * 1e-6
    psd = str(getattr(hdr, "rhi_psdname", b"")).strip("b'\x00 ") or "slaser"
    coils = []
    for _c, k in iter_coil_kspace(pfile, layout):
        img = reorient_freq_dir(kspace_to_image(k), layout.freq_dir)      # (row, col, t)
        coils.append(np.ascontiguousarray(img[ACQ.start:ACQ.stop, ACQ.start:ACQ.stop]))
    coils = np.stack(coils)                                                 # (coil, 5, 5, t)
    d = OUT / scan
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "combined_ours.npy", combine_coils(iter(coils)))
    frac = fractions(scan)
    voxels = []
    for i, ar in enumerate(ACQ):
        for j, ac in enumerate(ACQ):
            name = f"a{ar:02d}_{ac:02d}"
            write_coils(d / f"{name}.nii.gz", coils[:, i, j, :], dwell_s=1.0 / layout.spectral_width,
                        hzppm=layout.hzppm, te_s=te_s, tr_s=tr_s, psd=psd, original=pfile.name)
            fp, g, w, wt = [], 0.0, 0.0, 0.0
            for r, wr in footprint(ar):
                for c, wc in footprint(ac):
                    fp.append([r, c, wr * wc])
                    gg, ww = frac.get((r, c), (np.nan, np.nan))
                    g += wr * wc * gg; w += wr * wc * ww; wt += wr * wc
            voxels.append(dict(name=name, acq_row=ar, acq_col=ac, sub_row=2 * ar, sub_col=2 * ac,
                               footprint=fp, gm=g / wt, wm=w / wt, file=f"{name}.nii.gz"))
    (d / "voxels.json").write_text(json.dumps(dict(
        scan=scan, pfile=str(pfile), n_coils=layout.n_coils, points=layout.points,
        spectral_width_hz=layout.spectral_width, hzppm=layout.hzppm, te_s=te_s, tr_s=tr_s,
        freq_dir=layout.freq_dir, acquired_matrix=list(layout.matrix), zerofill=geom.zerofill,
        voxels=voxels), indent=1))
    print(f"{scan}: {len(voxels)} voxels x {layout.n_coils} coils -> {d}")
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", type=int, nargs="+", default=[8, 9, 10, 11, 12, 13])
    a = ap.parse_args()
    for s in a.series:
        export(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
