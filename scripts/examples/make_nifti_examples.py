"""Build the two NIfTI-MRS example studies in MRS_data (RH, 2026-11-02).

* ``nifti-mrs sim example/``: sim_cortical series 8 (synthetic, no subject data)
  exported by ``mrsi-recon --nifti-mrs --nifti-only`` as the whole zero-filled grid,
  with the sim's synthetic T1 DICOM series. Runs end to end in the app with the default
  basis: segmentation, recon, regions.
* ``nifti-mrs Siemens Osprey example/``: Osprey-MRSI's ``exampledata/mrsi/Siemens/TE_35``
  grid (PRESS TE 35, console reconstruction, RDA -> spec2nii), with InstitutionName,
  PatientSex and PatientWeight removed from its header (spectra and affine unchanged,
  checked). Its sidecar gives the acquired matrix, the excited block (cells 4-11, from
  the NAA map) and the basis: Osprey's PRESS TE 35 basis converted for LCModel
  (``io/osprey_basis.py``). The anatomy is a T2w, so the study is not segmented.

    uv run --extra imaging python scripts/examples/make_nifti_examples.py [--out ~/Desktop/MRS_data]

Existing example folders are refused unless ``--replace``. These are data, never in git.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from mrsi_pipeline.io.nifti_mrs import NiftiMRS, write_sidecar_basis
from mrsi_pipeline.io.osprey_basis import basis_from_osprey
from mrsi_pipeline.recon.nifti_grid import write_sidecar

SIM = Path("~/Desktop/MRS_data/mrsi_sims/sim_cortical").expanduser()
OSPREY = Path("~/Desktop/osprey-mrsi").expanduser()
SIEMENS = OSPREY / "exampledata/mrsi/Siemens/TE_35"
SIEMENS_BASIS = OSPREY / "fit/basissets/mrsi/BASIS_Siemens_UnEdited_PRESS_GABA35_noMM.mat"
#: header keys removed from the Osprey example (identifying, not needed to fit)
STRIP = ("InstitutionName", "PatientSex", "PatientWeight", "PatientName", "PatientID",
         "PatientBirthDate", "PatientDoB", "InstitutionAddress")

SIM_README = """# NIfTI-MRS sim example

A synthetic cortical MRSI study written as NIfTI-MRS, to try SpectroSurfer's NIfTI-MRS
import end to end. It holds no subject data.

| File | What |
|---|---|
| `sim_cortical_8_mrsi.nii.gz` | sim_cortical series 8 (ACC S/N ~70, FWHM 0.029 ppm), SpectroSurfer's recon exported by `mrsi-recon --nifti-mrs --nifti-only`: the whole 32 x 32 zero-filled grid, its geometry (PRESS box, acquired 16 x 16 matrix) in the header |
| `9901_2_1.dicom/` | the sim's synthetic T1 (MNI152 2009c in testcsi35's scanner frame) |

GE sLASER TE 30, so the default basis applies. Segment, then fit, as for any study. The
regional results should match the P-file study `mrsi_sims/sim_cortical` series 8 (e.g.
wm75 NAA/tCr 1.04, ACC 0.97 per-voxel mean).

Built by `scripts/examples/make_nifti_examples.py`.
"""

SIEMENS_README = """# NIfTI-MRS Siemens example (Osprey-MRSI)

Osprey-MRSI's Siemens TE 35 MRSI example
(github.com/HJZollner/osprey-mrsi, `exampledata/mrsi/Siemens/TE_35`, MIT licence), as a
foreign NIfTI-MRS grid for SpectroSurfer. It is a single 16 x 16 slice, PRESS TE 35 / TR 1700
at 2.9 T, reconstructed and coil-combined on the scanner (RDA, converted by spec2nii
0.8.7). There is no water reference, so results are ratios to tCr only.

| File | What |
|---|---|
| `siemens_te35_mrsi.nii.gz` | the grid. InstitutionName, PatientSex and PatientWeight are removed from its header; the spectra and affine are unchanged |
| `siemens_te35_mrsi.geometry.json` | the sidecar (`mrsi-nifti-geometry`): acquired matrix 16 x 16 (not zero-filled); the excited block, file voxels 4-11 on both axes (80 x 80 mm, from the NAA map; the RDA records no PRESS box); `basis` |
| `osprey_siemens_press35.basis` | Osprey's PRESS TE 35 basis (`BASIS_Siemens_UnEdited_PRESS_GABA35_noMM.mat`) converted for LCModel (`io/osprey_basis.py`), metabolite names as ours; LCModel adds its own MM/lipids |
| `T2w_anat.nii.gz` | Osprey's anatomy for this example. It is a T2w, not a T1, so the study is not segmented: per-voxel fits only, no regions |

The default (GE sLASER TE 30) basis does not fit this file; without the sidecar's
`basis` the fit is refused. Expected: 49 analysed voxels (7 x 7, the largest odd block in
the 8 x 8 excited block), median tNAA/tCr ~1.48.

Built by `scripts/examples/make_nifti_examples.py`.
"""


def build_sim(dest: Path) -> None:
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["uv", "run", "--extra", "imaging", "mrsi-recon", "--data-dir", str(SIM), "--pfile",
                        str(SIM / "9901_8_1_pfile.7" / "P00008.7"), "--scan-id", "sim_cortical_8",
                        "--out-dir", t, "--nifti-mrs", "--nifti-only"], check=True)
        shutil.copyfile(Path(t) / "sim_cortical_8_mrsi.nii.gz", dest / "sim_cortical_8_mrsi.nii.gz")
    shutil.copytree(SIM / "9901_2_1.dicom", dest / "9901_2_1.dicom")
    (dest / "README.md").write_text(SIM_README)


def strip_header(src: Path, dst: Path) -> list[str]:
    img = nib.load(str(src))
    ext = next(e for e in img.header.extensions if e.get_code() == 44)
    hdr = json.loads(ext.get_content())
    gone = [k for k in STRIP if k in hdr]
    for k in gone:
        hdr.pop(k)
    new_hdr = img.header.copy()
    new_hdr.extensions.clear()
    new_hdr.extensions.append(nib.nifti1.Nifti1Extension(44, json.dumps(hdr).encode()))
    data = np.asarray(img.dataobj)
    out = type(img)(data, img.affine, new_hdr)
    nib.save(out, str(dst))
    back = nib.load(str(dst))
    assert np.array_equal(np.asarray(back.dataobj), data) and np.allclose(back.affine, img.affine)
    left = json.loads(next(e for e in back.header.extensions if e.get_code() == 44).get_content())
    assert not any(k in left for k in STRIP) and left.get("EchoTime") == hdr.get("EchoTime")
    return gone


def build_siemens(dest: Path) -> None:
    dest.mkdir(parents=True)
    grid = dest / "siemens_te35_mrsi.nii.gz"
    gone = strip_header(SIEMENS / "mrs_nii" / "1sl_metabolite_mrsi_raw_act.nii.gz", grid)
    print(f"# header: removed {', '.join(gone) or 'nothing'}")
    basis = dest / "osprey_siemens_press35.basis"
    print("# basis:", " ".join(basis_from_osprey(SIEMENS_BASIS, basis)))
    write_sidecar(grid, acquired_matrix=(16, 16), press_cells=(4, 11, 4, 11))
    write_sidecar_basis(grid, basis)
    shutil.copyfile(SIEMENS / "anat_nii" / "T2w_anat.nii.gz", dest / "T2w_anat.nii.gz")
    (dest / "README.md").write_text(SIEMENS_README)
    assert NiftiMRS(grid).echo_time_s == 0.035


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("~/Desktop/MRS_data"))
    ap.add_argument("--replace", action="store_true", help="rebuild example folders that exist")
    a = ap.parse_args()
    out = a.out.expanduser()
    for name, build in (("nifti-mrs sim example", build_sim), ("nifti-mrs Siemens Osprey example", build_siemens)):
        dest = out / name
        if dest.exists():
            if not a.replace:
                print(f"# {dest} exists; --replace to rebuild")
                continue
            shutil.rmtree(dest)
        build(dest)
        print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
