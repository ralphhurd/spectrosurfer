import numpy as np
from pathlib import Path
from mrsi_pipeline.io.config import all_pfiles
from mrsi_pipeline.imaging.pfile import read_mrsi_geometry
from mrsi_pipeline.recon.recon import reconstruct
from mrsi_pipeline.recon.ecc import ECCSettings
from mrsi_pipeline.recon.phase import repair_water_phase
S = [("testcsi50","MRS_data/testcsi50"),("testcsi51","MRS_data/testcsi51"),
     ("testcsi30","MRS_data/testcsi30"),("testcsi_test","MRS_data/testcsi_test"),
     ("testcsi_legacy","mrsi_data/testcsi_legacy")]
print(f"{'study':15}{'ser':>4}{'n':>5}{'flipped':>9}{'unrepairable':>14}"
      f"{'axis':>7}{'bimod':>7}  untouched")
for name, rel in S:
    d = Path.home()/"Desktop"/rel
    if not d.exists(): continue
    for f in all_pfiles(d):
        if read_mrsi_geometry(f).matrix == (1,1): continue
        r = reconstruct(f, ecc=None, ecc_zf=ECCSettings())
        before = r.fids()
        out, rep = repair_water_phase(before, r.fids_pre_ecc(),
                                      sw=r.layout.spectral_width, hzppm=r.hzppm)
        print(f"{name:15}{f.parent.name.split('_')[1]:>4}{len(out):>5}"
              f"{int(rep.flipped.sum()):>9}{int(rep.unrepairable.sum()):>14}"
              f"{np.degrees(rep.axis):>+7.0f}{rep.bimodality:>7.2f}"
              f"  {np.array_equal(out, before)}")
