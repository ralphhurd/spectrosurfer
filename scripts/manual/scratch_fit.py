"""A real Scratch-workspace experiment for the manual's workspace section (11.9).

Fits testcsi35 series 8 into the private root's Scratch outputs, the way the web
app builds a Scratch fit (``web.jobs.fit_steps`` with the common outputs as the
baseline, so the common segmentation is reused read-only), with one non-default
recon option, so the comparison with the common fit has something to show:
``--ecc-water-centred``. Then sets the scan's reference to the common fit, as
"Compare with the agreed fit" does in the browser.

Writes only under ``WORK/private``. Run after make_roots.py.
"""
import json
import subprocess
import sys
from pathlib import Path

from _common import PRIVATE, ROOT_DATA, ROOT_OUT
from mrsi_pipeline.web.jobs import fit_steps
from mrsi_pipeline.workspaces import private_dirs

STUDY, SCAN, OPTION = "testcsi35", "testcsi35_8", "--ecc-water-centred"

pdata, sout, pout = private_dirs(PRIVATE)
for d in (pdata, sout, pout):
    d.mkdir(parents=True, exist_ok=True)

# Which acquisition is series 8: the one whose P-file the common fit used.
manifest = json.loads((ROOT_OUT / f"{SCAN}_recon_manifest.json").read_text())
pfile_name = Path(manifest["pfile"]).name
from mrsi_pipeline.io.sources import resolve_data_dir, staged_mrsi_pfiles  # noqa: E402

_s, staged, _ = resolve_data_dir(ROOT_DATA / STUDY)
idents = [i for i, p in staged_mrsi_pfiles(staged) if p.name == pfile_name]
if len(idents) != 1:
    raise SystemExit(f"series 8 not found by P-file {pfile_name}: {idents}")

steps = fit_steps(STUDY, ROOT_DATA / STUDY, sout, idents, do_svs=False, baseline_root=ROOT_OUT)
bindir = Path(sys.executable).parent
for st in steps:
    argv = st.argv + ([OPTION] if st.program == "mrsi-recon" else [])
    print(f"== {st.label}: {st.program} {' '.join(argv)}", flush=True)
    subprocess.run([str(bindir / st.program), *argv], check=True)

# The comparison with the agreed fit, exactly as the browser's "common <scan>" choice.
from mrsi_pipeline.quant.reference import apply_reference  # noqa: E402

sid = next(st.argv[st.argv.index("--scan-id") + 1] for st in steps if st.program == "mrsi-recon")
print(apply_reference(sout, sid, {"kind": "scan", "scan": SCAN, "root": str(ROOT_OUT),
                                  "label": f"common {SCAN}"}))
print("scratch fit done:", sout, sid)
