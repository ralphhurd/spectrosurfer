"""Project the segmentation and fit both runs of a session, per recon variant.

Default variants: ECC on and off, i.e. four fits (default / CSF-null x on / off).
Name others after the session, e.g. ``kirchner`` (overdiscrete B0-corrected
recon, water B0). Identical code and settings otherwise, into
WORK/<session>/ecc_<variant>. GUI_output is only read.

    uv run --extra imaging python refit.py troy_9_18
    uv run --extra imaging python refit.py troy_9_18 kirchner
"""
from _common import RUNS, VARIANTS, out_dir, scan_id, session_from_argv, variants_from_argv
from mrsi_pipeline.cli.segment import main as segment
from mrsi_pipeline.recon.cli import main as recon

name, s = session_from_argv()
variants = variants_from_argv()
labels = s.labels_dir() / "aparc.DKTatlas+aseg.deep.mgz"
for run in RUNS:
    pfile = s.data / f"{getattr(s, run)}.7"
    for ecc in variants:
        out, sid = out_dir(name, ecc), scan_id(name, run)
        out.mkdir(parents=True, exist_ok=True)
        common = ["--data-dir", str(s.data), "--pfile", str(pfile), "--scan-id", sid,
                  "--out-dir", str(out)]
        segment(common + ["--labels", str(labels), "--quiet", "--no-panel-e"])
        # Off means every stage: post-zero-fill and per-coil (acquired-grid ECC is off by default).
        recon(common + VARIANTS[ecc])
        print(f"=== {sid} {ecc} done")
