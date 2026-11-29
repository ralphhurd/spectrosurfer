"""freq_dir 1 on a subcortical MRSI is flagged (RH, 2026-11-29); nothing else is."""
import json

from mrsi_pipeline.analysis.gates import freq_dir_warning
from mrsi_pipeline.web.discovery import scan_warnings


def test_freq_dir_warning_only_for_swapped_subcortical():
    assert freq_dir_warning(1, "R_Subcort_sLASER_30") is not None
    assert freq_dir_warning(1, "MRSI R Subcort sLASER 30 CHESS") is not None
    assert freq_dir_warning(1, "Bilat_Subcort_sLASER_30") is not None
    assert freq_dir_warning(2, "R_Subcort_sLASER_30") is None
    assert freq_dir_warning(1, "MRSI Cortical sLASER 30 CHESS") is None
    assert freq_dir_warning(None, "R_Subcort_sLASER_30") is None


def test_scan_warnings_reads_manifest_and_older_manifests(tmp_path):
    new = {"acquisition_warnings": ["x"]}
    (tmp_path / "a_recon_manifest.json").write_text(json.dumps(new))
    assert scan_warnings(tmp_path, "a") == ["x"]
    # an older manifest with freq_dir recorded but no warnings field
    old = {"acquisition": {"freq_dir": 1}, "quality_gate": {"series_desc": "R_Subcort_sLASER_30"}}
    (tmp_path / "b_recon_manifest.json").write_text(json.dumps(old))
    assert len(scan_warnings(tmp_path, "b")) == 1
    # P-file unreachable and no freq_dir: claim nothing
    (tmp_path / "c_recon_manifest.json").write_text(json.dumps({"pfile": "/nonexistent/P1.7"}))
    assert scan_warnings(tmp_path, "c") == []
    assert scan_warnings(tmp_path, "missing") == []
