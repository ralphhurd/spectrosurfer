"""Resolve any on-disk layout to the canonical study directory."""

from __future__ import annotations

import gzip
import io
import os
import zipfile
from pathlib import Path

import pytest

from mrsi_pipeline.io.sources import resolve_study


def _write_pfile_zip(zip_path: Path, exam: int, series: int) -> None:
    """A Flywheel pfile zip: <exam>_<series>_1_pfile.7/P#####.7.gz inside."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    inner = gzip.compress(b"PFILE-BYTES")
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr(f"{exam}_{series}_1_pfile.7/P{10000 + series}.7.gz", inner)


def _write_dicom_zip(zip_path: Path, exam: int, series: int) -> None:
    """A Flywheel dicom zip: <exam>_<series>_1.dicom/<uid>.MR.dcm inside."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr(f"{exam}_{series}_1.dicom/1.2.3.{series}.MR.dcm", b"DICOM")


def test_flywheel_download_is_staged_to_the_canonical_layout(tmp_path):
    """spectrowips/<subject>/<exam>/<acq>/*.zip -> <exam>_<series>_1_pfile.7/P*.7."""
    exam = 32599
    subj = tmp_path / "spectrowips" / "testcsi53"
    ed = subj / str(exam)
    _write_pfile_zip(ed / "R_Subcort_sLASER_30" / f"{exam}_5_1_pfile.7.zip", exam, 5)
    _write_dicom_zip(ed / "T1w 1mm" / f"{exam}_2_1.dicom.zip", exam, 2)

    s = resolve_study(subj, cache=tmp_path / "cache", force=True)

    assert s.layout == "flywheel"
    assert s.exam == str(exam)
    assert s.label == "testcsi53"          # the subject dir, preserved for ref
    # canonical, and the inner .7.gz was gunzipped to a real .7
    pfile = s.data_dir / f"{exam}_5_1_pfile.7" / "P10005.7"
    assert pfile.is_file() and pfile.read_bytes() == b"PFILE-BYTES"
    assert (s.data_dir / f"{exam}_2_1.dicom" / "1.2.3.2.MR.dcm").is_file()


def test_detect_study_names_a_flywheel_source_without_extracting(tmp_path):
    """The GUI needs the layout/label/exam without paying for a 200 MB gunzip."""
    from mrsi_pipeline.io.sources import detect_study

    exam = 32599
    subj = tmp_path / "spectrowips" / "testcsi53"
    _write_pfile_zip(subj / str(exam) / "acq" / f"{exam}_5_1_pfile.7.zip", exam, 5)

    info = detect_study(subj)
    assert info.layout == "flywheel" and info.exam == "32599"
    assert info.label == "testcsi53" and info.n_pfiles == 1
    assert "staged on run" in info.summary()
    # and it did NOT extract anything into a cache
    assert not (tmp_path / "cache").exists()


def test_enumerate_studies_lists_each_subject_in_a_dump(tmp_path):
    """A spectrowips tree with several subjects -> one StudyInfo per exam,
    each with the exam dir to resolve; a single study -> one entry."""
    from mrsi_pipeline.io.sources import enumerate_studies

    sw = tmp_path / "spectrowips"
    for subj, exam, nser in [("testcsi53", 32599, (5, 6)), ("testcsi40", 25986, (5,))]:
        for s in nser:
            _write_pfile_zip(sw / subj / str(exam) / "acq" / f"{exam}_{s}_1_pfile.7.zip",
                             exam, s)

    studies = enumerate_studies(sw)
    assert len(studies) == 2
    by_label = {s.label: s for s in studies}
    assert by_label["testcsi53"].exam == "32599" and by_label["testcsi53"].n_pfiles == 2
    assert by_label["testcsi53"].path == sw / "testcsi53" / "32599"
    assert by_label["testcsi40"].exam == "25986"

    # a single subject dir is one study, keyed to its own root
    one = enumerate_studies(sw / "testcsi53")
    assert len(one) == 1 and one[0].label == "testcsi53"


def test_a_simulated_study_resolves_in_place(tmp_path):
    # mrsi-sim-pfile writes <cell>/sim_pfile.7/P00000.7: not the canonical
    # <exam>_<series>_<n> name, but a P-file directory all the readers accept.
    cell = tmp_path / "sim_fw050_nz100_s0"
    (cell / "sim_pfile.7").mkdir(parents=True)
    (cell / "sim_pfile.7" / "P00000.7").write_bytes(b"\0" * 16)
    s = resolve_study(cell, cache=tmp_path / "cache")
    assert s.layout == "standard" and not s.staged and s.data_dir == cell.resolve()


def test_standard_layout_is_returned_as_is(tmp_path):
    """Already <exam>_<series>_*pfile.7/ -> no staging, dir name is the label."""
    (tmp_path / "study" / "32599_5_1_pfile.7").mkdir(parents=True)
    (tmp_path / "study" / "32599_5_1_pfile.7" / "P1.7").write_bytes(b"x")

    s = resolve_study(tmp_path / "study", cache=tmp_path / "cache")

    assert s.layout == "standard" and s.staged is False
    assert s.data_dir == (tmp_path / "study").resolve()
    assert s.label == "study"


def test_a_directory_with_no_pfiles_is_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no P-files"):
        resolve_study(tmp_path / "empty", cache=tmp_path / "cache")


def test_mrsi_acquisitions_lists_duplicate_series_separately(tmp_path):
    """A study can hold two MRSI of the SAME series (different flips/ROIs). They
    must list as distinct acquisitions (N_1/N_2), not collapse to one series."""
    from mrsi_pipeline.io.sources import mrsi_acquisitions, staged_mrsi_pfiles

    study = tmp_path / "dup"
    for name in ("20061_4_1_pfile.7", "20061_4_2_pfile.7", "20061_5_1_pfile.7"):
        d = study / name
        d.mkdir(parents=True)
        (d / "P1.7").write_bytes(b"")

    # 4_1/4_2 disambiguated, unique series 5 stays plain "5".
    assert mrsi_acquisitions(study) == [("4_1", 4), ("4_2", 4), ("5", 5)]
    # The staged mapping lines up ident -> P-file dir.
    staged = [(i, p.parent.name) for i, p in staged_mrsi_pfiles(study)]
    assert staged == [("4_1", "20061_4_1_pfile.7"),
                      ("4_2", "20061_4_2_pfile.7"),
                      ("5", "20061_5_1_pfile.7")]


def test_flywheel_acquisitions_list_only_mrsi_by_label(tmp_path):
    """When the zipped P-file header cannot be read (these fakes have none), MRSI/
    SVS is split by the CNI acquisition-folder name: 'MRSI ...' kept, 'SV ...'
    dropped."""
    from mrsi_pipeline.io.sources import mrsi_acquisitions

    exam = 25838
    ed = tmp_path / "spectrowips" / "testcsi35" / str(exam)
    labels = {
        4: "MRSI R Subcort sLASER 30 CHESS",
        6: "MRSI L Subcort sLASER 30 CHESS",
        8: "MRSI Cortical sLASER 30 CHESS",
        9: "SV R DLPFC sLASER 30",
        15: "SV ACC sLASER 30",
    }
    for series, label in labels.items():
        _write_pfile_zip(ed / label / f"{exam}_{series}_1_pfile.7.zip", exam, series)

    assert mrsi_acquisitions(ed) == [("4", 4), ("6", 6), ("8", 8)]  # SV 9/15 dropped


def test_flywheel_acquisitions_split_by_the_header_matrix(tmp_path, monkeypatch):
    """Subcortical CNI studies name acquisitions by protocol and voxel, not
    'MRSI'/'SV': R_Subcort_sLASER_30 is the grid, _C13/_R13/_SVS are voxels. The
    label cannot tell them apart, so the matrix read from each zip's header
    decides; it listed five single voxels under "Series to fit" for testcsi53."""
    from mrsi_pipeline.io import sources
    from mrsi_pipeline.io.sources import mrsi_acquisitions

    exam = 32599
    ed = tmp_path / "spectrowips" / "testcsi53" / str(exam)
    acqs = {5: "R_Subcort_sLASER_30", 6: "R_Subcort_sLASER_30_SVS",
            7: "R_Subcort_sLASER_30_C13", 9: "R_Subcort_sLASER_30_R13",
            11: "R_Subcort_sLASER_30_R13_1", 12: "R_Subcort_sLASER_30_R13_1"}
    for series, label in acqs.items():
        _write_pfile_zip(ed / label / f"{exam}_{series}_1_pfile.7.zip", exam, series)
    monkeypatch.setattr(sources, "_zip_pfile_matrix",
                        lambda z: (16, 16) if z.name.startswith(f"{exam}_5_") else (1, 1))

    assert mrsi_acquisitions(ed) == [("5", 5)]


_TESTCSI53 = Path("/Users/ralphh/Desktop/MRS_data/cni/spectrowips/testcsi53")


@pytest.mark.skipif(not _TESTCSI53.is_dir(), reason="testcsi53 Flywheel data absent")
def test_flywheel_header_is_read_from_the_zip_without_extracting():
    """The real dump: only series 5 is a 16x16 grid; 6-12 are single voxels."""
    from mrsi_pipeline.io.sources import _zip_pfile_matrix, mrsi_acquisitions

    zips = sorted((_TESTCSI53 / "32599").rglob("*_pfile.7.zip"))
    matrices = {z.name.split("_")[1]: _zip_pfile_matrix(z) for z in zips}
    assert matrices.pop("5") == (16, 16)
    assert set(matrices.values()) == {(1, 1)}
    assert mrsi_acquisitions(_TESTCSI53) == [("5", 5)]


def test_base_scan_id_is_series_less_for_a_standard_study(tmp_path):
    from mrsi_pipeline.io.sources import base_scan_id

    study = tmp_path / "mystudy"
    for s in (4, 5):
        d = study / f"20061_{s}_1_pfile.7"
        d.mkdir(parents=True)
        (d / "P1.7").write_bytes(b"")
    assert base_scan_id(study) == "mystudy"   # no series suffix


_TROY = Path("/Users/ralphh/Desktop/MRS_data/troy_3t2_csf_null_9_14_26")


@pytest.mark.skipif(not (_TROY / "P13824.7").exists(), reason="troy data absent")
def test_scanner_export_symlinks_by_header(tmp_path):
    """Raw P#####.7 + bare numbered DICOM dirs -> canonical, exam from header."""
    from mrsi_pipeline.io import config as C

    s = resolve_study(_TROY, cache=tmp_path / "cache", force=True)
    assert s.layout == "scanner_export"
    assert s.exam == "20061"                       # from the P-file header
    assert s.label == "troy_3t2_csf_null_9_14_26"  # parent dir, preserved
    names = {p.parent.name for p in C.all_pfiles(s.data_dir)}
    # duplicate series 3 and 4 are disambiguated, not overwritten
    assert {"20061_3_1_pfile.7", "20061_3_2_pfile.7",
            "20061_4_1_pfile.7", "20061_4_2_pfile.7"} <= names
    assert (s.data_dir / "20061_2_1.dicom").is_dir()   # the T1 series


@pytest.mark.skipif(not (_TROY / "P13824.7").exists(), reason="troy data absent")
def test_mrsi_acquisitions_picks_up_an_UNSTAGED_scanner_export():
    """The reported bug: the GUI listed no MRSI for an unstaged source. Series 3
    is SVS (excluded); series 4 has two MRSI passes -> 4_1/4_2."""
    from mrsi_pipeline.io.sources import mrsi_acquisitions

    assert mrsi_acquisitions(_TROY) == [("4_1", 4), ("4_2", 4)]


def _write_manifest(root: Path, scan_id: str, pfile: str) -> Path:
    import json

    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{scan_id}_recon_manifest.json"
    path.write_text(json.dumps({"pfile": pfile}))
    return path


def test_acquisition_scan_id_defaults_and_reuses_the_name_on_disk(tmp_path):
    """testcsi53's one MRSI was fitted as testcsi53_5 while its single voxels were
    mislisted, then as testcsi53 after the fix. An acquisition already fitted keeps
    the name it has; a study never fitted gets the default."""
    from mrsi_pipeline.io.sources import acquisition_scan_id

    staged = "/tmp/stage/32599_5_1_pfile.7/P88064.7"
    out = tmp_path / "out"
    # defaults: series-less for one MRSI, suffixed for several
    assert acquisition_scan_id("t53", "5", staged, single=True, out_root=out) == "t53"
    assert acquisition_scan_id("t53", "5", staged, single=False, out_root=out) == "t53_5"
    assert acquisition_scan_id("t53", "5", staged, single=True, out_root=None) == "t53"

    # fitted earlier under the suffixed name (staged elsewhere): keep it
    _write_manifest(out, "t53_5", "/var/other/32599_5_1_pfile.7/P88064.7")
    assert acquisition_scan_id("t53", "5", staged, single=True, out_root=out) == "t53_5"

    # both names on disk for this acquisition: the default wins
    _write_manifest(out, "t53", "/var/other/32599_5_1_pfile.7/P88064.7")
    assert acquisition_scan_id("t53", "5", staged, single=True, out_root=out) == "t53"
    assert acquisition_scan_id("t53", "5", staged, single=False, out_root=out) == "t53_5"

    # a manifest of a DIFFERENT acquisition under the default name is not reused
    other = tmp_path / "out2"
    _write_manifest(other, "t53_5", "/var/other/32599_6_1_pfile.7/P90000.7")
    assert acquisition_scan_id("t53", "5", staged, single=True, out_root=other) == "t53"


def test_completed_fits_lists_one_acquisition_once(tmp_path):
    """Two fits of one acquisition (same P-file in their manifests) list once,
    the newer kept; a different acquisition, or another study's recycled P-file
    number, is not touched."""
    import os

    from mrsi_pipeline.io.config import completed_fits

    pf = "/s/32599_5_1_pfile.7/P88064.7"
    for sid, p, age in (("t53_5", pf, 100), ("t53", pf, 200),
                        ("t53_7", "/s/32599_7_1_pfile.7/P90000.7", 50),
                        ("t5", pf, 10)):                  # another study, same name
        (tmp_path / f"{sid}_r_subcort.csv").write_text("x")
        m = _write_manifest(tmp_path, sid, p)
        os.utime(m, (age, age))
    assert completed_fits(tmp_path, base="t53") == ["t53", "t53_7"]
    assert completed_fits(tmp_path, base="t5") == ["t5"]


def test_scanner_export_is_restaged_fresh(tmp_path, monkeypatch):
    """A stale staged entry (e.g. named from a misread header) must not survive
    into the next run, where it would be discovered as a second voxel."""
    from mrsi_pipeline.io import sources as S

    root = tmp_path / "34502_26_1_pfile.7"
    root.mkdir()
    (root / "P54272.7").write_bytes(b"x")
    cache = tmp_path / "cache"
    stale = cache / root.name / "-31034_26_1_pfile.7"
    stale.mkdir(parents=True)
    (stale / "P54272.7").symlink_to(root / "P54272.7")
    monkeypatch.setattr(S, "_pfile_exam_series", lambda p: (34502, 26))
    s = S.resolve_study(root, cache=cache)
    assert sorted(p.name for p in s.data_dir.iterdir()) == ["34502_26_1_pfile.7"]
    assert (root / "P54272.7").exists()                 # the source is untouched


def test_flywheel_session_named_unknown_is_a_study(tmp_path):
    """Flywheel exports a session with no exam label as ``unknown`` (testcsi57):
    it is still that subject's study, and the exam comes from the zip names."""
    from mrsi_pipeline.io.sources import detect_study, enumerate_studies

    exam = 34812
    tree = tmp_path / "spectrowips"
    _write_pfile_zip(tree / "testcsi57" / "unknown" / "R_Subcort_sLASER_30"
                     / f"{exam}_11_1_pfile.7.zip", exam, 11)
    _write_pfile_zip(tree / "testcsi53" / "32599" / "acq" / "32599_5_1_pfile.7.zip", 32599, 5)

    info = detect_study(tree / "testcsi57")
    assert info.layout == "flywheel" and info.exam == str(exam)
    assert info.label == "testcsi57" and info.n_pfiles == 1
    found = {(i.label, i.exam) for i in enumerate_studies(tree)}
    assert found == {("testcsi57", str(exam)), ("testcsi53", "32599")}
    s = resolve_study(tree / "testcsi57", cache=tmp_path / "cache", force=True)
    assert s.layout == "flywheel" and s.label == "testcsi57" and s.exam == str(exam)
