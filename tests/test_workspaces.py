"""Workspaces: Common / Scratch / Private (workspaces.py, web/app.create_root_app)."""
from __future__ import annotations

import json
import os
import stat

import pytest

from mrsi_pipeline import workspaces as ws
from mrsi_pipeline.web import jobs

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000d49444154789c636060606000000005000156dd8d3b0000000049454e44ae426082"
)


def _tree(root, scan="demo_8_1", naa="4.2"):
    """One fitted study 'demo' (exam 20099): MRSI regional table, segmentation, figures."""
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{scan}_r_subcort.csv").write_text(f"Col ,Row ,NAA\n9,6,{naa}\n")
    (root / f"{scan}_regional_results.csv").write_text(f"structure,metabolite,conc_mM_est\npcc,NAA,{naa}\n")
    (root / f"{scan}_regional_results_all.csv").write_text(
        f"structure,metabolite,conc_mM_est,conc_mM_sd\npcc,NAA,{naa},0.1\n")
    seg = root / "demo_seg" / "demo" / jobs.SEG_RELPATH
    seg.parent.mkdir(parents=True, exist_ok=True)
    seg.write_bytes(b"labels")
    figs = root / "20099_figures"
    (figs / "editable").mkdir(parents=True, exist_ok=True)
    (figs / f"{scan}_panelA.png").write_bytes(PNG)
    (figs / "20099_panelE.png").write_bytes(PNG)
    (figs / "editable" / f"{scan}_A_mrsi_t1.tif").write_bytes(b"tif")
    (figs / "other_8_1_panelA.png").write_bytes(PNG)       # another study's: never promoted
    (root / "other_8_1_r_subcort.csv").write_text("Col ,Row ,NAA\n1,1,1\n")
    return root


def test_workspaces_without_a_private_root_is_common_only(tmp_path):
    (only,) = ws.workspaces(tmp_path / "data", tmp_path / "out", None)
    assert only.name == ws.COMMON and only.baseline_root is None and not only.can_promote


def test_scratch_and_private_write_to_separate_outputs(tmp_path):
    """A Private study named like a Common one must not mix with the Scratch
    experiments on the Common data (CNI admin review, 2026-12-03)."""
    common, scratch, private = ws.workspaces(tmp_path / "data", tmp_path / "out", tmp_path / "me")
    assert scratch.data_root == common.data_root == tmp_path / "data"
    assert scratch.output_root == tmp_path / "me" / "scratch" / "GUI_output"
    assert private.output_root == tmp_path / "me" / "private" / "GUI_output"
    assert private.data_root == tmp_path / "me" / "MRS_data"
    assert scratch.baseline_root == tmp_path / "out" and scratch.can_promote
    assert not private.can_promote          # private raw data never reaches the common tree


def test_private_root_is_created_owner_only_and_refused_when_open(tmp_path):
    root = ws.ensure_private(tmp_path / "me")
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert (root / "MRS_data").is_dir()
    assert (root / "scratch" / "GUI_output").is_dir() and (root / "private" / "GUI_output").is_dir()
    os.chmod(root, 0o755)
    with pytest.raises(SystemExit, match="accessible to other users"):
        ws.ensure_private(root)


def test_the_old_shared_private_output_becomes_scratch(tmp_path):
    root = tmp_path / "me"
    (root / "GUI_output").mkdir(parents=True)
    os.chmod(root, 0o700)
    (root / "GUI_output" / "demo_8_1_r_subcort.csv").write_text("x")
    ws.ensure_private(root)
    assert (root / "scratch" / "GUI_output" / "demo_8_1_r_subcort.csv").read_text() == "x"
    assert not (root / "GUI_output").exists()
    empty = tmp_path / "you"
    (empty / "GUI_output").mkdir(parents=True)
    os.chmod(empty, 0o700)
    ws.ensure_private(empty)
    assert not (empty / "GUI_output").exists()


def test_study_outputs_are_the_study_and_its_exam_only(tmp_path):
    out = _tree(tmp_path / "out")
    names = {p.relative_to(out).as_posix() for p in ws.study_outputs(out, "demo", "20099_figures", "20099")}
    assert "demo_8_1_regional_results.csv" in names
    assert f"demo_seg/demo/{jobs.SEG_RELPATH}" in names
    assert "20099_figures/demo_8_1_panelA.png" in names
    assert "20099_figures/20099_panelE.png" in names
    assert "20099_figures/editable/demo_8_1_A_mrsi_t1.tif" in names
    assert not any("other" in n for n in names)


def test_promote_backs_up_what_it_replaces_and_logs(tmp_path):
    common = _tree(tmp_path / "common", naa="4.2")
    scratch = _tree(tmp_path / "scratch", naa="5.0")
    (common / "demo_8_1_extra.txt").write_text("kept")                # not in scratch: untouched
    entry = ws.promote("demo", scratch, common, "20099_figures", "20099", user="rh", note="test")
    assert (common / "demo_8_1_regional_results.csv").read_text().endswith("5.0\n")
    backup = common / entry["backup"]
    assert backup.name.startswith("_backup_") and "promote_demo" in backup.name
    assert (backup / "demo_8_1_regional_results.csv").read_text().endswith("4.2\n")
    assert (common / "demo_8_1_extra.txt").read_text() == "kept"
    assert (common / "other_8_1_r_subcort.csv").is_file()
    log = json.loads((common / "demo_promotions.json").read_text())
    assert log[-1]["user"] == "rh" and log[-1]["note"] == "test" and log[-1]["replaced"] > 0
    again = ws.promote("demo", scratch, common, "20099_figures", "20099", user="rh")
    assert again["replaced"] == again["files"]                          # counted before copying
    assert again["backup"] != entry["backup"]                           # never overwrites a backup
    assert len(json.loads((common / "demo_promotions.json").read_text())) == 2


def test_promote_replaces_common_files_owned_by_someone_else(tmp_path, monkeypatch):
    """On cnivoxel the common files are often another user's: write access to the
    folder is enough, but setting a file's times needs its owner. Promotion must not
    stop half done there (CNI admin review, 2026-12-03)."""
    common = _tree(tmp_path / "common", naa="4.2")
    scratch = _tree(tmp_path / "scratch", naa="5.0")
    theirs = {str(p) for p in common.rglob("*") if p.is_file()}
    real_utime = os.utime

    def utime(path, *a, **k):                    # EPERM on files "we don't own"
        if str(path) in theirs:
            raise PermissionError(1, "Operation not permitted", str(path))
        return real_utime(path, *a, **k)

    monkeypatch.setattr(os, "utime", utime)
    src = scratch / "demo_8_1_regional_results.csv"
    os.utime(src, (1_000_000_000, 1_000_000_000))
    entry = ws.promote("demo", scratch, common, "20099_figures", "20099", user="hw")
    dst = common / "demo_8_1_regional_results.csv"
    assert dst.read_text().endswith("5.0\n") and entry["files"] == entry["replaced"]
    assert int(dst.stat().st_mtime) == 1_000_000_000              # the source's times kept
    assert stat.S_IMODE(dst.stat().st_mode) & 0o060 == 0o060      # group can still write
    assert not [p for p in common.rglob(".*") if p.is_file()]     # no temporary files left
    assert json.loads((common / "demo_promotions.json").read_text())[-1]["user"] == "hw"


def test_a_common_study_has_one_writer_at_a_time(tmp_path):
    """Two people fitting the same common study would mix its files (CNI admin
    review, 2026-12-03): the second is told who holds it, and it frees on close."""
    held = ws.lock_study(tmp_path, "demo", "Fit demo: 8_1")
    assert stat.S_IMODE((tmp_path / ".locks" / "demo.lock").stat().st_mode) & 0o060
    with pytest.raises(ws.StudyBusy, match=r"demo is being written by .*Fit demo: 8_1"):
        ws.lock_study(tmp_path, "demo")
    ws.lock_study(tmp_path, "other").close()     # another study is free
    held.close()
    ws.lock_study(tmp_path, "demo").close()


def test_a_busy_common_study_job_is_refused_not_run(tmp_path):
    import asyncio
    held = ws.lock_study(tmp_path, "demo", "alice's fit")
    ran = []

    async def go():
        jm = jobs.JobManager(None, tmp_path)
        job = jobs.Job(id="j1", kind="fit", base="demo", title="Fit demo", lock_root=tmp_path,
                       build=lambda: ran.append(1) or [])
        await jm._run(job)
        return job

    job = asyncio.run(go())
    held.close()
    assert job.state == "failed" and not ran
    assert any("being written by" in line and "alice's fit" in line for line in job.log)


def test_scratch_fit_reuses_common_segmentation_and_svs_anchor(tmp_path, monkeypatch):
    common = _tree(tmp_path / "common")
    (common / "demo_svs_results.csv").write_text("structure,metabolite\nsvs1,tCr\n")
    (common / "demo_svs1_composition.csv").write_text("tissue,frac\n")
    scratch = tmp_path / "scratch"; scratch.mkdir()
    staged = tmp_path / "staged"; staged.mkdir()
    pf = staged / "P1.7"; pf.write_bytes(b"")
    import mrsi_pipeline.io.sources as sources
    monkeypatch.setattr(sources, "resolve_data_dir", lambda d, **k: (None, staged, None))
    monkeypatch.setattr(sources, "staged_mrsi_pfiles", lambda s: [("8_1", pf)])
    monkeypatch.setattr(sources, "acquisition_scan_id", lambda *a, **k: "demo_8_1")
    steps = jobs.fit_steps("demo", tmp_path / "study", scratch, ["8_1"], False,
                           baseline_root=common)
    project, recon = steps
    assert project.argv[project.argv.index("--labels") + 1].startswith(str(common))
    assert recon.argv[recon.argv.index("--out-dir") + 1] == str(scratch)
    assert (scratch / "demo_svs_results.csv").is_file()                  # anchor seeded
    assert (scratch / "demo_svs1_composition.csv").is_file()


pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from mrsi_pipeline.web.app import create_root_app  # noqa: E402


@pytest.fixture
def roots(tmp_path):
    common = _tree(tmp_path / "GUI_output", naa="4.2")
    me = ws.ensure_private(tmp_path / "me")
    _tree(me / "scratch" / "GUI_output", naa="5.0")
    return common, me


@pytest.fixture
def client(roots):
    common, me = roots
    with TestClient(create_root_app(ws.workspaces(None, common, me))) as c:
        yield c


def test_scratch_svs_links_stay_in_scratch(roots):
    """2026-12-12: the single-voxel fit links were bare /file?path=..., which the root app
    sends to Common, so Scratch showed Common's (older) SVS fits."""
    common, me = roots
    for root in (common, me / "scratch" / "GUI_output"):
        (root / "demo_svs").mkdir()
        (root / "demo_svs" / "demo_svs3.pdf").write_bytes(b"%PDF " + root.name.encode())
    with TestClient(create_root_app(ws.workspaces(None, common, me))) as c:
        page = c.get("/w/scratch/study/demo").text
        assert 'href="/w/scratch/file?path=demo_svs/demo_svs3.pdf"' in page
        assert 'href="/file?path=demo_svs' not in page


def test_root_and_old_links_land_in_common(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/w/common/"
    r = client.get("/study/demo", follow_redirects=False)
    assert r.headers["location"] == "/w/common/study/demo"
    assert client.get("/study/demo").status_code == 200


def test_switcher_and_links_carry_the_workspace(client):
    page = client.get("/w/scratch/study/demo").text
    assert 'href="/w/common/study/demo"' in page          # same study, other workspace
    assert 'href="/w/private/"' in page                   # private: other raw data -> its list
    assert "jobs write to your scratch outputs" in page
    assert 'data-root="/w/scratch"' in page
    assert 'href="/w/scratch/file?path=' in page          # its own files under its own prefix
    assert client.get("/w/scratch/static/app.js").status_code == 200


def test_scratch_shows_the_common_fit_beside_its_own(client):
    page = client.get("/w/scratch/study/demo").text
    assert "Common (agreed) fits" in page
    assert "/w/common/regional/demo_8_1" in page
    assert "promote to common" in page
    common_page = client.get("/w/common/study/demo").text
    assert "Common (agreed) fits" not in common_page and "promote to common" not in common_page


def test_compare_scratch_with_the_common_fit(client, roots):
    common, me = roots
    r = client.post("/w/scratch/reference/demo", data={"kind": "common", "cscan": "demo_8_1"},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/w/scratch/study/demo")
    import pandas as pd
    t = pd.read_csv(me / "scratch" / "GUI_output" / "demo_8_1_regional_results_all.csv")
    assert t["delta_mM"].iloc[0] == pytest.approx(0.8)    # 5.0 scratch - 4.2 common
    page = client.get("/w/scratch/study/demo").text
    assert "common demo_8_1" in page
    # the selector opens on the reference in force, not on "ideal sim truth"
    assert '<option value="common" selected>' in page
    assert '<option value="truth">' in page
    # the common tree is untouched by a scratch comparison
    assert "delta_mM" not in pd.read_csv(common / "demo_8_1_regional_results_all.csv")


def test_promote_page_then_promote(client, roots):
    common, me = roots
    # compared with the common fit first: that comparison must not travel into common
    client.post("/w/scratch/reference/demo", data={"kind": "common", "cscan": "demo_8_1"})
    assert (me / "scratch" / "GUI_output" / "demo_8_1_reference.json").is_file()
    page = client.get("/w/scratch/study/demo/promote").text
    assert "demo_8_1_regional_results.csv" in page and "Replaces" in page
    r = client.post("/w/scratch/study/demo/promote", data={"note": "better ECC"},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/w/common/study/demo")
    assert (common / "demo_8_1_r_subcort.csv").read_text().endswith("5.0\n")
    last = json.loads((common / "demo_promotions.json").read_text())[-1]
    assert last["note"] == "better ECC" and last["user"] == ws.login_name()
    assert not (common / "demo_8_1_reference.json").exists()
    import pandas as pd
    assert "delta_mM" not in pd.read_csv(common / "demo_8_1_regional_results_all.csv")
    # only Scratch promotes
    assert client.get("/w/common/study/demo/promote").status_code == 404
    assert client.post("/w/private/study/demo/promote").status_code == 404


def test_a_scratch_job_writes_only_to_scratch(client, roots, tmp_path, monkeypatch):
    common, me = roots
    captured = {}

    def fake_fit_steps(base, sdir, out_root, idents, svs, **k):
        captured.update(out=out_root, baseline=k.get("baseline_root"))
        return []
    monkeypatch.setattr("mrsi_pipeline.web.app.fit_steps", fake_fit_steps)
    data = tmp_path / "data" / "demo"; data.mkdir(parents=True)
    # a scratch app whose data root holds the raw study
    with TestClient(create_root_app(ws.workspaces(tmp_path / "data", common, me))) as c:
        monkeypatch.setattr("mrsi_pipeline.io.sources.mrsi_acquisitions", lambda d: [("8_1", 1)])
        r = c.post("/w/scratch/jobs/fit", data={"base": "demo", "idents": ["8_1"]})
        assert r.status_code == 200
        jid = r.json()["id"]
        for _ in range(50):
            if c.get(f"/w/scratch/jobs/{jid}").json()["state"] in ("done", "failed"):
                break
        snap = c.get(f"/w/scratch/jobs/{jid}").json()
        assert snap["workspace"] == "scratch" and "[Scratch]" in snap["title"]
    assert captured["out"] == me / "scratch" / "GUI_output" and captured["baseline"] == common


def test_desktop_workspace_switch_points_the_tabs_at_the_tree(qtbot, tmp_path):
    pytest.importorskip("PySide6")
    from mrsi_pipeline.ui.app import AppWindow
    win = AppWindow()
    qtbot.addWidget(win)
    assert win.workspace().name == ws.COMMON and win.recon.out_dir_edit.text() == ""
    win.workspace_combo.setCurrentIndex(win.workspace_combo.findData(ws.SCRATCH))
    scratch = win.workspace()
    assert scratch.name == ws.SCRATCH
    assert win.recon.output_root() == ws.LOCAL_PRIVATE_ROOT / "scratch" / "GUI_output"
    assert win.anatomy.output_root() == win.recon.output_root()      # one tree for every stage
    assert win.recon.browse_start.endswith("MRS_data")
    assert win.anatomy.baseline_root_getter() == scratch.baseline_root
    assert stat.S_IMODE(ws.LOCAL_PRIVATE_ROOT.stat().st_mode) == 0o700
    win.workspace_combo.setCurrentIndex(win.workspace_combo.findData(ws.PRIVATE))
    assert win.recon.browse_start == str(ws.LOCAL_PRIVATE_ROOT / "MRS_data")
    assert win.anatomy.baseline_root_getter() is None
    assert win.recon.output_root() == ws.LOCAL_PRIVATE_ROOT / "private" / "GUI_output"
    # the choice is remembered for the next start
    again = AppWindow()
    qtbot.addWidget(again)
    assert again.workspace().name == ws.PRIVATE
