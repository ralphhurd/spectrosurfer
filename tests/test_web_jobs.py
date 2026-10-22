"""Web GUI Phase 2 (compute jobs) — gated on the optional `web` extra."""

from __future__ import annotations

import asyncio
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from mrsi_pipeline.web import jobs  # noqa: E402
from mrsi_pipeline.web.app import create_app  # noqa: E402


def test_segment_steps_argv(tmp_path):
    (steps,) = jobs.segment_steps("demo", tmp_path / "study", tmp_path / "out")
    assert steps.program == "mrsi-segment"
    assert "--segment-only" in steps.argv
    assert steps.argv[steps.argv.index("--scan-id") + 1] == "demo"
    assert "--resegment" not in steps.argv        # default reuses the cache


def test_segment_steps_resegment_forces_rerun(tmp_path):
    # "Re-segment" must pass --resegment, or the CLI reuses the cache and no-ops.
    (steps,) = jobs.segment_steps("demo", tmp_path / "s", tmp_path / "o", resegment=True)
    assert "--resegment" in steps.argv


def test_fit_steps_sequence_and_labels(tmp_path, monkeypatch):
    out = tmp_path / "out"
    seg = out / "demo_seg" / "demo" / jobs.SEG_RELPATH
    seg.parent.mkdir(parents=True)
    seg.write_bytes(b"labels")                      # segmentation present
    staged = tmp_path / "staged"
    staged.mkdir()
    p1, p2 = staged / "P1.7", staged / "P2.7"
    p1.write_bytes(b""); p2.write_bytes(b"")
    monkeypatch.setattr("mrsi_pipeline.io.sources.resolve_data_dir",
                        lambda d, **k: (None, staged, None))
    monkeypatch.setattr("mrsi_pipeline.io.sources.staged_mrsi_pfiles",
                        lambda s: [("8_1", p1), ("8_2", p2)])

    steps = jobs.fit_steps("demo", tmp_path / "study", out, ["8_1"], do_svs=True)
    assert [s.label for s in steps] == ["project 8_1", "recon + fit 8_1", "single-voxel fit"]
    assert "--labels" in steps[0].argv                # project reuses the segmentation
    assert steps[1].program == "mrsi-recon"
    assert "--no-water-scale" not in steps[2].argv    # labels present → water-scale on


def test_fit_steps_svs_only_without_segmentation(tmp_path):
    steps = jobs.fit_steps("demo", tmp_path / "study", tmp_path / "out", [], do_svs=True)
    assert [s.label for s in steps] == ["single-voxel fit"]
    assert "--no-water-scale" in steps[0].argv        # no labels → tCr ratios only


def _run_job(out, build):
    """Drive one job through the manager to a terminal state; return the Job."""
    async def scenario():
        jm = jobs.JobManager(None, out)
        jm.start()
        job = jobs.Job(id=jm.new_id(), kind="fit", base="demo", title="test job", build=build)
        jm.submit(job)
        for _ in range(400):
            if job.state in ("done", "failed"):
                break
            await asyncio.sleep(0.02)
        if jm._task:
            jm._task.cancel()
        return job
    return asyncio.run(scenario())


def test_job_runs_subprocess_and_completes(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    csv = out / "demo_1_r_subcort.csv"
    code = ("import sys,pathlib; pathlib.Path(sys.argv[1]).write_text('Col,Row\\n1,1\\n');"
            "print('reconstructing'); print('wrote results')")
    job = _run_job(out, lambda: [jobs.Step("fit demo", sys.executable, ["-c", code, str(csv)])])
    assert job.state == "done" and job.returncode == 0
    assert csv.is_file()
    assert any("wrote results" in line for line in job.log)
    assert job.log[-1] == "✓ done"


def test_job_marks_failure_and_captures_log(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    job = _run_job(out, lambda: [jobs.Step(
        "boom", sys.executable, ["-c", "print('starting'); import sys; sys.exit(3)"])])
    assert job.state == "failed" and job.returncode == 3
    assert any("starting" in line for line in job.log)


def test_routes_reject_compute_without_raw_data(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    (out / "demo_svs_results.csv").write_text("structure,metabolite\nsvs1,NAA\n")
    with TestClient(create_app(None, out)) as c:      # data_root None → cannot compute
        assert c.post("/jobs/segment", data={"base": "demo"}).status_code == 400
        assert c.post("/jobs/fit", data={"base": "demo", "svs": "true"}).status_code == 400
        assert c.get("/jobs").json() == []
        assert c.get("/jobs/nope").status_code == 404


def test_nested_flywheel_studies_can_be_computed(tmp_path):
    # svid3 keeps the CNI studies two levels down (MRS_data/cni/spectrowips/
    # <subject>/<exam>) beside top-level ones like troy. Before 2026-09-28 they
    # were listed but offered no Compute section, because only data_root/<base>
    # counted as "the raw study is on the server".
    data = tmp_path / "MRS_data"
    for subject, exam in (("testcsi98", "25800"), ("testcsi99", "25838")):
        acq = data / "cni" / "spectrowips" / subject / exam / "MRSI Cortical sLASER 30"
        acq.mkdir(parents=True)
        (acq / f"{exam}_8_1_pfile.7.zip").write_bytes(b"")
    out = tmp_path / "out"; out.mkdir()
    with TestClient(create_app(data, out)) as c:
        assert "testcsi99" in c.get("/").text
        page = c.get("/study/testcsi99").text
        assert 'class="compute"' in page                 # the Compute section is offered
    from mrsi_pipeline.web import discovery
    view = discovery.find_study(data, out, "testcsi99")
    assert view.source == data / "cni" / "spectrowips" / "testcsi99" / "25838"


def test_queue_order_and_what_a_queued_job_waits_for():
    jm = jobs.JobManager(None, ".")
    a = jobs.Job(id="job1", kind="fit", base="s1", title="Fit s1", state="running")
    b = jobs.Job(id="job2", kind="segment", base="s2", title="Re-segment s2")
    c = jobs.Job(id="job3", kind="fit", base="s2", title="Fit s2", state="done")
    for j in (a, b, c):
        jm.jobs[j.id] = j
        jm._order.append(j.id)
    assert [j.id for j in jm.active()] == ["job1", "job2"]
    assert [j.title for j in jm.ahead_of(b)] == ["Fit s1"]
    assert jm.ahead_of(a) == []                       # running: nothing ahead


def test_study_page_reattaches_to_its_live_job_and_warns_when_busy(tmp_path):
    """Leaving the page and coming back used to show idle buttons over a live job, and
    a second click queued silently behind it -- 'Re-segment didn't run'."""
    data = tmp_path / "MRS_data"
    for subject, exam in (("testcsi98", "25800"), ("testcsi99", "25838")):
        acq = data / "cni" / "spectrowips" / subject / exam / "MRSI Cortical sLASER 30"
        acq.mkdir(parents=True)
        (acq / f"{exam}_8_1_pfile.7.zip").write_bytes(b"")
    out = tmp_path / "out"; out.mkdir()
    app = create_app(data, out)
    with TestClient(app) as c:
        jm = app.state.jobs
        running = jobs.Job(id="job7", kind="fit", base="testcsi98", title="Fit testcsi98",
                           state="running")
        jm.jobs[running.id] = running
        jm._order.append(running.id)
        own = c.get("/study/testcsi98").text
        assert 'data-active="job7"' in own
        other = c.get("/study/testcsi99").text
        assert "data-active" not in other and "Fit testcsi98" in other   # busy note


def test_the_server_device_reaches_browser_segmentation_jobs(tmp_path, monkeypatch):
    # mrsi-web --device cuda: every segmentation started from the browser uses it.
    data = tmp_path / "MRS_data"
    acq = data / "cni" / "spectrowips" / "testcsi99" / "25838" / "MRSI Cortical sLASER 30"
    acq.mkdir(parents=True)
    (acq / "25838_8_1_pfile.7.zip").write_bytes(b"")
    out = tmp_path / "out"; out.mkdir()
    app = create_app(data, out, device="cuda")
    submitted = []
    monkeypatch.setattr(app.state.jobs, "submit", submitted.append)
    with TestClient(app) as c:
        assert c.post("/jobs/segment", data={"base": "testcsi99"}).status_code == 200
    (job,) = submitted
    assert "cuda" in job.title
    (step,) = job.build()
    assert step.argv[step.argv.index("--device") + 1] == "cuda"


def test_mrsi_web_device_option_and_auto_detection(monkeypatch):
    from mrsi_pipeline.segmentation import fastsurfer
    from mrsi_pipeline.web.cli import build_parser

    assert build_parser().parse_args([]).device == "cpu"          # unchanged default
    assert build_parser().parse_args(["--device", "auto"]).device == "auto"
    monkeypatch.setattr(fastsurfer, "cuda_available", lambda: True)
    assert fastsurfer.resolve_device("auto") == "cuda"
    monkeypatch.setattr(fastsurfer, "cuda_available", lambda: False)
    assert fastsurfer.resolve_device("auto") == "cpu"
    assert fastsurfer.resolve_device("cuda") == "cuda"
    with pytest.raises(ValueError):
        fastsurfer.resolve_device("mps")


def test_server_workers_reach_browser_recon_fits(tmp_path, monkeypatch):
    import mrsi_pipeline.io.sources as sources

    staged = tmp_path / "staged"; staged.mkdir()
    pf = staged / "P1.7"; pf.write_bytes(b"")
    monkeypatch.setattr(sources, "resolve_data_dir", lambda d: (None, staged, None))
    monkeypatch.setattr(sources, "staged_mrsi_pfiles", lambda s: [("8_1", pf)])
    monkeypatch.setattr(sources, "acquisition_scan_id", lambda *a, **k: "demo")
    steps = jobs.fit_steps("demo", tmp_path / "study", tmp_path / "out", ["8_1"], False,
                           workers=18)
    recon = [s for s in steps if s.program == "mrsi-recon"][0]
    assert recon.argv[recon.argv.index("--workers") + 1] == "18"
    default = jobs.fit_steps("demo", tmp_path / "study", tmp_path / "out", ["8_1"], False)
    assert "--workers" not in [s for s in default if s.program == "mrsi-recon"][0].argv


def test_studies_in_a_container_folder_can_be_computed(tmp_path):
    # The simulated studies live one level down (MRS_data/mrsi_sims/sim_cortical,
    # beside truth/ and a README). The container itself is no study, so before
    # 2026-10-22 sim_cortical was output-only: listed, but no Compute section.
    data = tmp_path / "MRS_data"
    sim = data / "mrsi_sims" / "sim_demo"
    for series in (8, 15):
        d = sim / f"9901_{series}_1_pfile.7"
        d.mkdir(parents=True)
        (d / "P09901.7").write_bytes(b"")
    (data / "mrsi_sims" / "truth" / "sim_demo").mkdir(parents=True)
    (data / "mrsi_sims" / "README.md").write_text("sims")
    out = tmp_path / "out"; out.mkdir()
    with TestClient(create_app(data, out)) as c:
        assert "sim_demo" in c.get("/").text
        assert 'class="compute"' in c.get("/study/sim_demo").text
    from mrsi_pipeline.web import discovery
    view = discovery.find_study(data, out, "sim_demo")
    assert view.source == sim and view.layout == "standard"
    assert discovery.find_study(data, out, "truth") is None      # not a study


def test_a_sim_is_fitted_on_its_ground_truth_labels(tmp_path, monkeypatch):
    """truth/<study>/labels.nii.gz is a sim's segmentation: no FastSurfer, and
    both the projection and the single-voxel step get those labels."""
    from mrsi_pipeline.web import jobs as J

    data = tmp_path / "MRS_data"
    sim = data / "mrsi_sims" / "sim_demo"
    d = sim / "9901_8_1_pfile.7"; d.mkdir(parents=True)
    (d / "P09901.7").write_bytes(b"")
    truth = data / "mrsi_sims" / "truth" / "sim_demo"; truth.mkdir(parents=True)
    (truth / "labels.nii.gz").write_bytes(b"")
    out = tmp_path / "out"; out.mkdir()

    assert J.labels_path(out, "sim_demo", sim) == truth / "labels.nii.gz"
    assert J.labels_path(out, "sim_demo") is None          # not without the source
    with TestClient(create_app(data, out)) as c:
        page = c.get("/study/sim_demo").text
        assert "ground-truth labels" in page and 'data-action="segment"' not in page
        assert c.post("/jobs/segment", data={"base": "sim_demo"}).status_code == 400

    import mrsi_pipeline.io.sources as S
    monkeypatch.setattr(S, "resolve_data_dir", lambda p: (None, p, None))
    monkeypatch.setattr(S, "staged_mrsi_pfiles", lambda p: [("8", p / "9901_8_1_pfile.7" / "P09901.7")])
    steps = J.fit_steps("sim_demo", sim, out, ["8"], True)
    project = next(s for s in steps if s.label.startswith("project"))
    assert str(truth / "labels.nii.gz") in project.argv
    svs = next(s for s in steps if s.label == "single-voxel fit")
    assert "--no-water-scale" not in svs.argv and str(truth / "labels.nii.gz") in svs.argv
