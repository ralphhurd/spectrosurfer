"""FastAPI app for the pipeline web GUI.

``create_app(data_root, output_root)`` builds an app that lists the studies under
``output_root``, renders their results tables and Figure-2 panels, lets a member
download any artifact (Phase 1), and -- when the raw study is on the server --
segment and fit it from the browser with a live log (Phase 2). Access is gated by
the server the app runs on, so there is no auth here.
"""
from __future__ import annotations

import asyncio
import io
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               RedirectResponse, Response, StreamingResponse)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import discovery
from .jobs import Job, JobManager, fit_steps, segment_steps

_HERE = Path(__file__).resolve().parent
_INLINE = {".png", ".pdf", ".svg", ".jpg", ".jpeg", ".gif", ".txt"}


def _safe(output_root: Path, rel: str) -> Path:
    """Resolve ``rel`` under ``output_root`` or 404 -- never escape the tree."""
    target = (output_root / rel).resolve()
    root = output_root.resolve()
    if root != target and root not in target.parents:
        raise HTTPException(status_code=404, detail="not found")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="not found")
    return target


def create_app(data_root: str | Path | None, output_root: str | Path, *,
               device: str = "cpu", workers: int | None = None) -> FastAPI:
    output_root = Path(output_root).expanduser()
    data_root = Path(data_root).expanduser() if data_root else None
    from .. import APP_NAME, __version__
    templates = Jinja2Templates(directory=str(_HERE / "templates"))
    # Cache-buster for /static: the newest static file's mtime, so a browser that
    # cached app.js/style.css picks up a deploy instead of running the old script
    # (the version string does not change between deploys).
    static_dir = Path(__file__).with_name("static")
    asset_v = max((int(f.stat().st_mtime) for f in static_dir.iterdir() if f.is_file()),
                  default=0)
    templates.env.globals.update(app_name=APP_NAME, version=__version__, asset_v=asset_v)
    jm = JobManager(data_root, output_root)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        jm.start()               # spin up the single job worker on the running loop
        yield

    app = FastAPI(title=APP_NAME, version=__version__, lifespan=lifespan)
    app.state.jobs = jm
    app.mount("/static", StaticFiles(directory=str(_HERE / "static")), name="static")

    try:                                     # the MRSinMRS builder needs the 'report' extra
        import docx  # noqa: F401
        import yaml  # noqa: F401
        _has_report = True
    except ImportError:
        _has_report = False

    def rel(path: Path) -> str:
        return str(Path(path).resolve().relative_to(output_root.resolve()))

    def study_dir(base: str) -> Path | None:
        """The raw study on the server for ``base``, if present (needed to compute).

        A top-level ``data_root/<base>`` is checked first (cheap). Otherwise the
        study may be a Flywheel tree nested deeper -- svid3 keeps the CNI studies
        under ``MRS_data/cni/spectrowips/<subject>/<exam>`` -- so fall back to
        where discovery found it. (Before 2026-09-28 only the top level counted,
        so nested studies listed but could not be segmented or fitted.)
        """
        if data_root is None:
            return None
        d = data_root / base
        if d.is_dir():
            return d
        view = discovery.find_study(data_root, output_root, base)
        src = view.source if view is not None else None
        return src if src is not None and src.is_dir() else None

    def nifti_status(base: str, view) -> dict | None:
        """For a NIfTI-MRS study: each file's basis (or why none fits) and its T1."""
        if view.layout != "nifti_mrs" or study_dir(base) is None:
            return None
        from ..imaging.discover import detect_exam, discover_exam_inputs
        from ..io.nifti_mrs import BasisMismatch, resolve_basis
        from ..io.sources import nifti_mrs_files, nifti_t1
        from ..recon.cli import _default_basis
        d = study_dir(base)
        files = []
        for f in nifti_mrs_files(d):
            try:
                b, src = resolve_basis(f, None, _default_basis())
                files.append({"name": f.name, "basis": b.name, "source": src, "ok": True})
            except (BasisMismatch, FileNotFoundError) as e:
                files.append({"name": f.name, "basis": None, "source": str(e), "ok": False})
        exam = detect_exam(d)
        found = discover_exam_inputs(d, exam) if exam else None
        t1 = (found.t1 if found else None) or nifti_t1(d)
        return {"files": files, "t1": Path(t1).name if t1 else None}

    def acquisitions(base: str) -> list[tuple[str, int]]:
        from ..io.sources import mrsi_acquisitions
        d = study_dir(base)
        return mrsi_acquisitions(d) if d else []

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        studies = discovery.list_studies(data_root, output_root)
        return templates.TemplateResponse(
            request, "index.html",
            {"studies": studies,
             "data_root": str(data_root) if data_root else "(none)",
             "output_root": str(output_root)},
        )

    @app.get("/study/{base}", response_class=HTMLResponse)
    def study(request: Request, base: str, ref: str = ""):
        view = discovery.find_study(data_root, output_root, base)
        if view is None:
            raise HTTPException(status_code=404, detail="study not found")
        # Per MRSI fit: its regional LCModel fit PDFs (one per anatomical region),
        # the regional metabolite table and the series' own figures, on one line;
        # per single voxel the same. The gallery below repeats the figures as one
        # row of thumbnails per series.
        only = len(view.mrsi_fits) == 1
        mrsi, rows = [], []
        for scan in view.mrsi_fits:
            reg = discovery.regional_pdfs(output_root, scan)
            table = output_root / f"{scan}_regional_results.csv"
            figs = discovery.scan_figures(output_root, view.figures_dir, scan, only)
            mrsi.append({"scan": scan,
                         "regions": [(discovery.region_label(p, scan), rel(p)) for p in reg],
                         "regional_csv": rel(table) if table.is_file() else None,
                         "warnings": discovery.scan_warnings(output_root, scan),
                         "figures": [(label, rel(figs[k])) for k, label in discovery.MRSI_PANELS
                                     if k in figs]})
            thumbs = [(label, rel(figs[k])) for k, label in discovery.MRSI_PANELS
                      if k in discovery.MRSI_THUMBS and k in figs]
            if thumbs:
                tag = scan[len(base) + 1:] if scan.startswith(base + "_") else scan
                rows.append({"label": f"MRSI {tag}", "thumbs": thumbs})
        voxels = []
        for v in discovery.svs_voxels(output_root, view.figures_dir, base):
            links = []
            if "fit" in v:
                links.append(("fit", f"/file?path={quote(rel(v['fit']))}"))
            if "composition" in v:
                links.append(("composition", f"/table?path={quote(rel(v['composition']))}"
                                             f"&back={quote(base)}"))
            links += [(label, f"/file?path={quote(rel(v[k]))}")
                      for k, label in discovery.SVS_PANELS if k in v]
            voxels.append({"label": v["label"], "links": links,
                           "thumb": rel(v.get("seg") or v["box"]) if ("seg" in v or "box" in v)
                           else None, "ident": v["ident"]})
        svs_thumbs = [(f"svs{v['ident']}", v["thumb"]) for v in voxels if v["thumb"]]
        # scanner prescription screenshots left in the study folder
        source_imgs = [(f.stem, f"/study/{quote(base)}/source-image?name={quote(f.name)}")
                       for f in discovery.source_images(view.source)]
        if svs_thumbs:
            rows.append({"label": "SVS", "thumbs": svs_thumbs})
        from .jobs import labels_path, truth_labels
        from ..quant import reference as _ref
        current = next((_ref.current(output_root, m["scan"]) for m in mrsi
                        if _ref.current(output_root, m["scan"])), None)
        return templates.TemplateResponse(
            request, "study.html",
            {"s": view,
             "ref_scans": _reference_scans(),
             "ref_tables": _reference_tables(),
             "ref_current": _ref.label(current) if current else None,
             "ref_message": ref,
             "gallery": rows,
             "source_images": source_imgs,
             "mrsi": mrsi,
             "svs_voxels": voxels,
             "has_svs_csv": (output_root / f"{base}_svs_results.csv").is_file(),
             "can_compute": study_dir(base) is not None,
             "acquisitions": acquisitions(base),
             "nifti": nifti_status(base, view),
             "mrsinmrs": _has_report and (view.mrsi_fits or view.has_svs),
             "segmented": labels_path(output_root, base, study_dir(base)) is not None,
             # A simulated study is "segmented" by its ground-truth labels.
             "truth_labels": truth_labels(study_dir(base), base) is not None,
             "jobs": [j.snapshot() for j in jm.recent() if j.base == base],
             # A job for this study still queued/running: the page re-attaches to it
             # (so leaving and coming back doesn't lose it), and one for another
             # study means a new click will queue.
             "active_job": next((j.snapshot() for j in reversed(jm.active())
                                 if j.base == base), None),
             "busy_with": next((j.title for j in jm.active()
                                if j.base != base and j.state == "running"), None)},
        )

    # --- reference comparison (quant/reference.py) ------------------------
    def _reference_scans() -> list[str]:
        return sorted(p.name[: -len("_regional_results_all.csv")]
                      for p in output_root.glob("*_regional_results_all.csv"))

    def _reference_tables() -> list[str]:
        """CSVs in <output_root>/references/ -- the only tables the web may use."""
        d = output_root / "references"
        return sorted(p.name for p in d.glob("*.csv")) if d.is_dir() else []

    @app.post("/reference/{base}")
    def set_reference(base: str, kind: str = Form(...), scan: str = Form(default=""),
                      table: str = Form(default="")):
        """Apply (or clear) a reference for every MRSI scan of ``base``."""
        from ..quant import reference as _ref
        scans = _ref.study_scans(output_root, base)
        if not scans:
            raise HTTPException(status_code=404, detail="no regional results for this study")
        if kind == "truth":
            choice = {"kind": "truth"}
        elif kind == "scan":
            if scan not in _reference_scans():
                raise HTTPException(status_code=400, detail="unknown reference scan")
            choice = {"kind": "scan", "scan": scan}
        elif kind == "table":
            # A bare name from the references folder, never a client-supplied path.
            if table not in _reference_tables() or Path(table).name != table:
                raise HTTPException(status_code=400, detail="unknown reference table")
            choice = {"kind": "table", "path": str(output_root / "references" / table)}
        elif kind == "clear":
            choice = None
        else:
            raise HTTPException(status_code=400, detail="unknown reference kind")
        notes = []
        for s in scans:
            try:
                notes.append(_ref.clear_reference(output_root, s) if choice is None
                             else _ref.apply_reference(output_root, s, choice))
            except Exception as exc:  # noqa: BLE001 -- show it on the page
                notes.append(f"{s}: {exc}")
        return RedirectResponse(f"/study/{quote(base)}?ref={quote(' | '.join(notes))}",
                                status_code=303)

    # --- compute (Phase 2) -------------------------------------------------
    @app.post("/jobs/segment")
    def submit_segment(base: str = Form(...), resegment: bool = Form(default=False)):
        sdir = study_dir(base)
        if sdir is None:
            raise HTTPException(status_code=400, detail="raw study not on the server")
        from .jobs import truth_labels
        if truth_labels(sdir, base) is not None:
            raise HTTPException(status_code=400,
                                detail="simulated study: fits use its ground-truth labels")
        verb = "Re-segment" if resegment else "Segment"
        job = Job(id=jm.new_id(), kind="segment", base=base,
                  title=f"{verb} {base} (FastSurfer, {device})",
                  build=lambda: segment_steps(base, sdir, output_root, device=device,
                                              resegment=resegment))
        jm.submit(job)
        return JSONResponse({"id": job.id})

    @app.post("/jobs/fit")
    def submit_fit(base: str = Form(...), idents: list[str] = Form(default=[]),
                   svs: bool = Form(default=False)):
        sdir = study_dir(base)
        if sdir is None:
            raise HTTPException(status_code=400, detail="raw study not on the server")
        valid = {i for i, _ in acquisitions(base)}
        picked = [i for i in idents if i in valid]
        if not picked and not svs:
            raise HTTPException(status_code=400, detail="pick an MRSI acquisition or single-voxel")
        what = ", ".join(picked) + (" + single-voxel" if svs else "") if picked else "single-voxel"
        job = Job(id=jm.new_id(), kind="fit", base=base,
                  title=f"Fit {base}: {what}",
                  build=lambda: fit_steps(base, sdir, output_root, picked, svs,
                                          workers=workers))
        jm.submit(job)
        return JSONResponse({"id": job.id})

    @app.get("/jobs")
    def list_jobs():
        return JSONResponse([j.snapshot() for j in jm.recent()])

    @app.get("/jobs/{jid}")
    def job_detail(jid: str):
        job = jm.jobs.get(jid)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")
        return JSONResponse({**job.snapshot(), "log": job.log})

    @app.get("/jobs/{jid}/stream")
    async def job_stream(jid: str):
        job = jm.jobs.get(jid)
        if job is None:
            raise HTTPException(status_code=404, detail="no such job")

        async def gen():
            i = 0
            yield f"event: status\ndata: {job.state}\n\n"
            # One job runs at a time: say what a queued job is waiting for, or the
            # page just sits at "queued" and the job looks like it never ran.
            last = None
            while job.state == "queued":
                ahead = jm.ahead_of(job)
                msg = ("queued — waiting for: " + "; ".join(j.title for j in ahead)
                       if ahead else "queued")
                if msg != last:
                    yield f"event: status\ndata: {msg}\n\n"
                    last = msg
                await asyncio.sleep(0.5)
            if last is not None:
                yield f"event: status\ndata: {job.state}\n\n"
            while True:
                while i < len(job.log):
                    yield f"data: {job.log[i]}\n\n"
                    i += 1
                if job.state in ("done", "failed"):
                    yield f"event: end\ndata: {job.state}:{job.returncode}\n\n"
                    return
                await asyncio.sleep(0.3)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.get("/results/{scan_id}", response_class=HTMLResponse)
    def results(request: Request, scan_id: str):
        csv_path = output_root / f"{scan_id}_r_subcort.csv"
        if not csv_path.is_file():
            raise HTTPException(status_code=404, detail="no results for that fit")
        header, rows = discovery.read_table(csv_path)
        return templates.TemplateResponse(
            request, "table.html",
            {"title": f"MRSI ROI results — {scan_id}",
             "header": header, "rows": rows, "csv": rel(csv_path),
             "back": scan_id.rsplit("_", 2)[0]},
        )

    @app.get("/svs/{base}", response_class=HTMLResponse)
    def svs(request: Request, base: str):
        csv_path = output_root / f"{base}_svs_results.csv"
        if not csv_path.is_file():
            raise HTTPException(status_code=404, detail="no SVS results")
        header, rows = discovery.read_table(csv_path)
        return templates.TemplateResponse(
            request, "table.html",
            {"title": f"Single-voxel results — {base}",
             "header": header, "rows": rows, "csv": rel(csv_path), "back": base},
        )

    @app.get("/regional/{scan_id}", response_class=HTMLResponse)
    def regional(request: Request, scan_id: str, set: str = "core", alt: str = "",
                 back: str = ""):
        """Regional results with a Core / Alternate / All metabolite selector."""
        mset = set if set in ("core", "alt", "all") else "core"
        got = discovery.regional_table(output_root, scan_id, mset, alt)
        if got is None:
            raise HTTPException(status_code=404, detail="no regional results")
        header, rows, source, error, note = got
        # Reference comparison: the delta cells beyond the estimate's own SD.
        # (A list, not set(): this route's ``set`` query parameter shadows it.)
        hi = []
        if "exceeds_sd" in header:
            fx = header.index("exceeds_sd")
            cols = [header.index("delta_mM")] if "delta_mM" in header else []
            hi = [(i, c) for i, row in enumerate(rows) if str(row[fx]) == "True" for c in cols]
        xlsx = output_root / f"{scan_id}_regional_results_all.xlsx"
        return templates.TemplateResponse(
            request, "regional.html",
            {"title": f"Regional results — {scan_id}", "scan": scan_id,
             "header": header, "rows": rows, "mset": mset, "alt": alt,
             "error": error, "note": note, "csv": rel(source),
             "back": back or scan_id,
             "hi_cells": hi,
             "xlsx": rel(xlsx) if xlsx.is_file() else None,
             "flag_col": header.index("quality_pass") if "quality_pass" in header else None,
             "note_col": header.index("quality_note") if "quality_note" in header else None},
        )

    @app.get("/regional/{scan_id}/csv")
    def regional_csv(scan_id: str, set: str = "core", alt: str = ""):
        """The rows the regional page is showing, as a CSV download."""
        import csv as _csv
        import io as _io
        mset = set if set in ("core", "alt", "all") else "core"
        got = discovery.regional_table(output_root, scan_id, mset, alt)
        if got is None:
            raise HTTPException(status_code=404, detail="no regional results")
        header, rows, _src, _err, _note = got
        buf = _io.StringIO()
        writer = _csv.writer(buf)
        writer.writerow(header)
        writer.writerows(rows)
        name = f"{scan_id}_regional_results_{mset}.csv"
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.get("/table", response_class=HTMLResponse)
    def table(request: Request, path: str = Query(...), back: str = ""):
        """Any CSV under the output root as a table (regional results, SVS
        tissue composition), with its own download link."""
        target = _safe(output_root, path)
        if target.suffix.lower() != ".csv":
            raise HTTPException(status_code=404, detail="not a table")
        header, rows = discovery.read_table(target)
        return templates.TemplateResponse(
            request, "table.html",
            {"title": target.stem, "header": header, "rows": rows,
             "csv": rel(target), "back": back},
        )

    @app.get("/study/{base}/source-image")
    def source_image(base: str, name: str = Query(...)):
        """An image from the study's own source folder (see discovery.source_images):
        only a file that list names, so no other path on the server is reachable.
        A TIFF is sent as PNG, which every browser shows."""
        view = discovery.find_study(data_root, output_root, base)
        f = next((x for x in discovery.source_images(view.source if view else None) if x.name == name), None)
        if f is None:
            raise HTTPException(status_code=404, detail="not found")
        if f.suffix.lower() in (".tif", ".tiff"):
            import io
            try:
                from PIL import Image
            except ModuleNotFoundError:          # Pillow comes with matplotlib
                return FileResponse(f, filename=f.name, media_type="application/octet-stream")
            buf = io.BytesIO()
            with Image.open(f) as im:
                im.convert("RGB").save(buf, format="PNG")
            from fastapi.responses import Response
            return Response(buf.getvalue(), media_type="image/png")
        return FileResponse(f)

    @app.get("/file")
    def file(path: str = Query(...), download: bool = False):
        target = _safe(output_root, path)
        if download or target.suffix.lower() not in _INLINE:
            return FileResponse(target, filename=target.name,
                                media_type="application/octet-stream")
        return FileResponse(target)

    # --- MRSinMRS builder (2026-11-03) -----------------------------------------
    def _mrsinmrs_parts(base: str):
        try:
            from ..reporting import mrsinmrs as mm
        except ImportError as exc:   # the 'report' extra (python-docx, pyyaml)
            raise HTTPException(status_code=501, detail=f"MRSinMRS needs the 'report' extra: {exc}")
        try:
            check = mm.build(base, output_root, data_root,
                             voxels=mm.load_selection(output_root, base).get("svs_voxels"))
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return mm, check, mm.figure_candidates(check, output_root)

    @app.get("/study/{base}/mrsinmrs", response_class=HTMLResponse)
    def mrsinmrs_page(request: Request, base: str):
        mm, check, cand = _mrsinmrs_parts(base)
        sel = mm.load_selection(output_root, base)
        keys = sel.get("columns") or [c.key for c in check.columns]
        chosen = sel.get("figures") or {}
        figs = {c.key: {item: [dict(f, rel=rel(Path(f["path"])),
                                    checked=f["id"] in chosen.get(c.key, {}).get(item, []))
                               for f in items]
                        for item, items in cand[c.key].items()} for c in check.columns}
        voxels = [v for c in check.columns if c.kind == "SVS" for v in c.scans]    # the chosen ones
        return templates.TemplateResponse(
            request, "mrsinmrs.html",
            {"base": base, "check": check, "keys": keys, "figs": figs,
             "figure_items": mm.FIGURE_ITEMS,
             "site_items": set(mm.SITE_KEYS) | set(mm.PROTOCOL_KEYS),
             "tags": {mm.HEADER: "H", mm.SPECTROSURFER: "S", mm.SITE: "P", mm.EDITED: "E",
                      mm.NOT_RECORDED: "–"},
             "voxels": voxels, "composition": sel.get("composition") or [],
             "methods_on": bool(sel.get("methods")), "methods": mm.methods_text(check, keys)})

    def _mrsinmrs_store(mm, check, base: str, body: dict) -> dict:
        """Save the edits and the selection from the page's JSON; return the selection."""
        edits = body.get("edits") or {}
        site_items = [tuple(x) for x in body.get("site_items") or []]
        methods = body.get("methods_text")
        sel = body.get("selection") or {}
        # a single-voxel column whose voxels changed: its edits of voxel-dependent items
        # describe the old set, so they go (the cells are recomputed)
        old = mm.load_selection(output_root, base).get("svs_voxels") or {}
        for key, vox in (sel.get("svs_voxels") or {}).items():
            col = check.column(key)
            before = old.get(key) or (col.all_scans if col is not None else [])
            if col is not None and set(vox or col.all_scans) != set(before):
                for item in mm.VOXEL_ITEMS:
                    edits.setdefault(key, {}).setdefault(item, "")
        mm.save_edits(output_root, base, edits, site_items=site_items,
                      methods=methods if body.get("methods_edited") else None, check=check)
        mm.save_selection(output_root, base, sel)
        return sel

    @app.post("/study/{base}/mrsinmrs/save")
    async def mrsinmrs_save(request: Request, base: str):
        mm, check, _cand = _mrsinmrs_parts(base)
        _mrsinmrs_store(mm, check, base, await request.json())
        return JSONResponse({"ok": True})

    @app.post("/study/{base}/mrsinmrs.docx")
    async def mrsinmrs_docx(request: Request, base: str):
        mm, check, _cand = _mrsinmrs_parts(base)
        sel = _mrsinmrs_store(mm, check, base, await request.json())
        from ..reporting.mrsinmrs_docx import write_docx
        check = mm.build(base, output_root, data_root,          # with the edits just saved
                         voxels=sel.get("svs_voxels"))
        cand = mm.figure_candidates(check, output_root)
        keys = [k for k in sel.get("columns") or [] if check.column(k) is not None] \
            or [c.key for c in check.columns]
        # figure ids map to the server's own candidates; client paths are never used
        figures = {k: {item: [f for f in cand[k][item]
                              if f["id"] in (sel.get("figures") or {}).get(k, {}).get(item, [])]
                       for item in cand[k]} for k in keys}
        chosen = {v for c in check.columns if c.kind == "SVS" and c.key in keys for v in c.scans}
        comp_vox = [v for v in sel.get("composition") or [] if v in chosen]
        comp = mm.svs_composition_table(output_root, base, comp_vox) if comp_vox else None
        methods = mm.methods_text(check, keys) if sel.get("methods") else None
        path = write_docx(check, mm.next_docx_path(output_root, base), columns=keys,
                          figures=figures, composition=comp, methods=methods)
        return FileResponse(path, filename=path.name,
                            media_type="application/vnd.openxmlformats-officedocument."
                                       "wordprocessingml.document")

    @app.get("/study/{base}/bundle.zip")
    def bundle(base: str):
        view = discovery.find_study(data_root, output_root, base)
        if view is None:
            raise HTTPException(status_code=404, detail="study not found")
        # (path, arcname) so per-region files stay grouped in the zip.
        members: list[tuple[Path, str]] = []

        def add(path: Path, sub: str = "") -> None:
            members.append((path, f"{base}/{sub}{path.name}" if sub else f"{base}/{path.name}"))

        for scan in view.mrsi_fits:
            add(output_root / f"{scan}_r_subcort.csv")
            add(output_root / f"{scan}_regional_results.csv")
            for p in discovery.regional_spectra(output_root, scan):
                add(p, f"{scan}_regions/")
        if view.has_svs:
            add(output_root / f"{base}_svs_results.csv")
        for p in discovery.svs_composition_csvs(output_root, base):
            add(p)
        for p in discovery.svs_pdfs(output_root, base):
            add(p)
        for p in discovery.figure_pngs(output_root, view.figures_dir, base):
            add(p)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for m, arc in members:
                if m.is_file():
                    zf.write(m, arcname=arc)
        buf.seek(0)
        return StreamingResponse(
            buf, media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{base}_results.zip"'},
        )

    return app
