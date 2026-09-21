"""FastAPI app for the pipeline web GUI (Phase 1: read-only viewer).

``create_app(data_root, output_root)`` builds an app that lists the studies
fitted under ``output_root``, renders their results tables and Figure-2 panels,
and lets a member download any artifact (or a per-study zip) to their machine.
Access is gated by the server the app runs on, so there is no auth here.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import discovery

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


def create_app(data_root: str | Path | None, output_root: str | Path) -> FastAPI:
    output_root = Path(output_root).expanduser()
    data_root = Path(data_root).expanduser() if data_root else None
    templates = Jinja2Templates(directory=str(_HERE / "templates"))
    app = FastAPI(title="MRSI–LCModel pipeline")
    app.mount("/static", StaticFiles(directory=str(_HERE / "static")), name="static")

    def rel(path: Path) -> str:
        return str(Path(path).resolve().relative_to(output_root.resolve()))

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
    def study(request: Request, base: str):
        view = discovery.find_study(data_root, output_root, base)
        if view is None:
            raise HTTPException(status_code=404, detail="study not found")
        figures = discovery.figure_pngs(output_root, view.figures_dir, base)
        pdfs = discovery.svs_pdfs(output_root, base)
        return templates.TemplateResponse(
            request, "study.html",
            {"s": view,
             "figures": [rel(p) for p in figures],
             "svs_pdfs": [(p.name, rel(p)) for p in pdfs],
             "has_svs_csv": (output_root / f"{base}_svs_results.csv").is_file()},
        )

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

    @app.get("/file")
    def file(path: str = Query(...), download: bool = False):
        target = _safe(output_root, path)
        if download or target.suffix.lower() not in _INLINE:
            return FileResponse(target, filename=target.name,
                                media_type="application/octet-stream")
        return FileResponse(target)

    @app.get("/study/{base}/bundle.zip")
    def bundle(base: str):
        view = discovery.find_study(data_root, output_root, base)
        if view is None:
            raise HTTPException(status_code=404, detail="study not found")
        members: list[Path] = []
        for scan in view.mrsi_fits:
            members += [output_root / f"{scan}_r_subcort.csv",
                        output_root / f"{scan}_regional_results.csv"]
        if view.has_svs:
            members.append(output_root / f"{base}_svs_results.csv")
        members += discovery.svs_pdfs(output_root, base)
        members += discovery.figure_pngs(output_root, view.figures_dir, base)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for m in members:
                if m.is_file():
                    zf.write(m, arcname=f"{base}/{m.name}")
        buf.seek(0)
        return StreamingResponse(
            buf, media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{base}_results.zip"'},
        )

    return app
