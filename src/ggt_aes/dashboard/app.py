"""FastAPI application factory: JSON API + a single-page dashboard (Jinja2 shell, vanilla JS, vendored Chart.js)."""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import __version__
from ..discovery.config import DiscoveryConfig
from ..ggt.checkpoints import checkpoint_status
from ..settings import Settings, get_settings
from .schemas import AskRequest, JobRequest
from .services.jobs import JobManager
from .services.runs import RunNotFound, RunStore

BASE = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    s = settings or get_settings()
    s.ensure_dirs()
    store = RunStore(s)
    jobs = JobManager(s)

    app = FastAPI(
        title=s.project_title,
        description="Read-only evidence dashboard + run launcher for the LLM-free AI Discovery Scientist Agent. "
                    "The frozen GGT ranker is optional; no language model is called anywhere.",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
    )
    templates = Jinja2Templates(directory=str(BASE / "templates"))
    app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    # ------------------------------------------------------------------ page
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index(request: Request):
        return templates.TemplateResponse(request, "index.html", {
            "title": s.project_title, "subtitle": s.project_subtitle, "version": __version__,
        })

    # ------------------------------------------------------------------ meta
    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {"status": "ok", "version": __version__, "runs": len(store.list_runs())}

    @app.get("/api/project")
    async def project() -> Dict[str, Any]:
        ck = checkpoint_status(s)
        return {
            "title": s.project_title,
            "subtitle": s.project_subtitle,
            "author": s.author,
            "institution": s.institution,
            "version": __version__,
            "architecture": "Gauge-Geometric Transformer (GGT): Riemannian metric field + gauge connection + Ricci-curvature regularised geodesic attention",
            "ggt_config": {"vocab_size": 4000, "d_model": 128, "layers": 3, "heads": 4, "d_ff": 512, "max_seq_len": 128},
            "training_dataset": s.training_dataset_name,
            "training_dataset_size_gb": s.training_dataset_size_gb,
            "checkpoint_seeds": list(s.checkpoint_seeds),
            "checkpoints_present": ck["present"],
            "policy": [
                "No general-purpose LLM or hosted text-generation API is used.",
                "GGT checkpoints are frozen: used only as an optional experiment-ranking prior, never retrained here.",
                "A workflow PASS is not a scientific-discovery claim.",
            ],
        }

    @app.get("/api/checkpoints")
    async def checkpoints() -> Dict[str, Any]:
        return checkpoint_status(s)

    # ------------------------------------------------------------------ runs
    @app.get("/api/runs")
    async def list_runs():
        return JSONResponse(store.list_runs())

    @app.get("/api/runs/latest")
    async def latest_run():
        runs = store.list_runs()
        if not runs:
            raise HTTPException(404, "No runs yet")
        return JSONResponse(store.bundle(runs[0]["run_id"]))

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str):
        try:
            return JSONResponse(store.bundle(run_id))
        except RunNotFound:
            raise HTTPException(404, "Run not found")

    @app.get("/api/runs/{run_id}/explain/{experiment_id}")
    async def explain(run_id: str, experiment_id: str):
        try:
            text = store.explain(run_id, experiment_id)
        except RunNotFound:
            raise HTTPException(404, "Run not found")
        if text is None:
            raise HTTPException(404, "Experiment not found in this run")
        return {"experiment_id": experiment_id, "text": text, "generated_by": "deterministic templates (no LLM)"}

    @app.post("/api/runs/{run_id}/ask")
    async def ask(run_id: str, body: AskRequest):
        try:
            return {"answer": store.ask(run_id, body.question), "generated_by": "keyword-routed templates (no LLM)"}
        except RunNotFound:
            raise HTTPException(404, "Run not found")

    @app.get("/api/runs/{run_id}/files/{name}")
    async def download(run_id: str, name: str):
        try:
            p = store.file_path(run_id, name)
        except RunNotFound:
            raise HTTPException(404, "File not found")
        return FileResponse(p, filename=f"{run_id}_{name}")

    # ------------------------------------------------------------------ uploads
    @app.post("/api/uploads")
    async def upload_csv(request: Request, filename: str = "dataset.csv"):
        """Raw-body CSV upload (no multipart dependency): ``fetch(url, {method:'POST', body: file})``."""
        if not filename.lower().endswith(".csv"):
            raise HTTPException(400, "Only .csv files are accepted")
        upload_id = uuid.uuid4().hex[:16]
        dest = s.uploads_dir / f"{upload_id}.csv"
        total = 0
        try:
            with dest.open("wb") as f:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, f"File too large (limit {MAX_UPLOAD_BYTES // 1_048_576} MB)")
                    f.write(chunk)
            if total == 0:
                raise HTTPException(400, "Empty upload")
            preview = pd.read_csv(dest, nrows=2000)
        except HTTPException:
            dest.unlink(missing_ok=True)
            raise
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(400, f"Could not parse CSV: {type(exc).__name__}: {exc}")
        meta = {"upload_id": upload_id, "filename": Path(filename).name[:120], "bytes": total}
        (s.uploads_dir / f"{upload_id}.json").write_text(json.dumps(meta), encoding="utf-8")
        return {
            **meta,
            "columns": [{"name": str(c), "dtype": str(preview[c].dtype), "n_unique_sample": int(preview[c].nunique(dropna=True))}
                        for c in preview.columns],
            "preview_rows": json.loads(preview.head(5).to_json(orient="records")),
            "suggested_target": str(preview.columns[-1]),
        }

    # ------------------------------------------------------------------ jobs
    @app.post("/api/jobs", status_code=202)
    async def create_job(req: JobRequest):
        data_path, label = "", req.label or ""
        if req.source == "upload":
            if not req.upload_id or not UPLOAD_ID_RE.match(req.upload_id):
                raise HTTPException(400, "upload_id missing or invalid")
            p = s.uploads_dir / f"{req.upload_id}.csv"
            if not p.exists():
                raise HTTPException(404, "Upload not found")
            if not req.target_column:
                raise HTTPException(400, "target_column is required for an uploaded CSV")
            data_path = str(p)
            if not label:
                meta = json.loads((s.uploads_dir / f"{req.upload_id}.json").read_text(encoding="utf-8"))
                label = meta.get("filename", "uploaded CSV")
        try:
            cfg = DiscoveryConfig.from_defaults(
                data_path=data_path, target_column=req.target_column or "", task_type=req.task_type,
                seed=req.seed, n_repeats=req.n_repeats, max_rows=req.max_rows, max_experiments=req.max_experiments,
                use_ggt_ranking=req.use_ggt_ranking, label=label,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return jobs.submit(cfg)

    @app.get("/api/jobs")
    async def list_jobs():
        return jobs.list_jobs()

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str):
        try:
            return jobs.snapshot(job_id)
        except KeyError:
            raise HTTPException(404, "Job not found")

    return app
