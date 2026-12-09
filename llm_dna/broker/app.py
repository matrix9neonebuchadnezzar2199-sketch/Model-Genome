from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from llm_dna import file_dialog
from llm_dna.paths import ensure_models_dir, list_model_files, references_dir, resolve_model_path, web_dir
from llm_dna.scan.compare import compare_models
from llm_dna.scan.jobs import JobBusyError, cancel_job, get_job, start_deep_analyze, start_deep_compare
from llm_dna.scan.pipeline import analyze_path
from llm_dna.scan.theta_adapter import diagnose_theta_gate
from llm_dna.theta import manager as theta_manager
from llm_dna.theta.prefs import set_active_variant
from llm_dna.version import __version__

logger = logging.getLogger(__name__)

_shutdown_hook: Callable[[], None] | None = None


def register_shutdown_hook(callback: Callable[[], None] | None) -> None:
    """Register a server shutdown callback invoked by ``POST /api/shutdown``."""
    global _shutdown_hook
    _shutdown_hook = callback


class AnalyzeRequest(BaseModel):
    path: str = Field(..., description="Absolute model path, or a path relative to the models directory")


class CompareRequest(BaseModel):
    path_a: str = Field(..., description="Absolute path to model A, or a path relative to the models directory")
    path_b: str = Field(..., description="Absolute path to model B, or a path relative to the models directory")


class PickFileRequest(BaseModel):
    initial_dir: str | None = None
    title: str | None = None


class DeepAnalyzeRequest(BaseModel):
    path: str


class DeepCompareRequest(BaseModel):
    path_a: str
    path_b: str


class JobIdRequest(BaseModel):
    job_id: str


class ThetaVariantRequest(BaseModel):
    variant_id: str = Field(..., description="theta-200M | theta-1B | theta-3B")


def create_app() -> FastAPI:
    # 書込不可でも import 自体は落とさない。一覧 API が同じ作成を再試行する。
    try:
        ensure_models_dir()
    except OSError:
        logger.warning("could not create models directory", exc_info=True)

    app = FastAPI(title="LLM-DNA", version=__version__)
    # 任意のローカルパスを読む API。外部サイトから叩かれて結果を読まれないよう loopback だけ許す。
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^http://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/version")
    def version():
        return {"version": __version__}

    @app.get("/api/diagnose")
    def diagnose():
        c1 = {"available": True, "reason": None}
        c2 = diagnose_theta_gate()
        c3 = {
            "available": (references_dir() / "refusal_direction.json").is_file(),
            "reason": None,
        }
        return {
            "version": __version__,
            "gates": {"C1": c1, "C2": c2, "C3": c3},
        }

    @app.get("/api/models")
    def models():
        directory = ensure_models_dir()
        return {"models_dir": str(directory), "files": list_model_files()}

    @app.get("/api/settings/theta")
    def settings_theta_list():
        return theta_manager.list_catalog_with_status()

    @app.post("/api/settings/theta/select")
    def settings_theta_select(body: ThetaVariantRequest):
        try:
            theta_manager.variant_install_root(body.variant_id)
            set_active_variant(body.variant_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"active_variant": body.variant_id, "gates": {"C2": diagnose_theta_gate()}}

    @app.post("/api/settings/theta/download")
    def settings_theta_download(body: ThetaVariantRequest):
        try:
            job_id = theta_manager.start_download(body.variant_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"job_id": job_id}

    @app.get("/api/settings/theta/download/{job_id}")
    def settings_theta_download_status(job_id: str):
        job = theta_manager.get_download_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @app.post("/api/settings/theta/download/{job_id}/cancel")
    def settings_theta_download_cancel(job_id: str):
        if not theta_manager.cancel_download(job_id):
            raise HTTPException(status_code=404, detail="job not found or not cancellable")
        return {"status": "cancel_requested"}

    @app.delete("/api/settings/theta/{variant_id}")
    def settings_theta_delete(variant_id: str):
        try:
            theta_manager.delete_variant(variant_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"deleted": variant_id, "catalog": theta_manager.list_catalog_with_status()}

    @app.post("/api/pick-file")
    def pick_file(body: PickFileRequest | None = None):
        # GetOpenFileNameW はモーダル。async def だとイベントループごと止まる。
        payload = body if body is not None else PickFileRequest()
        try:
            if payload.title:
                selected = file_dialog.pick_model_file(
                    initial_dir=payload.initial_dir,
                    title=payload.title,
                )
            else:
                selected = file_dialog.pick_model_file(initial_dir=payload.initial_dir)
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"path": selected, "cancelled": selected is None}

    @app.post("/api/analyze")
    def analyze(body: AnalyzeRequest):
        try:
            model_path = resolve_model_path(body.path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not model_path.is_file():
            raise HTTPException(status_code=400, detail="file not found")
        try:
            result = analyze_path(str(model_path))
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result.model_dump()

    @app.post("/api/jobs/deep-analyze")
    def jobs_deep_analyze(body: DeepAnalyzeRequest):
        try:
            resolve_model_path(body.path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            job_id = start_deep_analyze(body.path)
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job_id": job_id}

    @app.post("/api/jobs/deep-compare")
    def jobs_deep_compare(body: DeepCompareRequest):
        try:
            resolve_model_path(body.path_a)
            resolve_model_path(body.path_b)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            job_id = start_deep_compare(body.path_a, body.path_b)
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def jobs_get(job_id: str):
        job = get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job.model_dump()

    @app.post("/api/jobs/{job_id}/cancel")
    def jobs_cancel(job_id: str):
        if not cancel_job(job_id):
            raise HTTPException(status_code=404, detail="job not found or not cancellable")
        return {"status": "cancel_requested"}

    @app.post("/api/compare")
    def compare(body: CompareRequest):
        try:
            path_a = resolve_model_path(body.path_a)
            path_b = resolve_model_path(body.path_b)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not path_a.is_file():
            raise HTTPException(status_code=400, detail=f"file not found: {body.path_a}")
        if not path_b.is_file():
            raise HTTPException(status_code=400, detail=f"file not found: {body.path_b}")
        if path_a.resolve() == path_b.resolve():
            raise HTTPException(status_code=400, detail="path_a and path_b must be different")
        try:
            return compare_models(str(path_a), str(path_b)).model_dump()
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/shutdown")
    def shutdown():
        hook = _shutdown_hook
        if hook is not None:
            timer = threading.Timer(0.2, hook)
            timer.daemon = True
            timer.start()
        return {"status": "shutting_down"}

    web_root = web_dir()
    if web_root.is_dir():
        app.mount("/", StaticFiles(directory=str(web_root), html=True), name="web")
    else:
        logger.warning("web UI directory not found, serving API only: %s", web_root)
    return app


app = create_app()
