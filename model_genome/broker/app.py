from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from model_genome import file_dialog
from model_genome.history import (
    delete_entry,
    get_entry,
    list_entries,
    record_analysis,
    record_compare,
)
from model_genome.jsonstore import finite_json
from model_genome.paths import (
    ensure_models_dir,
    list_model_files,
    references_dir,
    resolve_model_path,
    web_dir,
)
from model_genome.references.store import (
    delete_user_reference,
    enroll_model,
    list_user_references,
)
from model_genome.report_export import render_analysis_html, render_compare_html
from model_genome.scan.compare import compare_models
from model_genome.scan.jobs import (
    JobBusyError,
    active_jobs,
    cancel_job,
    get_job,
    list_jobs,
    start_deep_analyze,
    start_deep_compare,
)
from model_genome.scan.pipeline import analyze_path
from model_genome.scan.theta_adapter import diagnose_theta_gate
from model_genome.schema.report import InspectionJobResult, ModelCompareResult
from model_genome.theta import manager as theta_manager
from model_genome.theta.prefs import set_active_variant
from model_genome.version import __version__

logger = logging.getLogger(__name__)

_shutdown_hook: Callable[[], None] | None = None

# DNS リバインディング対策。サーバは 127.0.0.1 にだけ bind するので、正規の Host はこれ以外にならない。
# testserver は starlette TestClient の既定 Host（公開 DNS では解決されない）。
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})
_STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
# HTML フォームは独自ヘッダを付けられない。Origin が無い POST もここで落とす。
_CLIENT_HEADER = "x-model-genome-request"
_CLIENT_HEADER_VALUE = "1"


class SafeJSONResponse(JSONResponse):
    """JSONResponse that turns NaN / ±Inf into ``null`` instead of raising (HTTP 500)."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            finite_json(content), ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")


def _split_host(value: str) -> tuple[str, str | None]:
    """Split a ``Host`` header into lowercase hostname and port (IPv6 brackets removed)."""
    text = value.strip().lower()
    if text.startswith("["):
        host, _, rest = text[1:].partition("]")
        return host, rest[1:] if rest.startswith(":") else None
    host, sep, port = text.rpartition(":")
    if sep and port.isdigit():
        return host, port
    return text, None


def _origin_allowed(origin: str, port: str | None) -> bool:
    """Same loopback host:port as the request. ``null`` and foreign origins are refused."""
    parts = urlsplit(origin)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    if parts.hostname.lower() not in _LOOPBACK_HOSTS:
        return False
    # Host 側は呼び出し前に loopback 検証済み。127.0.0.1 と localhost の表記揺れは同一サーバとして許す。
    origin_port = str(parts.port) if parts.port is not None else None
    return origin_port == port


async def _loopback_guard(request: Request, call_next):
    """Reject non-loopback ``Host`` on every request, and cross-origin state-changing requests.

    CORS only stops a foreign page from *reading* the response. A simple
    ``POST`` (or a DNS-rebound hostname) would still run the analysis or
    delete history, so the request itself is refused here.
    """
    host, port = _split_host(request.headers.get("host", ""))
    if host not in _LOOPBACK_HOSTS:
        logger.warning("rejected request with non-loopback Host %r %s %s", host, request.method, request.url.path)
        return JSONResponse({"detail": "non-loopback Host rejected"}, status_code=403)
    if request.method in _STATE_CHANGING_METHODS:
        origin = request.headers.get("origin")
        if origin is not None and not _origin_allowed(origin, port):
            logger.warning("rejected cross-origin %s %s from Origin %r", request.method, request.url.path, origin)
            return JSONResponse({"detail": "cross-origin request rejected"}, status_code=403)
        if request.headers.get(_CLIENT_HEADER) != _CLIENT_HEADER_VALUE:
            logger.warning("rejected %s %s without %s", request.method, request.url.path, _CLIENT_HEADER)
            return JSONResponse({"detail": "missing client header"}, status_code=403)
    return await call_next(request)


def _record_safely(record: Callable[[], str]) -> None:
    # 履歴の保存失敗（ロック・ディスク満杯）で、解析結果そのものを 500 にしない。
    try:
        record()
    except (OSError, ValueError):
        logger.warning("history record failed", exc_info=True)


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


class EnrollReferenceRequest(BaseModel):
    path: str
    model_id: str
    repo: str = ""
    deep: bool = False


class ExportHtmlRequest(BaseModel):
    kind: str = Field(..., description="analyze | compare")
    payload: dict


def create_app() -> FastAPI:
    # 書込不可でも import 自体は落とさない。一覧 API が同じ作成を再試行する。
    try:
        ensure_models_dir()
    except OSError:
        logger.warning("could not create models directory", exc_info=True)

    app = FastAPI(title="Model-Genome", version=__version__, default_response_class=SafeJSONResponse)
    # 任意のローカルパスを読む API。外部サイトから叩かれて結果を読まれないよう loopback だけ許す。
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^http://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    # 後から足したミドルウェアが外側。CORS より先に Host / Origin を検査する。
    app.middleware("http")(_loopback_guard)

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

    @app.get("/api/references")
    def references_list():
        return {"user": list_user_references()}

    @app.post("/api/references/enroll")
    def references_enroll(body: EnrollReferenceRequest):
        try:
            result = enroll_model(body.path, body.model_id, repo=body.repo, deep=body.deep)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result

    @app.delete("/api/references/{model_id:path}")
    def references_delete(model_id: str):
        try:
            if not delete_user_reference(model_id):
                raise HTTPException(status_code=404, detail="not found")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"deleted": model_id}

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
        _record_safely(lambda: record_analysis(result, path=str(model_path)))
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

    @app.get("/api/jobs")
    def jobs_list():
        # 画面の再読込後に実行中ジョブへ再接続するための一覧。重い result は含めない。
        return {"jobs": list_jobs()}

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
            cmp = compare_models(str(path_a), str(path_b))
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _record_safely(lambda: record_compare(cmp, path_a=str(path_a), path_b=str(path_b)))
        return cmp.model_dump()

    @app.get("/api/history")
    def history_list():
        return {"entries": list_entries()}

    @app.get("/api/history/{entry_id}")
    def history_get(entry_id: str):
        entry = get_entry(entry_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="not found")
        return entry

    @app.delete("/api/history/{entry_id}")
    def history_delete(entry_id: str):
        if not delete_entry(entry_id):
            raise HTTPException(status_code=404, detail="not found")
        return {"deleted": entry_id}

    @app.post("/api/export/html")
    def export_html(body: ExportHtmlRequest):
        kind = body.kind.strip().lower()
        try:
            if kind == "analyze":
                model = InspectionJobResult.model_validate(body.payload)
                text = render_analysis_html(model)
            elif kind == "compare":
                model = ModelCompareResult.model_validate(body.payload)
                text = render_compare_html(model)
            else:
                raise HTTPException(status_code=400, detail="kind must be analyze or compare")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"html": text}

    @app.post("/api/shutdown")
    def shutdown():
        logger.info("shutdown requested via /api/shutdown (active Stage 2 jobs: %s)", active_jobs())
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
