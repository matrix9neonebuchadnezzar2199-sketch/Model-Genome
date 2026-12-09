"""Background Stage 2 jobs (deep verify). In-process thread pool; no execution of model weights."""
from __future__ import annotations

import threading
import uuid
from typing import Any, Callable

from llm_dna.paths import resolve_model_path
from llm_dna.scan.compare import compare_models
from llm_dna.scan.pipeline import analyze_path
from llm_dna.schema.report import AsyncJobStatus

_MAX_JOBS = 32
# Stage 2 は Theta を載せる。同時に 1 本だけ受け付ける。
_MAX_CONCURRENT_JOBS = 1
_lock = threading.Lock()
_jobs: dict[str, AsyncJobStatus] = {}
_cancel_flags: dict[str, threading.Event] = {}


class JobBusyError(RuntimeError):
    """Stage 2 の同時実行上限に達した。HTTP 層は 409 に変換する。"""


def _ensure_capacity_locked() -> None:
    """実行中・待機中が上限なら拒否する。``_lock`` を保持したまま呼ぶ。"""
    active = sum(1 for job in _jobs.values() if job.status in ("queued", "running"))
    if active >= _MAX_CONCURRENT_JOBS:
        raise JobBusyError("別の Stage 2 ジョブが実行中です。完了またはキャンセル後に再実行してください。")


def _prune_old() -> None:
    if len(_jobs) <= _MAX_JOBS:
        return
    finished = [jid for jid, j in _jobs.items() if j.status in ("completed", "cancelled", "failed")]
    for jid in finished[: len(_jobs) - _MAX_JOBS]:
        _jobs.pop(jid, None)
        _cancel_flags.pop(jid, None)


def get_job(job_id: str) -> AsyncJobStatus | None:
    with _lock:
        return _jobs.get(job_id)


def cancel_job(job_id: str) -> bool:
    with _lock:
        ev = _cancel_flags.get(job_id)
        job = _jobs.get(job_id)
        if ev is not None:
            ev.set()
        if job is not None and job.status in ("queued", "running"):
            job.status = "cancelled"
            return True
        return False


def _bind_progress(job_id: str) -> Callable[[float, int, str], None]:
    def _update_progress(pct: float, bytes_done: int, label: str) -> None:
        with _lock:
            j = _jobs.get(job_id)
            if j is not None and j.status == "running":
                j.progress_pct = round(min(99.0, max(1.0, float(pct))), 1)
                j.bytes_processed = int(bytes_done)
                j.current_label = str(label)[:120]

    return _update_progress


def _run_wrapper(job_id: str, kind: str, fn: Callable[[], dict[str, Any]]) -> None:
    cancel_ev = _cancel_flags[job_id]
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        if cancel_ev.is_set() or job.status == "cancelled":
            job.status = "cancelled"
            return
        job.status = "running"
        job.progress_pct = 1.0
    try:
        if cancel_ev.is_set():
            raise InterruptedError("cancelled")
        result = fn()
        with _lock:
            job = _jobs.get(job_id)
            if job is None:
                return
            if cancel_ev.is_set():
                job.status = "cancelled"
            else:
                job.status = "completed"
                job.progress_pct = 100.0
                job.result = result
    except InterruptedError:
        with _lock:
            job = _jobs.get(job_id)
            if job is not None:
                job.status = "cancelled"
    except Exception as exc:
        with _lock:
            j = _jobs.get(job_id)
            if j is not None:
                if cancel_ev.is_set():
                    j.status = "cancelled"
                else:
                    j.status = "failed"
                    j.error = str(exc)


def start_deep_analyze(path: str) -> str:
    resolved = resolve_model_path(path)
    if not resolved.is_file():
        raise ValueError("file not found")
    job_id = str(uuid.uuid4())
    cancel_ev = threading.Event()
    with _lock:
        _prune_old()
        _ensure_capacity_locked()
        _jobs[job_id] = AsyncJobStatus(job_id=job_id, kind="deep_analyze", status="queued")
        _cancel_flags[job_id] = cancel_ev

    def work() -> dict[str, Any]:
        result = analyze_path(
            str(resolved),
            deep_verify=True,
            on_progress=_bind_progress(job_id),
            cancel_check=cancel_ev.is_set,
        )
        return result.model_dump()

    threading.Thread(target=_run_wrapper, args=(job_id, "deep_analyze", work), daemon=True).start()
    return job_id


def start_deep_compare(path_a: str, path_b: str) -> str:
    pa = resolve_model_path(path_a)
    pb = resolve_model_path(path_b)
    if not pa.is_file() or not pb.is_file():
        raise ValueError("file not found")
    job_id = str(uuid.uuid4())
    cancel_ev = threading.Event()
    with _lock:
        _prune_old()
        _ensure_capacity_locked()
        _jobs[job_id] = AsyncJobStatus(job_id=job_id, kind="deep_compare", status="queued")
        _cancel_flags[job_id] = cancel_ev

    def work() -> dict[str, Any]:
        if cancel_ev.is_set():
            raise InterruptedError("cancelled")
        out = compare_models(
            str(pa),
            str(pb),
            mode="stage2_full",
            on_progress=_bind_progress(job_id),
            cancel_check=cancel_ev.is_set,
        )
        if cancel_ev.is_set():
            raise InterruptedError("cancelled")
        with _lock:
            _jobs[job_id].progress_pct = 100.0
            _jobs[job_id].bytes_processed = pa.stat().st_size + pb.stat().st_size
        return out.model_dump()

    threading.Thread(target=_run_wrapper, args=(job_id, "deep_compare", work), daemon=True).start()
    return job_id