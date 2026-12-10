"""Background Stage 2 jobs (deep verify). In-process thread pool; no execution of model weights."""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from model_genome.history import record_analysis, record_compare
from model_genome.jsonstore import finite_json
from model_genome.paths import resolve_model_path
from model_genome.scan.compare import compare_models
from model_genome.scan.pipeline import analyze_path
from model_genome.schema.report import AsyncJobStatus

logger = logging.getLogger(__name__)

_MAX_JOBS = 32
# Stage 2 は Theta を載せる。同時に 1 本だけ受け付ける。
_MAX_CONCURRENT_JOBS = 1
# cancelling はスレッドがまだ走っているので、同時実行枠に数える。
_ACTIVE_STATUSES = frozenset({"queued", "running", "cancelling"})
_FINISHED_STATUSES = frozenset({"completed", "cancelled", "failed"})
_lock = threading.Lock()
_jobs: dict[str, AsyncJobStatus] = {}
_cancel_flags: dict[str, threading.Event] = {}


class JobBusyError(RuntimeError):
    """Stage 2 の同時実行上限に達した。HTTP 層は 409 に変換する。"""


def _ensure_capacity_locked() -> None:
    """実行中・待機中・停止処理中が上限なら拒否する。``_lock`` を保持したまま呼ぶ。"""
    active = sum(1 for job in _jobs.values() if job.status in _ACTIVE_STATUSES)
    if active >= _MAX_CONCURRENT_JOBS:
        raise JobBusyError(
            "別の Stage 2 ジョブが実行中（またはキャンセル処理中）です。完了またはキャンセル完了後に再実行してください。"
        )


def _prune_old() -> None:
    if len(_jobs) <= _MAX_JOBS:
        return
    finished = [jid for jid, j in _jobs.items() if j.status in _FINISHED_STATUSES]
    for jid in finished[: len(_jobs) - _MAX_JOBS]:
        _jobs.pop(jid, None)
        _cancel_flags.pop(jid, None)


def get_job(job_id: str) -> AsyncJobStatus | None:
    with _lock:
        return _jobs.get(job_id)


def list_jobs() -> list[dict[str, Any]]:
    """Job summaries without ``result``, newest first, for UI recovery after a reload."""
    with _lock:
        rows = [job.model_dump(exclude={"result"}) for job in _jobs.values()]
    rows.reverse()
    return rows


def cancel_job(job_id: str) -> bool:
    """Request cancellation. A running job stays ``cancelling`` until its thread exits.

    Returns:
        True when the job was queued, running, or already cancelling.
    """
    with _lock:
        ev = _cancel_flags.get(job_id)
        job = _jobs.get(job_id)
        if ev is not None:
            ev.set()
        if job is None:
            return False
        if job.status == "queued":
            job.status = "cancelled"
        elif job.status == "running":
            job.status = "cancelling"
        elif job.status != "cancelling":
            return False
    logger.info("Stage 2 cancel requested job=%s", job_id)
    return True


def _bind_progress(job_id: str) -> Callable[[float, int, str], None]:
    def _update_progress(pct: float, bytes_done: int, label: str) -> None:
        with _lock:
            j = _jobs.get(job_id)
            if j is not None and j.status == "running":
                j.progress_pct = round(min(99.0, max(1.0, float(pct))), 1)
                j.bytes_processed = int(bytes_done)
                j.current_label = str(label)[:120]

    return _update_progress


def _describe_error(exc: BaseException) -> str:
    # MemoryError() などは str が空。型名だけでも残す。
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _set_terminal(job_id: str, status: str, *, result: dict[str, Any] | None = None, error: str | None = None) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job.status = status
        if status == "completed":
            job.progress_pct = 100.0
            job.result = result
        if error is not None:
            job.error = error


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
        targets = list(job.target_paths)
    started = time.monotonic()
    logger.info("Stage 2 %s start job=%s targets=%s", kind, job_id, targets)
    outcome = "failed"
    try:
        if cancel_ev.is_set():
            raise InterruptedError("cancelled")
        result = fn()
        outcome = "cancelled" if cancel_ev.is_set() else "completed"
        _set_terminal(job_id, outcome, result=result if outcome == "completed" else None)
    except InterruptedError:
        outcome = "cancelled"
        _set_terminal(job_id, "cancelled")
    except BaseException as exc:
        # BaseException まで拾うのは、スレッドが黙って消えて running のまま残るのを防ぐため。
        outcome = "cancelled" if cancel_ev.is_set() else "failed"
        logger.exception("Stage 2 %s error job=%s targets=%s", kind, job_id, targets)
        _set_terminal(job_id, outcome, error=None if outcome == "cancelled" else _describe_error(exc))
        if not isinstance(exc, Exception):
            raise
    finally:
        logger.info(
            "Stage 2 %s %s job=%s elapsed=%.1fs",
            kind,
            outcome,
            job_id,
            time.monotonic() - started,
        )


def _record_history(record: Callable[[], str], job_id: str) -> None:
    # 履歴保存の失敗で、終わった Stage 2 の結果を捨てない。
    try:
        record()
    except (OSError, ValueError, TypeError):
        logger.warning("Stage 2 history record failed job=%s", job_id, exc_info=True)


def _register(kind: str, targets: list[str]) -> tuple[str, threading.Event]:
    job_id = str(uuid.uuid4())
    cancel_ev = threading.Event()
    with _lock:
        _prune_old()
        _ensure_capacity_locked()
        _jobs[job_id] = AsyncJobStatus(job_id=job_id, kind=kind, status="queued", target_paths=targets)
        _cancel_flags[job_id] = cancel_ev
    return job_id, cancel_ev


def start_deep_analyze(path: str) -> str:
    resolved = resolve_model_path(path)
    if not resolved.is_file():
        raise ValueError("file not found")
    job_id, cancel_ev = _register("deep_analyze", [str(resolved)])

    def work() -> dict[str, Any]:
        result = analyze_path(
            str(resolved),
            deep_verify=True,
            on_progress=_bind_progress(job_id),
            cancel_check=cancel_ev.is_set,
        )
        if cancel_ev.is_set():
            raise InterruptedError("cancelled")
        _record_history(lambda: record_analysis(result, path=str(resolved)), job_id)
        return finite_json(result.model_dump())

    threading.Thread(
        target=_run_wrapper,
        args=(job_id, "deep_analyze", work),
        name=f"stage2-analyze-{job_id[:8]}",
        daemon=True,
    ).start()
    return job_id


def start_deep_compare(path_a: str, path_b: str) -> str:
    pa = resolve_model_path(path_a)
    pb = resolve_model_path(path_b)
    if not pa.is_file() or not pb.is_file():
        raise ValueError("file not found")
    job_id, cancel_ev = _register("deep_compare", [str(pa), str(pb)])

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
        _record_history(lambda: record_compare(out, path_a=str(pa), path_b=str(pb)), job_id)
        return finite_json(out.model_dump())

    threading.Thread(
        target=_run_wrapper,
        args=(job_id, "deep_compare", work),
        name=f"stage2-compare-{job_id[:8]}",
        daemon=True,
    ).start()
    return job_id


def active_jobs() -> list[str]:
    """IDs of queued / running / cancelling jobs (shutdown logging and window-close guard)."""
    with _lock:
        return [jid for jid, job in _jobs.items() if job.status in _ACTIVE_STATUSES]


def cancel_all_active() -> list[str]:
    """Cancel every active job and return their IDs."""
    ids = active_jobs()
    for jid in ids:
        cancel_job(jid)
    return ids
