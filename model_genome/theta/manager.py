"""Install, select, and remove analysis-engine (Theta) weights under ``models_dir()``."""
from __future__ import annotations

import logging
import shutil
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from model_genome.paths import models_dir
from model_genome.scan.theta_adapter import inspect_variant_dir
from model_genome.theta.catalog import HF_DATASET, THETA_CATALOG, ThetaModelSpec, get_spec
from model_genome.theta.download import download_file, hf_resolve_url
from model_genome.theta.prefs import (
    get_active_variant,
    load_prefs,
    save_prefs,
    set_active_variant,
)

logger = logging.getLogger(__name__)
_MAX_DL_JOBS = 8
_lock = threading.Lock()
_download_jobs: dict[str, dict[str, Any]] = {}
_cancel_flags: dict[str, threading.Event] = {}
_active_download: str | None = None


def variant_install_root(variant_id: str) -> Path:
    get_spec(variant_id)
    base = models_dir().resolve()
    root = (base / variant_id).resolve()
    if not root.is_relative_to(base):
        raise ValueError("path escapes models directory")
    return root


def _install_status(spec: ThetaModelSpec) -> dict[str, Any]:
    root = variant_install_root(spec.variant_id)
    detail = inspect_variant_dir(root, spec.variant_id)
    if detail is None:
        return {
            "variant_id": spec.variant_id,
            "installed": False,
            "state": "not_installed",
            "bytes_on_disk": 0,
            "missing_files": list(spec.model_files) + [spec.population_dataset_path.split("/")[-1]],
        }
    missing = detail.get("missing_files") or []
    files_ready = bool(detail.get("files_ready"))
    active = get_active_variant() == spec.variant_id
    state = "deployed" if files_ready else ("partial" if detail.get("model_dir_exists") else "not_installed")
    return {
        "variant_id": spec.variant_id,
        "installed": files_ready,
        "state": state,
        "active": active,
        "bytes_on_disk": int(detail.get("bytes_on_disk") or 0),
        "missing_files": missing,
        "display_label": detail.get("display_label"),
    }


def list_catalog_with_status() -> dict[str, Any]:
    models = []
    for spec in THETA_CATALOG:
        row = {
            "variant_id": spec.variant_id,
            "title": spec.title,
            "size_gb": spec.size_gb,
            "effect": spec.effect,
            "recommended": spec.recommended,
            "hf_model_repo": spec.hf_model_repo,
            "population_dataset": HF_DATASET,
        }
        row.update(_install_status(spec))
        models.append(row)
    return {
        "models_dir": str(models_dir()),
        "active_variant": get_active_variant(),
        "models": models,
        "download_busy": _active_download is not None,
    }


def _prune_download_jobs() -> None:
    if len(_download_jobs) <= _MAX_DL_JOBS:
        return
    done = [jid for jid, j in _download_jobs.items() if j.get("status") in ("completed", "failed", "cancelled")]
    for jid in done[: len(_download_jobs) - _MAX_DL_JOBS]:
        _download_jobs.pop(jid, None)
        _cancel_flags.pop(jid, None)


def get_download_job(job_id: str) -> dict[str, Any] | None:
    with _lock:
        job = _download_jobs.get(job_id)
        return dict(job) if job else None


def cancel_download(job_id: str) -> bool:
    with _lock:
        ev = _cancel_flags.get(job_id)
        job = _download_jobs.get(job_id)
    if ev is not None:
        ev.set()
    if job is not None and job.get("status") in ("queued", "running"):
        with _lock:
            job["status"] = "cancelled"
        return True
    return False


def _download_plan(spec: ThetaModelSpec) -> list[tuple[str, Path, bool]]:
    root = variant_install_root(spec.variant_id)
    plan: list[tuple[str, Path, bool]] = []
    for rel in spec.model_files:
        url = hf_resolve_url(spec.hf_model_repo, rel, dataset=False)
        dest = root / Path(rel)
        plan.append((url, dest, False))
    pop_rel = spec.population_dataset_path
    pop_name = Path(pop_rel).name
    url = hf_resolve_url(HF_DATASET, pop_rel, dataset=True)
    plan.append((url, root / pop_name, True))
    return plan


def _file_progress(
    job_id: str, index: int, file_count: int, bytes_before: int
) -> Callable[[int, int | None], None]:
    """Progress callback for one plan entry.

    The file index and the byte total of earlier files are bound here.
    A closure over the loop variables would report the wrong file if the
    downloader ever calls back after the loop has moved on.
    """

    def progress(received: int, total: int | None) -> None:
        with _lock:
            job = _download_jobs[job_id]
            job["bytes_done"] = bytes_before + received
            if total:
                job["bytes_total"] = bytes_before + total
                file_frac = received / total
                job["progress_pct"] = min(99.0, ((index + file_frac) / file_count) * 100.0)

    return progress


def _run_download(job_id: str, variant_id: str) -> None:
    global _active_download
    spec = get_spec(variant_id)
    cancel_ev = _cancel_flags[job_id]
    plan = _download_plan(spec)
    total_known = 0
    try:
        with _lock:
            job = _download_jobs[job_id]
            job["status"] = "running"
            job["total_files"] = len(plan)
        for index, (url, dest, _) in enumerate(plan):
            if cancel_ev.is_set():
                raise InterruptedError("cancelled")
            with _lock:
                job = _download_jobs[job_id]
                job["current_file"] = dest.name
                job["files_done"] = index
                job["progress_pct"] = (index / len(plan)) * 100.0 if plan else 0.0
            progress = _file_progress(job_id, index, len(plan), total_known)
            download_file(url, dest, on_progress=progress, cancel_check=cancel_ev.is_set)
            try:
                total_known += dest.stat().st_size
            except OSError:
                pass
            with _lock:
                job = _download_jobs[job_id]
                job["files_done"] = index + 1
                job["bytes_done"] = total_known
                if job.get("bytes_total") and job["bytes_total"] < total_known:
                    job["bytes_total"] = total_known
        set_active_variant(variant_id)
        with _lock:
            job = _download_jobs[job_id]
            job["status"] = "completed"
            job["progress_pct"] = 100.0
            job["files_done"] = len(plan)
    except InterruptedError:
        with _lock:
            _download_jobs[job_id]["status"] = "cancelled"
    except Exception as exc:
        logger.exception("theta download failed for %s", variant_id)
        with _lock:
            j = _download_jobs[job_id]
            j["status"] = "failed"
            j["error"] = str(exc)
    finally:
        with _lock:
            if _active_download == job_id:
                _active_download = None
        _prune_download_jobs()


def start_download(variant_id: str) -> str:
    get_spec(variant_id)
    with _lock:
        global _active_download
        if _active_download is not None:
            raise ValueError("別の Theta ダウンロードが実行中です")
        job_id = str(uuid.uuid4())
        _active_download = job_id
        _cancel_flags[job_id] = threading.Event()
        _download_jobs[job_id] = {
            "job_id": job_id,
            "kind": "theta_download",
            "variant_id": variant_id,
            "status": "queued",
            "progress_pct": 0.0,
            "files_done": 0,
            "total_files": 0,
            "current_file": None,
            "bytes_done": 0,
            "bytes_total": None,
            "error": None,
        }
    thread = threading.Thread(target=_run_download, args=(job_id, variant_id), daemon=True)
    thread.start()
    return job_id


def delete_variant(variant_id: str) -> None:
    get_spec(variant_id)
    with _lock:
        if _active_download is not None:
            raise ValueError("ダウンロード中は削除できません")
    root = variant_install_root(variant_id)
    if root.is_dir():
        shutil.rmtree(root)
    prefs = load_prefs()
    if prefs.get("active_variant") == variant_id:
        prefs.pop("active_variant", None)
        save_prefs(prefs)