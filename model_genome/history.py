from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from model_genome.jsonstore import (
    finite_json,
    path_lock,
    quarantine_corrupt,
    read_json,
    write_json_atomic,
)
from model_genome.paths import ensure_models_dir
from model_genome.schema.report import InspectionJobResult, ModelCompareResult

logger = logging.getLogger(__name__)

# 旧名のまま残す。変えると既存の解析履歴が読めなくなる。
_HISTORY_NAME = ".llm-dna-history.json"
_MAX_ENTRIES = 50


def history_path() -> Path:
    return ensure_models_dir() / _HISTORY_NAME


def _empty() -> dict[str, Any]:
    return {"schema_version": 1, "entries": []}


def _is_valid(data: Any) -> bool:
    return isinstance(data, dict) and isinstance(data.get("entries"), list)


def _load() -> dict[str, Any]:
    """Read-only view. A corrupt or locked file reads as empty but is left untouched on disk."""
    try:
        data, _corrupt = read_json(history_path(), _is_valid)
    except OSError:
        logger.warning("history unreadable; listing as empty", exc_info=True)
        return _empty()
    return data if data is not None else _empty()


def _load_for_update(path: Path) -> dict[str, Any]:
    """Caller holds ``path_lock``. A corrupt file is moved aside instead of being overwritten."""
    data, corrupt = read_json(path, _is_valid)
    if corrupt:
        quarantine_corrupt(path)
    return data if data is not None else _empty()


def _save(data: dict[str, Any]) -> None:
    ensure_models_dir()
    write_json_atomic(history_path(), data)


def list_entries() -> list[dict[str, Any]]:
    entries = _load().get("entries") or []
    out: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        out.append(
            {
                "entry_id": item.get("entry_id"),
                "kind": item.get("kind"),
                "created_at": item.get("created_at"),
                "label": item.get("label"),
                "path": item.get("path"),
                "path_a": item.get("path_a"),
                "path_b": item.get("path_b"),
            }
        )
    return out


def get_entry(entry_id: str) -> dict[str, Any] | None:
    for item in _load().get("entries") or []:
        if isinstance(item, dict) and item.get("entry_id") == entry_id:
            return item
    return None


def delete_entry(entry_id: str) -> bool:
    path = history_path()
    with path_lock(path):
        data = _load_for_update(path)
        current = data.get("entries") or []
        entries = [e for e in current if not (isinstance(e, dict) and e.get("entry_id") == entry_id)]
        if len(entries) == len(current):
            return False
        data["entries"] = entries
        _save(data)
    return True


def _append(entry: dict[str, Any]) -> str:
    path = history_path()
    with path_lock(path):
        data = _load_for_update(path)
        entries = list(data.get("entries") or [])
        entries.insert(0, finite_json(entry))
        data["entries"] = entries[:_MAX_ENTRIES]
        _save(data)
    return str(entry["entry_id"])


def record_analysis(result: InspectionJobResult, *, path: str) -> str:
    entry_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat()
    label = Path(path).name
    payload = result.model_dump()
    _append(
        {
            "entry_id": entry_id,
            "kind": "analyze",
            "created_at": now,
            "label": label,
            "path": path,
            "result": payload,
        }
    )
    return entry_id


def record_compare(result: ModelCompareResult, *, path_a: str, path_b: str) -> str:
    entry_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat()
    label = f"{Path(path_a).name} vs {Path(path_b).name}"
    _append(
        {
            "entry_id": entry_id,
            "kind": "compare",
            "created_at": now,
            "label": label,
            "path_a": path_a,
            "path_b": path_b,
            "result": result.model_dump(),
        }
    )
    return entry_id
