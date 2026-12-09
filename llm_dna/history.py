from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from llm_dna.paths import ensure_models_dir
from llm_dna.schema.report import InspectionJobResult, ModelCompareResult

_HISTORY_NAME = ".llm-dna-history.json"
_MAX_ENTRIES = 50


def history_path() -> Path:
    return ensure_models_dir() / _HISTORY_NAME


def _load() -> dict[str, Any]:
    path = history_path()
    if not path.is_file():
        return {"schema_version": 1, "entries": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("entries"), list):
            return data
    except json.JSONDecodeError:
        pass
    return {"schema_version": 1, "entries": []}


def _save(data: dict[str, Any]) -> None:
    ensure_models_dir()
    path = history_path()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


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
    data = _load()
    entries = [e for e in data.get("entries") or [] if e.get("entry_id") != entry_id]
    if len(entries) == len(data.get("entries") or []):
        return False
    data["entries"] = entries
    _save(data)
    return True


def _append(entry: dict[str, Any]) -> str:
    data = _load()
    entries = list(data.get("entries") or [])
    entries.insert(0, entry)
    data["entries"] = entries[:_MAX_ENTRIES]
    _save(data)
    return str(entry["entry_id"])


def record_analysis(result: InspectionJobResult, *, path: str) -> str:
    entry_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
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
    now = datetime.now(timezone.utc).isoformat()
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