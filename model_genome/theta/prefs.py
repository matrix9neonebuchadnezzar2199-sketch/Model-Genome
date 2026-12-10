from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from model_genome.paths import models_dir
from model_genome.theta.catalog import all_variant_ids

logger = logging.getLogger(__name__)
# 旧名のまま残す。変えると既存の Theta 選択が読めなくなる。
_PREFS_NAME = ".llm-dna-theta.json"


def prefs_path() -> Path:
    return models_dir() / _PREFS_NAME


def load_prefs() -> dict[str, Any]:
    path = prefs_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        logger.warning("invalid theta prefs: %s", path, exc_info=True)
        return {}


def save_prefs(data: dict[str, Any]) -> None:
    path = prefs_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def get_active_variant() -> str | None:
    raw = load_prefs().get("active_variant")
    if isinstance(raw, str) and raw in all_variant_ids():
        return raw
    return None


def set_active_variant(variant_id: str) -> None:
    if variant_id not in all_variant_ids():
        raise ValueError(f"unknown variant: {variant_id}")
    prefs = load_prefs()
    prefs["active_variant"] = variant_id
    save_prefs(prefs)