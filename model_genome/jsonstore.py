"""Small JSON files under ``models_dir()``: locked read-modify-write and atomic replace."""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Windows ではウイルス対策・インデクサ・別スレッドの読込が開いている間 os.replace が PermissionError になる。
_REPLACE_ATTEMPTS = 6
_REPLACE_BACKOFF_S = 0.05

_locks_guard = threading.Lock()
_locks: dict[str, threading.RLock] = {}


def path_lock(path: Path) -> threading.RLock:
    """One re-entrant lock per JSON file, shared by every caller in the process."""
    key = os.path.normcase(str(path.resolve()))
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _locks[key] = lock
        return lock


def finite_json(value: Any) -> Any:
    """Copy of ``value`` with NaN / ±Inf floats replaced by ``None``.

    ``json.dumps(allow_nan=False)`` (Starlette's ``JSONResponse``) raises on
    non-finite floats, which turned one NaN in a probe into an HTTP 500.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return value


def read_json(path: Path, is_valid: Callable[[Any], bool]) -> tuple[Any | None, bool]:
    """Read ``path``.

    Returns:
        ``(data, corrupt)``. ``data`` is None when the file is missing or invalid;
        ``corrupt`` is True only when the file exists but its content cannot be used.

    Raises:
        OSError: When the file exists but cannot be read (locked, permissions).
            A transient read failure must never be mistaken for corruption.
    """
    if not path.is_file():
        return None, False
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        logger.warning("unreadable JSON store %s", path, exc_info=True)
        return None, True
    if not is_valid(data):
        logger.warning("JSON store %s has an unexpected shape", path)
        return None, True
    return data, False


def quarantine_corrupt(path: Path) -> Path | None:
    """Rename a corrupt store aside so the next save does not erase its contents."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = path.with_name(f"{path.name}.corrupt-{stamp}-{uuid.uuid4().hex[:8]}")
    try:
        path.replace(target)
    except OSError:
        logger.exception("could not quarantine corrupt JSON store %s", path)
        raise
    logger.warning("corrupt JSON store moved aside: %s -> %s", path, target)
    return target


def write_json_atomic(path: Path, data: Any) -> None:
    """Write ``data`` to a unique temp file, then replace ``path`` (retrying on Windows sharing errors).

    Raises:
        OSError: When the temp file cannot be written or the replace keeps failing.
    """
    payload = json.dumps(finite_json(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(payload, encoding="utf-8")
        for attempt in range(_REPLACE_ATTEMPTS):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == _REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(_REPLACE_BACKOFF_S * (attempt + 1))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                logger.warning("could not remove temp file %s", tmp, exc_info=True)
