"""Bounded, read-only sidecar reads next to a model weight file (no follow-links)."""

from __future__ import annotations

import json
import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_SIDECAR_BYTES = 256 * 1024

_ALLOWED_SIDECAR_NAMES = frozenset({"Modelfile", "tokenizer_config.json"})


@dataclass(frozen=True)
class SidecarReadResult:
    """Outcome of opening one expected neighbor file."""

    status: str  # ok | absent | unreadable | link | too_large | malformed | not_regular
    text: str | None = None
    parsed_json: dict | None = None


def _is_link_or_reparse(info: os.stat_result) -> bool:
    if stat.S_ISLNK(info.st_mode):
        return True
    tag = getattr(info, "st_reparse_tag", 0) or 0
    return tag != 0


def _same_stat_identity(a: os.stat_result, b: os.stat_result) -> bool:
    if a.st_size != b.st_size:
        return False
    if getattr(a, "st_dev", None) != getattr(b, "st_dev", None):
        return False
    if getattr(a, "st_ino", None) != getattr(b, "st_ino", None):
        return False
    return True


def _open_nofollow(path: Path) -> int:
    flags = os.O_RDONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY  # type: ignore[attr-defined]
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW  # type: ignore[attr-defined]
    return os.open(path, flags)


def _text_has_invalid_unicode(text: str) -> bool:
    try:
        text.encode("utf-8", "strict")
    except UnicodeEncodeError:
        return True
    for ch in text:
        o = ord(ch)
        if 0xD800 <= o <= 0xDFFF:
            return True
    return False


def _json_value_has_invalid_unicode(value: object) -> bool:
    if isinstance(value, str):
        return _text_has_invalid_unicode(value)
    if isinstance(value, dict):
        return any(_json_value_has_invalid_unicode(k) or _json_value_has_invalid_unicode(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_json_value_has_invalid_unicode(item) for item in value)
    return False


def read_bounded_text(model_path: Path, filename: str, *, max_bytes: int = MAX_SIDECAR_BYTES) -> SidecarReadResult:
    """Read ``filename`` from the model directory only (exact name match).

    Args:
        model_path: Selected weight file.
        filename: Basename only (e.g. ``Modelfile``).
        max_bytes: Reject larger regular files.

    Returns:
        Parsed outcome. Text is capped; never resolves paths found inside content.
    """
    if "/" in filename or "\\" in filename or filename in (".", ".."):
        return SidecarReadResult(status="malformed")
    if filename not in _ALLOWED_SIDECAR_NAMES:
        return SidecarReadResult(status="malformed")
    target = model_path.parent / filename
    try:
        info = target.lstat()
    except FileNotFoundError:
        return SidecarReadResult(status="absent")
    except OSError as exc:
        logger.debug("sidecar lstat failed %s: %s", target, exc)
        return SidecarReadResult(status="unreadable")
    if _is_link_or_reparse(info):
        return SidecarReadResult(status="link")
    if stat.S_ISFIFO(info.st_mode):
        return SidecarReadResult(status="not_regular")
    if not stat.S_ISREG(info.st_mode):
        return SidecarReadResult(status="not_regular")
    if info.st_size > max_bytes:
        return SidecarReadResult(status="too_large")

    fd: int | None = None
    try:
        fd = _open_nofollow(target)
        open_stat = os.fstat(fd)
        if not _same_stat_identity(info, open_stat):
            return SidecarReadResult(status="unreadable")
        with os.fdopen(fd, "rb") as handle:
            fd = None
            raw = handle.read(max_bytes + 1)
    except OSError as exc:
        logger.debug("sidecar read failed %s: %s", target, exc)
        return SidecarReadResult(status="unreadable")
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    if len(raw) > max_bytes:
        return SidecarReadResult(status="too_large")
    if not raw and filename.endswith(".json"):
        return SidecarReadResult(status="malformed")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return SidecarReadResult(status="malformed")
    if "\x00" in text:
        return SidecarReadResult(status="malformed")
    if _text_has_invalid_unicode(text):
        return SidecarReadResult(status="malformed")
    return SidecarReadResult(status="ok", text=text)


def read_tokenizer_config(model_path: Path) -> SidecarReadResult:
    """Parse ``tokenizer_config.json`` when present and object-shaped."""
    base = read_bounded_text(model_path, "tokenizer_config.json")
    if base.status != "ok" or base.text is None:
        return base
    try:
        payload = json.loads(base.text)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return SidecarReadResult(status="malformed")
    if not isinstance(payload, dict):
        return SidecarReadResult(status="malformed")
    if _json_value_has_invalid_unicode(payload):
        return SidecarReadResult(status="malformed")
    return SidecarReadResult(status="ok", text=base.text, parsed_json=payload)