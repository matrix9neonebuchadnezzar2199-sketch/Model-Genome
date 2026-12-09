"""Discover multi-part GGUF shards in the same directory (read-only)."""
from __future__ import annotations

import re
from pathlib import Path

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
# llama.cpp gguf-split の実用上限より十分大きい値。-00001-of-99999 のような偽装名で 10 万回 stat させない。
MAX_SHARD_TOTAL = 1024


def parse_shard_suffix(path: Path) -> tuple[int, int] | None:
    m = _SHARD_RE.search(path.name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _shard_layout(path: Path) -> tuple[Path, str, int] | None:
    """Return ``(parent, stem, total)`` for a plausible split name, else ``None``."""
    parsed = parse_shard_suffix(path)
    if parsed is None:
        return None
    idx, total = parsed
    if total < 1 or total > MAX_SHARD_TOTAL or idx < 1 or idx > total:
        return None
    stem = path.name[: _SHARD_RE.search(path.name).start()]  # type: ignore[union-attr]
    return path.parent, stem, total


def _expected_shards(parent: Path, stem: str, total: int) -> list[Path]:
    return [parent / f"{stem}-{part:05d}-of-{total:05d}.gguf" for part in range(1, total + 1)]


def discover_shard_siblings(path: Path) -> list[Path]:
    """Return sorted shard paths including ``path`` when it is part of a split set."""
    path = path.resolve()
    if not path.is_file():
        return []
    layout = _shard_layout(path)
    if layout is None:
        return [path]
    found = [candidate for candidate in _expected_shards(*layout) if candidate.is_file()]
    return found if found else [path]


def missing_shard_siblings(path: Path) -> list[Path]:
    """Expected ``-0000k-of-0000N.gguf`` siblings that are not on disk.

    Returns:
        Missing shard paths in order. Empty for a single file, a complete set,
        or an implausible ``N`` (over ``MAX_SHARD_TOTAL``), which is treated as
        a plain file name.
    """
    path = path.resolve()
    layout = _shard_layout(path)
    if layout is None:
        return []
    return [candidate for candidate in _expected_shards(*layout) if not candidate.is_file()]


def combined_shard_bytes(paths: list[Path]) -> int:
    return sum(p.stat().st_size for p in paths if p.is_file())
