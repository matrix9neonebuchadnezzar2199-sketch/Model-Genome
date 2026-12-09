"""Discover multi-part GGUF shards in the same directory (read-only)."""
from __future__ import annotations

import re
from pathlib import Path

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def parse_shard_suffix(path: Path) -> tuple[int, int] | None:
    m = _SHARD_RE.search(path.name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def discover_shard_siblings(path: Path) -> list[Path]:
    """Return sorted shard paths including ``path`` when it is part of a split set."""
    path = path.resolve()
    if not path.is_file():
        return []
    parsed = parse_shard_suffix(path)
    if parsed is None:
        return [path]
    _idx, total = parsed
    parent = path.parent
    stem = path.name[: _SHARD_RE.search(path.name).start()]  # type: ignore[union-attr]
    found: list[Path] = []
    for part in range(1, total + 1):
        candidate = parent / f"{stem}-{part:05d}-of-{total:05d}.gguf"
        if candidate.is_file():
            found.append(candidate)
    return found if found else [path]


def combined_shard_bytes(paths: list[Path]) -> int:
    return sum(p.stat().st_size for p in paths if p.is_file())