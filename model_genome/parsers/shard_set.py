"""Logical view over every present shard of a split GGUF (read-only, no execution)."""
from __future__ import annotations

import mmap
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from model_genome.parsers.gguf_reader import GGUFFile, TensorInfo
from model_genome.parsers.gguf_shard import discover_shard_siblings, missing_shard_siblings


@dataclass
class ShardMember:
    path: Path
    gf: GGUFFile


@dataclass
class MergedTensors:
    """Duck-typed stand-in for ``GGUFFile`` where only ``.tensors`` is read."""

    tensors: list[TensorInfo]


@dataclass
class ShardSet:
    """Present shards in shard order, plus the ones that are missing or unreadable.

    A single (non-split) GGUF is a one-member set, so callers do not branch.
    """

    selected: Path
    members: list[ShardMember] = field(default_factory=list)
    missing: list[Path] = field(default_factory=list)
    errors: dict[Path, str] = field(default_factory=dict)

    @property
    def is_split(self) -> bool:
        return len(self.members) + len(self.missing) + len(self.errors) > 1

    @property
    def complete(self) -> bool:
        """True when every expected shard is on disk and parsed."""
        return not self.missing and not self.errors

    def selected_member(self) -> ShardMember | None:
        target = _resolved(self.selected)
        return next((m for m in self.members if _resolved(m.path) == target), None)

    def all_tensors(self) -> list[TensorInfo]:
        return [t for member in self.members for t in member.gf.tensors]

    def merged(self) -> MergedTensors:
        return MergedTensors(self.all_tensors())

    def tensor_count(self) -> int:
        return sum(len(member.gf.tensors) for member in self.members)

    def quant_hist(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.all_tensors():
            out[t.type_name] = out.get(t.type_name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def metadata_value(self, key: str) -> object:
        """First non-empty value across shards (shard 1 carries the model KV)."""
        for member in self.members:
            value = member.gf.metadata.get(key)
            if value not in (None, ""):
                return value
        return None

    def coverage_notes(self) -> list[str]:
        notes = [f"欠損シャード: {p.name}（このシャードのテンソルは未検査）" for p in self.missing]
        notes.extend(f"シャード読込失敗: {p.name} ({msg})" for p, msg in self.errors.items())
        return notes


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def open_shard_set(path: Path, *, primary: GGUFFile | None = None) -> ShardSet:
    """Parse every present shard of ``path``'s split set.

    Args:
        path: Selected file (any shard, or a plain GGUF).
        primary: Already-parsed header of ``path``. Reused instead of re-parsing.

    Returns:
        The shard set. Parse failures are recorded in ``errors``, never raised.
    """
    selected = _resolved(Path(path))
    shard_set = ShardSet(selected=selected)
    paths = discover_shard_siblings(selected) if selected.is_file() else [selected]
    shard_set.missing = missing_shard_siblings(selected) if selected.is_file() else []
    for shard_path in paths:
        if primary is not None and _resolved(shard_path) == selected:
            shard_set.members.append(ShardMember(shard_path, primary))
            continue
        try:
            shard_set.members.append(ShardMember(shard_path, GGUFFile(shard_path)))
        except (ValueError, OSError) as exc:
            shard_set.errors[shard_path] = str(exc)
    return shard_set


@contextmanager
def mapped_views(
    shard_set: ShardSet, selected_mm: mmap.mmap | None
) -> Iterator[list[tuple[GGUFFile, mmap.mmap]]]:
    """Yield ``(GGUFFile, mmap)`` for every member, mapping siblings read-only.

    The selected file reuses ``selected_mm`` (owned by its ``GuardedHandle``).
    Sibling mappings are closed on exit.
    """
    target = _resolved(shard_set.selected)
    views: list[tuple[GGUFFile, mmap.mmap]] = []
    with ExitStack() as stack:
        for member in shard_set.members:
            if _resolved(member.path) == target and selected_mm is not None:
                views.append((member.gf, selected_mm))
                continue
            fh = stack.enter_context(member.path.open("rb"))
            views.append((member.gf, stack.enter_context(mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ))))
        yield views
