from __future__ import annotations

import logging
import mmap
import re
from pathlib import Path
from typing import Any

from model_genome.guard.file_guard import GuardedHandle
from model_genome.jsonstore import (
    path_lock,
    quarantine_corrupt,
    read_json,
    write_json_atomic,
)
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.parsers.gguf_shard import combined_shard_bytes
from model_genome.parsers.shard_set import ShardSet, mapped_views, open_shard_set
from model_genome.paths import ensure_models_dir, resolve_model_path

logger = logging.getLogger(__name__)

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/]{0,127}$")
# 旧名のまま残す。変えると既存の指紋 DB が読めなくなる。
_USER_DB_NAME = ".llm-dna-references.json"


def user_references_path() -> Path:
    return ensure_models_dir() / _USER_DB_NAME


def _validate_model_id(model_id: str) -> str:
    mid = model_id.strip()
    if not mid or not _MODEL_ID_RE.fullmatch(mid):
        raise ValueError("invalid model_id: use 1-128 alnum._-/ chars")
    if ".." in mid or mid.startswith("/") or "\\" in mid:
        raise ValueError("invalid model_id path characters")
    if any(ord(c) < 32 for c in mid):
        raise ValueError("invalid model_id control characters")
    return mid


def _empty_db() -> dict[str, Any]:
    return {"schema_version": 2, "models": {}}


def _is_valid_db(data: Any) -> bool:
    return isinstance(data, dict) and isinstance(data.get("models"), dict)


def load_user_db() -> dict[str, Any]:
    """Read-only view. A corrupt or locked file reads as empty but stays on disk."""
    try:
        data, _corrupt = read_json(user_references_path(), _is_valid_db)
    except OSError:
        logger.warning("reference DB unreadable; using empty view", exc_info=True)
        return _empty_db()
    return data if data is not None else _empty_db()


def _load_for_update(path: Path) -> dict[str, Any]:
    """Caller holds ``path_lock``. A corrupt DB is moved aside rather than overwritten with ``{}``."""
    data, corrupt = read_json(path, _is_valid_db)
    if corrupt:
        quarantine_corrupt(path)
    return data if data is not None else _empty_db()


def save_user_db(data: dict[str, Any]) -> None:
    path = user_references_path()
    ensure_models_dir()
    with path_lock(path):
        write_json_atomic(path, data)


def list_user_references() -> list[dict[str, Any]]:
    db = load_user_db()
    out: list[dict[str, Any]] = []
    for model_id, spec in sorted((db.get("models") or {}).items()):
        if not isinstance(spec, dict):
            continue
        out.append(
            {
                "model_id": model_id,
                "repo": spec.get("repo") or "",
                "arch": spec.get("arch") or "",
                "tensors": int(spec.get("tensors") or 0),
                "bytes": int(spec.get("bytes") or 0),
                "source": "user",
                "hash_count": len(spec.get("tensor_hashes") or {}),
            }
        )
    return out


def delete_user_reference(model_id: str) -> bool:
    mid = _validate_model_id(model_id)
    path = user_references_path()
    with path_lock(path):
        db = _load_for_update(path)
        models = db.setdefault("models", {})
        if mid not in models:
            return False
        del models[mid]
        save_user_db(db)
    return True


def _collect_hashes_streaming(gf: GGUFFile, path: Path, observed: dict[str, str]) -> None:
    """全テンソルを 4MiB 読みでハッシュする。mmap 全走査はワーキングセットを膨らませる。"""
    with path.open("rb") as fh:
        for t in gf.tensors:
            digest = gf.blake2b_tensor_stream(fh, t)
            if digest is not None:
                observed[t.name] = digest


def _collect_hashes(views: list[tuple[GGUFFile, mmap.mmap]], *, deep: bool) -> dict[str, str]:
    """Hash every shard as one model: Stage 1 shares the 400-tensor / 64MiB budget across shards."""
    # dna_diff が load_user_db をモジュール先頭で読むため、定数は関数内で取る。
    from model_genome.scan.dna_diff import MAX_HASH_BYTES, MAX_SINGLE_TENSOR_BYTES

    observed: dict[str, str] = {}
    if deep:
        for gf, _mm in views:
            _collect_hashes_streaming(gf, gf.path, observed)
        return observed
    total_tensor_bytes = sum(gf.effective_bytes(t) or 0 for gf, _mm in views for t in gf.tensors)
    budgeted = total_tensor_bytes > MAX_HASH_BYTES
    hashed_bytes = 0
    for gf, mm in views:
        for t in gf.tensors:
            if len(observed) >= 400:
                return observed
            nb = gf.effective_bytes(t) or 0
            if budgeted:
                if hashed_bytes >= MAX_HASH_BYTES:
                    return observed
                if nb > MAX_SINGLE_TENSOR_BYTES:
                    continue
            digest = gf.blake2b_tensor(mm, t)
            if digest is None:
                continue
            observed[t.name] = digest
            hashed_bytes += nb
    return observed


def _geometry_from_shards(shard_set: ShardSet) -> tuple[str, dict[str, float], int]:
    arch = str(shard_set.metadata_value("general.architecture") or "")
    quant_bytes: dict[str, float] = {}
    for member in shard_set.members:
        for t in member.gf.tensors:
            nb = member.gf.effective_bytes(t) or 0
            quant_bytes[t.type_name] = quant_bytes.get(t.type_name, 0.0) + float(nb)
    return arch, quant_bytes, shard_set.tensor_count()


def enroll_model(
    path: str | Path,
    model_id: str,
    *,
    repo: str = "",
    deep: bool = False,
) -> dict[str, Any]:
    """Register a local GGUF fingerprint under ``models/.llm-dna-references.json``."""
    mid = _validate_model_id(model_id)
    resolved = resolve_model_path(str(path))
    if not resolved.is_file():
        raise ValueError("file not found")
    if resolved.suffix.lower() != ".gguf":
        raise ValueError("enroll supports GGUF only")

    handle = GuardedHandle.open(resolved)
    try:
        with handle.mmap() as mm:
            gf = GGUFFile(resolved)
            shard_set = open_shard_set(resolved, primary=gf)
            # 一部シャードだけの指紋は、完全なモデルと構造も件数も合わない誤った基準になる。
            if shard_set.missing or shard_set.errors:
                raise ValueError("cannot enroll an incomplete split GGUF: " + "; ".join(shard_set.coverage_notes()))
            arch, expert_bytes, tensor_count = _geometry_from_shards(shard_set)
            with mapped_views(shard_set, mm) as views:
                hashes = _collect_hashes(views, deep=deep)
        verify = handle.verify_unchanged()
        if not verify.get("unchanged"):
            raise ValueError("source file changed during enroll (GuardedHandle)")
    finally:
        handle.close()

    if not hashes:
        raise ValueError("no tensor hashes collected (unsupported or empty GGUF)")

    shard_paths = [member.path for member in shard_set.members]
    file_bytes = combined_shard_bytes(shard_paths) or resolved.stat().st_size
    entry = {
        "display_name": mid,
        "arch": arch,
        "tensors": tensor_count,
        "bytes": file_bytes,
        "expert_bytes": expert_bytes,
        "repo": repo.strip(),
        "files": [p.name for p in shard_paths],
        "tensor_hashes": hashes,
        "source": "user",
        "enrolled_path": str(resolved),
    }
    path = user_references_path()
    with path_lock(path):
        db = _load_for_update(path)
        db.setdefault("models", {})[mid] = entry
        save_user_db(db)
    return {"model_id": mid, "tensor_hashes": len(hashes), "arch": arch, "bytes": file_bytes}