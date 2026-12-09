from __future__ import annotations

import json
import mmap
import re
from pathlib import Path
from typing import Any

from llm_dna.guard.file_guard import GuardedHandle
from llm_dna.parsers.gguf_reader import GGUFFile
from llm_dna.paths import ensure_models_dir, resolve_model_path

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/]{0,127}$")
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


def load_user_db() -> dict[str, Any]:
    path = user_references_path()
    if not path.is_file():
        return {"schema_version": 2, "models": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("models"), dict):
            return data
    except json.JSONDecodeError:
        pass
    return {"schema_version": 2, "models": {}}


def save_user_db(data: dict[str, Any]) -> None:
    path = user_references_path()
    ensure_models_dir()
    tmp = path.with_suffix(".json.tmp")
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    tmp.write_text(payload + "\n", encoding="utf-8")
    tmp.replace(path)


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
    db = load_user_db()
    models = db.setdefault("models", {})
    if mid not in models:
        return False
    del models[mid]
    save_user_db(db)
    return True


def _collect_hashes_streaming(gf: GGUFFile, path: Path) -> dict[str, str]:
    """全テンソルを 4MiB 読みでハッシュする。mmap 全走査はワーキングセットを膨らませる。"""
    observed: dict[str, str] = {}
    with path.open("rb") as fh:
        for t in gf.tensors:
            digest = gf.blake2b_tensor_stream(fh, t)
            if digest is not None:
                observed[t.name] = digest
    return observed


def _collect_hashes(
    gf: GGUFFile, mm: mmap.mmap, *, deep: bool
) -> dict[str, str]:
    # dna_diff が load_user_db をモジュール先頭で読むため、定数は関数内で取る。
    from llm_dna.scan.dna_diff import MAX_HASH_BYTES, MAX_SINGLE_TENSOR_BYTES

    if deep:
        return _collect_hashes_streaming(gf, gf.path)
    observed: dict[str, str] = {}
    total_tensor_bytes = sum(gf.effective_bytes(t) or 0 for t in gf.tensors)
    budgeted = not deep and total_tensor_bytes > MAX_HASH_BYTES
    hashed_bytes = 0
    for t in gf.tensors:
        if len(observed) >= 400 and not deep:
            break
        nb = gf.effective_bytes(t) or 0
        if budgeted:
            if hashed_bytes >= MAX_HASH_BYTES:
                break
            if nb > MAX_SINGLE_TENSOR_BYTES:
                continue
        digest = gf.blake2b_tensor(mm, t)
        if digest is None:
            continue
        observed[t.name] = digest
        hashed_bytes += nb
    return observed


def _geometry_from_gf(gf: GGUFFile) -> tuple[str, dict[str, float], int]:
    arch = str(gf.metadata.get("general.architecture") or "")
    quant_bytes: dict[str, float] = {}
    for t in gf.tensors:
        nb = gf.effective_bytes(t) or 0
        quant_bytes[t.type_name] = quant_bytes.get(t.type_name, 0.0) + float(nb)
    return arch, quant_bytes, len(gf.tensors)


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
            arch, expert_bytes, tensor_count = _geometry_from_gf(gf)
            hashes = _collect_hashes(gf, mm, deep=deep)
        verify = handle.verify_unchanged()
        if not verify.get("unchanged"):
            raise ValueError("source file changed during enroll (GuardedHandle)")
    finally:
        handle.close()

    if not hashes:
        raise ValueError("no tensor hashes collected (unsupported or empty GGUF)")

    file_bytes = resolved.stat().st_size
    entry = {
        "display_name": mid,
        "arch": arch,
        "tensors": tensor_count,
        "bytes": file_bytes,
        "expert_bytes": expert_bytes,
        "repo": repo.strip(),
        "files": [resolved.name],
        "tensor_hashes": hashes,
        "source": "user",
        "enrolled_path": str(resolved),
    }
    db = load_user_db()
    db.setdefault("models", {})[mid] = entry
    save_user_db(db)
    return {"model_id": mid, "tensor_hashes": len(hashes), "arch": arch, "bytes": file_bytes}