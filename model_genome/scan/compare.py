"""Static A/B diff for GGUF and safetensors. Weights are never executed."""

from __future__ import annotations

import hashlib
import json
import mmap
import re
import struct
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from model_genome.guard.file_guard import GuardedHandle
from model_genome.parsers.gguf_reader import GGUFFile, TensorInfo
from model_genome.parsers.gguf_shard import combined_shard_bytes
from model_genome.parsers.shard_set import open_shard_set
from model_genome.parsers.tensor_io import blake2b_streaming, fingerprint_3point
from model_genome.scan.pipeline import _read_safetensors_meta
from model_genome.scan.security import detect_format
from model_genome.scan.supply_chain import compare_supply_chain
from model_genome.scan.weight_comparison import compare_gguf_weights, not_applicable_weight_comparison
from model_genome.schema.report import CompareTensorDiff, LayerDeltaItem, ModelCompareResult

# Phase 16 bounded GGUF numeric compare (mirrors weight_comparison.py caps).
WEIGHT_CMP_MAX_TENSORS = 48
WEIGHT_CMP_MAX_BYTES = 64 * 1024 * 1024
WEIGHT_CMP_MAX_ELEMS = 256

_HASH_CHUNK = 1 << 20
# 進捗イベントは 4MiB ごと、またはテンソル境界で出す。
_PROGRESS_STEP = 4 * 1024 * 1024
_MAX_TENSORS = 2000
_MAX_ADDED = 64
_MAX_REMOVED = 64
_MAX_OUTPUT = 32
_MAX_LAYERS = 48
_MAX_SAMPLE = 48
_MAX_LAYER_NAMES = 4
_HEADER_CAP = 16 * 1024 * 1024
_SUPPORTED = frozenset({"gguf", "safetensors"})
_LAYER_RE = re.compile(r"(?:blk\.|model\.layers\.)(\d+)")
_OUTPUT_TOKENS = ("output.weight", "output_hc_", "lm_head", "mtp.", "attn_output", "ssm_out")
_RESIDUAL_TOKENS = ("attn_output", "ssm_out")
_HEAD_TOKENS = ("output.weight", "output_hc_", "lm_head", "mtp.")


@dataclass(frozen=True)
class _IndexedTensor:
    name: str
    type_name: str
    digest: str | None


@dataclass
class _HashProgress:
    """Shared Stage 2 byte counter for files A and B.

    Denominator is the sum of file sizes. Numerator is bytes actually hashed.
    """

    total: int
    on_progress: Callable[[float, int, str], None] | None
    cancel_check: Callable[[], bool] | None
    bytes_done: int = 0
    pending: int = 0
    side: str = "A"
    name: str = ""

    def raise_if_cancelled(self) -> None:
        if self.cancel_check is not None and self.cancel_check():
            raise InterruptedError("cancelled")

    def cancel_probe(self) -> bool:
        """Adapter for ``blake2b_streaming``: raise instead of returning a partial hash."""
        self.raise_if_cancelled()
        return False

    def add_bytes(self, n: int) -> None:
        self.raise_if_cancelled()
        if n <= 0:
            self._emit(force=False)
            return
        self.bytes_done += n
        self.pending += n
        self._emit(force=False)

    def _emit(self, *, force: bool) -> None:
        if self.on_progress is None:
            return
        if not force and self.pending < _PROGRESS_STEP:
            return
        self.pending = 0
        total = self.total if self.total > 0 else 1
        pct = min(99.0, max(1.0, (self.bytes_done / total) * 98.0))
        self.on_progress(pct, self.bytes_done, f"{self.side}:{self.name}")

    def finish_tensor(self) -> None:
        """テンソル境界では 4MiB 未満でも一度通知する。"""
        self._emit(force=True)


def compare_models(
    path_a: str,
    path_b: str,
    *,
    mode: str = "stage1",
    on_progress: Callable[[float, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> ModelCompareResult:
    handle_a: GuardedHandle | None = None
    handle_b: GuardedHandle | None = None
    try:
        handle_a = GuardedHandle.open(path_a)
        handle_b = GuardedHandle.open(path_b)
        with handle_a.path.open("rb") as fh_a, handle_b.path.open("rb") as fh_b:
            head_a = fh_a.read(64)
            fh_a.seek(0)
            head_b = fh_b.read(64)
            fh_b.seek(0)
            fmt_a = detect_format(handle_a.path, head_a)
            fmt_b = detect_format(handle_b.path, head_b)
            if fmt_a != fmt_b or fmt_a not in _SUPPORTED:
                raise ValueError(f"unsupported or mismatched formats: {fmt_a} vs {fmt_b}")
            full_hash = mode == "stage2_full"
            # 分母は両ファイルのサイズ。分子はハッシュしたテンソルバイト（A と B で共有）。
            progress: _HashProgress | None = None
            if full_hash:
                total_bytes = max(1, _side_bytes(handle_a.path, fmt_a) + _side_bytes(handle_b.path, fmt_b))
                progress = _HashProgress(total_bytes, on_progress, cancel_check)
            indexed_a, notes_a = _index_tensors(
                fmt_a, handle_a.path, fh_a, full_hash=full_hash, side="A", progress=progress
            )
            indexed_b, notes_b = _index_tensors(
                fmt_b, handle_b.path, fh_b, full_hash=full_hash, side="B", progress=progress
            )
        guard_a = handle_a.verify_unchanged()
        guard_b = handle_b.verify_unchanged()
        result = _assemble(
            path_a=str(handle_a.path),
            path_b=str(handle_b.path),
            fmt=fmt_a,
            indexed_a=indexed_a,
            indexed_b=indexed_b,
            guard_a=guard_a,
            guard_b=guard_b,
            extra_notes=notes_a + notes_b,
        )
        shard_a = open_shard_set(handle_a.path) if fmt_a == "gguf" else None
        shard_b = open_shard_set(handle_b.path) if fmt_b == "gguf" else None
        gf_a = shard_a.selected_member().gf if shard_a and shard_a.selected_member() else None
        gf_b = shard_b.selected_member().gf if shard_b and shard_b.selected_member() else None
        meta_a = _safetensors_meta_for_path(handle_a.path) if fmt_a == "safetensors" else None
        meta_b = _safetensors_meta_for_path(handle_b.path) if fmt_b == "safetensors" else None
        result.supply_chain = compare_supply_chain(
            handle_a.path,
            handle_b.path,
            fmt_a=fmt_a,
            fmt_b=fmt_b,
            shard_a=shard_a,
            shard_b=shard_b,
            gf_a=gf_a,
            gf_b=gf_b,
            meta_a=meta_a,
            meta_b=meta_b,
        )
        if fmt_a == "gguf":
            try:
                result.weight_comparison = compare_gguf_weights(
                    handle_a.path,
                    handle_b.path,
                    cancel_check=cancel_check,
                )
            except InterruptedError:
                wc = result.weight_comparison
                result.weight_comparison = wc.model_copy(
                    update={"state": "partial", "reasons": [*wc.reasons, "cancelled"][:16]}
                )
        else:
            result.weight_comparison = not_applicable_weight_comparison(fmt_a)
        result.analysis_stage = "stage2_full" if full_hash else "stage1_sampled"
        result.can_deep_verify = True
        if not full_hash:
            result.notes.append("Stage 1: 3-point fingerprint (先頭/中央/末尾 64KiB)。厳密比較は Stage 2 ジョブを使用")
        return result
    finally:
        if handle_a is not None:
            handle_a.close()
        if handle_b is not None:
            handle_b.close()


def _safetensors_meta_for_path(path: Path) -> dict:
    with path.open("rb") as handle:
        mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            return _read_safetensors_meta(mapped)
        finally:
            mapped.close()


def _side_bytes(path: Path, fmt: str) -> int:
    """Progress denominator for one side: every present shard of a split GGUF."""
    if fmt != "gguf":
        return path.stat().st_size
    shard_set = open_shard_set(path)
    return combined_shard_bytes([m.path for m in shard_set.members]) or path.stat().st_size


def _hash_gguf_tensor(
    gf: GGUFFile,
    fh,
    tensor: TensorInfo,
    *,
    full_hash: bool,
    progress: _HashProgress | None = None,
) -> str | None:
    rng = gf.tensor_byte_range(tensor)
    if rng is None:
        return None
    start, end = rng
    if full_hash:
        return blake2b_streaming(
            fh,
            start,
            end,
            cancel=None if progress is None else progress.cancel_probe,
            on_chunk=None if progress is None else progress.add_bytes,
        )
    return fingerprint_3point(fh, start, end)


def _index_tensors(
    fmt: str,
    path,
    fh,
    *,
    full_hash: bool,
    side: str = "A",
    progress: _HashProgress | None = None,
) -> tuple[list[_IndexedTensor], list[str]]:
    if fmt == "gguf":
        return _index_gguf(path, fh, full_hash=full_hash, side=side, progress=progress)
    return _index_safetensors(fh, full_hash=full_hash, side=side, progress=progress)


def _begin_tensor(progress: _HashProgress | None, side: str, name: str) -> None:
    if progress is None:
        return
    progress.raise_if_cancelled()
    progress.side = side
    progress.name = name


def _index_gguf(
    path,
    fh,
    *,
    full_hash: bool,
    side: str = "A",
    progress: _HashProgress | None = None,
) -> tuple[list[_IndexedTensor], list[str]]:
    """Index every tensor of a GGUF, merging all present shards of a split set into one model."""
    shard_set = open_shard_set(Path(path))
    selected = shard_set.selected_member()
    if selected is None:
        # 単一ファイル時代と同じく、壊れたヘッダは ValueError（API では 400）。
        raise ValueError(next(iter(shard_set.errors.values()), f"unreadable GGUF: {path}"))
    notes: list[str] = []
    indexed: list[_IndexedTensor] = []
    seen: set[str] = set()
    capped = False
    for member in shard_set.members:
        gf = member.gf
        tag = "" if member is selected else f"{member.path.name}: "
        issues = gf.validate_bounds()
        if issues:
            notes.append(f"GGUF bounds: {tag}" + "; ".join(issues[:4]))
        notes.extend(f"{side}: {tag}{note}" for note in gf.inferred_type_notes())
        with nullcontext(fh) if member is selected else member.path.open("rb") as member_fh:
            for tensor in gf.tensors:
                if tensor.name in seen:
                    continue
                if len(indexed) >= _MAX_TENSORS:
                    capped = True
                    break
                seen.add(tensor.name)
                _begin_tensor(progress, side, tensor.name)
                digest = _hash_gguf_tensor(
                    gf, member_fh, tensor, full_hash=full_hash, progress=progress if full_hash else None
                )
                indexed.append(_IndexedTensor(tensor.name, tensor.type_name, digest))
                if progress is not None and full_hash:
                    progress.finish_tensor()
        if capped:
            break
    if shard_set.is_split:
        notes.append(f"{side}: shard merge {len(shard_set.members)} parts, {shard_set.tensor_count()} tensors")
    notes.extend(f"{side}: {note}" for note in shard_set.coverage_notes())
    if capped:
        notes.append(f"tensor cap {_MAX_TENSORS}")
    return indexed, notes


def _offset_pair(raw: object) -> tuple[int, int] | None:
    if not isinstance(raw, list) or len(raw) != 2:
        return None
    start, stop = raw[0], raw[1]
    if isinstance(start, bool) or isinstance(stop, bool):
        return None
    if not isinstance(start, (int, float)) or not isinstance(stop, (int, float)):
        return None
    if isinstance(start, float) and not start.is_integer():
        return None
    if isinstance(stop, float) and not stop.is_integer():
        return None
    start_i, stop_i = int(start), int(stop)
    if start_i < 0 or stop_i < start_i:
        return None
    return start_i, stop_i


def _index_safetensors(
    fh,
    *,
    full_hash: bool,
    side: str = "A",
    progress: _HashProgress | None = None,
) -> tuple[list[_IndexedTensor], list[str]]:
    fh.seek(0)
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        size = len(mm)
        if size < 8:
            raise ValueError("safetensors header truncated")
        header_len = struct.unpack("<Q", mm[:8])[0]
        if header_len <= 0 or header_len > _HEADER_CAP:
            raise ValueError(f"safetensors header length out of range: {header_len}")
        end = 8 + header_len
        if end > size:
            raise ValueError("safetensors header extends past file")
        try:
            header = json.loads(bytes(mm[8:end]).decode("utf-8"))
        except RecursionError as exc:
            raise ValueError("invalid safetensors header: nesting too deep") from exc
        if not isinstance(header, dict):
            # ファイル内容の不正は入力エラー。API はこの ValueError を HTTP 400 に写す（TypeError だと 500 になる）。
            raise ValueError("safetensors header is not an object")  # noqa: TRY004
        indexed: list[_IndexedTensor] = []
        seen: set[str] = set()
        capped = False
        oob_names: list[str] = []
        for name, spec in header.items():
            if name == "__metadata__":
                continue
            if name in seen:
                continue
            if len(indexed) >= _MAX_TENSORS:
                capped = True
                break
            seen.add(name)
            _begin_tensor(progress, side, name)
            t_type, t_digest, oob = _safetensors_type_and_hash(
                mm,
                end,
                spec,
                full_hash=full_hash,
                on_chunk=None if progress is None or not full_hash else progress.add_bytes,
                cancel_check=None if progress is None or not full_hash else progress.cancel_probe,
            )
            if oob:
                oob_names.append(str(name))
            indexed.append(_IndexedTensor(name, t_type, t_digest))
            if progress is not None and full_hash:
                progress.finish_tensor()
        notes: list[str] = []
        if oob_names:
            notes.append("safetensors bounds: past EOF (" + ", ".join(oob_names[:4]) + ")")
        if capped:
            notes.append(f"tensor cap {_MAX_TENSORS}")
        return indexed, notes
    finally:
        mm.close()


def _safetensors_type_and_hash(
    mm: mmap.mmap,
    payload_base: int,
    spec: object,
    *,
    full_hash: bool,
    on_chunk: Callable[[int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[str, str | None, bool]:
    if not isinstance(spec, dict):
        return "unknown", None, False
    raw_dtype = spec.get("dtype")
    type_name = raw_dtype if isinstance(raw_dtype, str) and raw_dtype else "unknown"
    pair = _offset_pair(spec.get("data_offsets"))
    if pair is None:
        return type_name, None, False
    start, stop = pair
    abs_start = payload_base + start
    abs_end = payload_base + stop
    mm_len = len(mm)
    if abs_start > mm_len or abs_end > mm_len:
        return type_name, None, True
    if full_hash:
        hasher = hashlib.blake2b(digest_size=16)
        pos = abs_start
        while pos < abs_end:
            # cancel_probe はキャンセル時に InterruptedError を送出する。
            if cancel_check is not None and cancel_check():
                raise InterruptedError("cancelled")
            nxt = min(pos + _HASH_CHUNK, abs_end)
            hasher.update(mm[pos:nxt])
            if on_chunk is not None:
                on_chunk(nxt - pos)
            pos = nxt
        return type_name, hasher.hexdigest(), False
    hasher = hashlib.blake2b(digest_size=16)
    span = abs_end - abs_start
    hasher.update(span.to_bytes(8, "little", signed=False))
    for off in (abs_start, abs_start + span // 2, max(abs_start, abs_end - 65536)):
        hasher.update(mm[off : min(off + 65536, abs_end)])
    return type_name, hasher.hexdigest(), False


def _role(name: str) -> str:
    lowered = name.lower()
    if any(token in lowered for token in _RESIDUAL_TOKENS):
        return "residual_patch"
    in_stack = "blk." in lowered or "model.layers." in lowered
    if not in_stack and any(token in lowered for token in _HEAD_TOKENS):
        return "head_patch"
    return "other"


def _is_output_altering(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in _OUTPUT_TOKENS)


def _layer_of(name: str) -> int | None:
    match = _LAYER_RE.search(name)
    if match is None:
        return None
    return int(match.group(1))


def _unchanged_note(guard_a: dict, guard_b: dict) -> str:
    if guard_a.get("unchanged") and guard_b.get("unchanged"):
        return "原本 A/B ともに読み取り専用検査・SHA-256 不変を確認"
    return (
        "原本の SHA-256 が検査前後で一致しません "
        f"(A={bool(guard_a.get('unchanged'))}, B={bool(guard_b.get('unchanged'))})"
    )


def _output_altering(modified_names: list[str], added_names: list[str]) -> list[str]:
    found: list[str] = []
    for name in modified_names + added_names:
        if name in found or not _is_output_altering(name):
            continue
        found.append(name)
        if len(found) >= _MAX_OUTPUT:
            break
    return found


def _layer_diffs(
    indexed_a: list[_IndexedTensor],
    indexed_b: list[_IndexedTensor],
    modified_names: set[str],
) -> list[LayerDeltaItem]:
    by_a = {item.name: item for item in indexed_a}
    by_b = {item.name: item for item in indexed_b}
    kinds: dict[int, dict[str, str]] = {}

    def touch(name: str, kind: str) -> None:
        layer = _layer_of(name)
        if layer is None:
            return
        kinds.setdefault(layer, {})[name] = kind

    for name in by_a:
        if name in by_b:
            touch(name, "modified" if name in modified_names else "identical")
        else:
            touch(name, "removed")
    for name in by_b:
        if name not in by_a:
            touch(name, "added")

    ranked: list[tuple[bool, int, LayerDeltaItem]] = []
    for layer, names in kinds.items():
        changed = [name for name, kind in names.items() if kind != "identical"]
        tags: list[str] = []
        if any(names[name] == "modified" for name in changed):
            tags.append("差分検出")
        if any(names[name] == "added" for name in changed):
            tags.append("追加テンソル")
        if any(names[name] == "removed" for name in changed):
            tags.append("削除テンソル")
        count = len(names)
        modified_count = len(changed)
        ranked.append(
            (
                bool(changed),
                layer,
                LayerDeltaItem(
                    layer=layer,
                    block_id="blocks",
                    tensor_count=count,
                    modified_tensors=modified_count,
                    refusal_projection=None,
                    delta_score=round(modified_count / count, 3) if count else 0.0,
                    status="modified" if changed else "clean",
                    tags=tags,
                    sample_tensors=(changed or list(names))[:_MAX_LAYER_NAMES],
                ),
            )
        )
    ranked.sort(key=lambda item: (not item[0], item[1]))
    selected = [item[2] for item in ranked[:_MAX_LAYERS]]
    selected.sort(key=lambda item: item.layer)
    return selected


def _assemble(
    *,
    path_a: str,
    path_b: str,
    fmt: str,
    indexed_a: list[_IndexedTensor],
    indexed_b: list[_IndexedTensor],
    guard_a: dict,
    guard_b: dict,
    extra_notes: list[str],
) -> ModelCompareResult:
    by_a = {item.name: item for item in indexed_a}
    by_b = {item.name: item for item in indexed_b}
    common_names = [name for name in by_a if name in by_b]
    added_all = [name for name in by_b if name not in by_a]
    removed_all = [name for name in by_a if name not in by_b]
    identical = 0
    modified_names: list[str] = []
    sample: list[CompareTensorDiff] = []
    for name in common_names:
        left, right = by_a[name], by_b[name]
        same = (
            left.digest is not None
            and left.digest == right.digest
            and left.type_name == right.type_name
        )
        if same:
            identical += 1
            continue
        modified_names.append(name)
        if len(sample) < _MAX_SAMPLE:
            sample.append(
                CompareTensorDiff(
                    name=name,
                    hash_a=left.digest or "",
                    hash_b=right.digest or "",
                    type_a=left.type_name,
                    type_b=right.type_name,
                    role=_role(name),
                )
            )
    common = len(common_names)
    similarity = round(identical / common * 100.0, 1) if common else 0.0
    notes = [_unchanged_note(guard_a, guard_b), *extra_notes]
    return ModelCompareResult(
        path_a=path_a,
        path_b=path_b,
        format_a=fmt,
        format_b=fmt,
        total_tensors_a=len(indexed_a),
        total_tensors_b=len(indexed_b),
        common_tensors=common,
        identical_tensors=identical,
        modified_tensors=len(modified_names),
        similarity_pct=similarity,
        added_in_b=added_all[:_MAX_ADDED],
        removed_in_b=removed_all[:_MAX_REMOVED],
        output_altering_changes=_output_altering(modified_names, added_all),
        layer_diffs=_layer_diffs(indexed_a, indexed_b, set(modified_names)),
        modified_sample=sample,
        notes=notes,
    )