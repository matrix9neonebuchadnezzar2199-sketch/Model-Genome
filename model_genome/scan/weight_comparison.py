"""Bounded GGUF tensor dequant sampling for numeric A/B comparison (no full-weight reads)."""

from __future__ import annotations

import math
import mmap
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from model_genome.parsers.gguf_reader import GGUFFile, TensorInfo
from model_genome.parsers.shard_set import ShardMember, ShardSet, open_shard_set
from model_genome.scan.dequant import block_layout, dequant_row
from model_genome.schema.report import WeightComparison

WEIGHT_CMP_MAX_TENSORS = 48
WEIGHT_CMP_MAX_BYTES = 64 * 1024 * 1024
WEIGHT_CMP_MAX_ELEMS = 256

_SUPPORTED_TYPES = frozenset({"Q4_0", "IQ4_NL", "Q4_K", "Q6_K", "Q8_0", "F32", "F16", "BF16"})


def _spread_indices(n: int, limit: int) -> list[int]:
    if n <= 0:
        return []
    count = min(limit, n)
    if count == 1:
        return [0]
    return [round(i * (n - 1) / (count - 1)) for i in range(count)]


def _tensor_owner_map(shard_set: ShardSet) -> dict[str, tuple[ShardMember, TensorInfo]]:
    out: dict[str, tuple[ShardMember, TensorInfo]] = {}
    for member in shard_set.members:
        for tensor in member.gf.tensors:
            out.setdefault(tensor.name, (member, tensor))
    return out


def _cosine(a: list[float], b: list[float]) -> float | None:
    if len(a) != len(b) or not a:
        return None
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return None
    na_r = math.sqrt(na)
    nb_r = math.sqrt(nb)
    if not math.isfinite(na_r) or not math.isfinite(nb_r):
        return None
    value = dot / (na_r * nb_r)
    return value if math.isfinite(value) else None


def _shared_prefix_elems(t_a: TensorInfo, t_b: TensorInfo) -> tuple[int, bool] | None:
    """Block-aligned logical prefix length common to both tensors."""
    la = block_layout(t_a.type_name)
    lb = block_layout(t_b.type_name)
    if la is None or lb is None:
        return None
    be_a, be_b = la[0], lb[0]
    total = min(t_a.elements, t_b.elements)
    if total <= 0:
        return None
    lcm = be_a * be_b // math.gcd(be_a, be_b)
    cap = min(total, WEIGHT_CMP_MAX_ELEMS)
    n = (cap // lcm) * lcm
    if n <= 0 and total >= lcm:
        n = lcm
    if n <= 0:
        return None
    is_full = n >= total
    return n, is_full


def _decode_prefix_n(
    gf: GGUFFile,
    mm: mmap.mmap,
    tensor: TensorInfo,
    n_elems: int,
    *,
    bytes_budget: list[int],
) -> list[float] | None:
    layout = block_layout(tensor.type_name)
    if layout is None or n_elems <= 0:
        return None
    block_elems, block_bytes = layout
    if n_elems % block_elems:
        return None
    need = (n_elems // block_elems) * block_bytes
    if bytes_budget[0] + need > WEIGHT_CMP_MAX_BYTES:
        return None
    rng = gf.tensor_byte_range(tensor)
    if rng is None:
        return None
    start, end = rng
    if start < 0 or end > len(mm) or end - start < need:
        return None
    raw = mm[start : start + need]
    if len(raw) < need:
        return None
    vec = dequant_row(tensor.type_name, raw, n_elems)
    if vec is None or len(vec) != n_elems:
        return None
    bytes_budget[0] += need
    return vec


def _raise_if_cancelled(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise InterruptedError("cancelled")


def _pair_types_cross(t_a: TensorInfo, t_b: TensorInfo) -> bool:
    return t_a.type_name.upper() != t_b.type_name.upper()


def compare_gguf_weights(
    path_a: Path,
    path_b: Path,
    *,
    cancel_check: Callable[[], bool] | None = None,
) -> WeightComparison:
    """Deterministic spread sample of shape-aligned GGUF tensor pairs."""
    reasons: list[str] = []
    cross_quant = False
    cosines: list[float] = []
    sampled = 0
    bytes_budget = [0]
    eligible = 0
    pick_names: list[str] = []
    shape_mismatch = 0
    unsupported = 0
    undecodable = 0
    nonfinite = 0
    prefix_only = False
    shard_a = open_shard_set(path_a)
    shard_b = open_shard_set(path_b)
    try:
        if not shard_a.members or not shard_b.members:
            return WeightComparison(
                state="partial",
                reasons=["unreadable GGUF shard set"],
            )
        if shard_a.missing or shard_b.missing or shard_a.errors or shard_b.errors:
            reasons.append("incomplete shard set (missing or unreadable shards)")
        map_a = _tensor_owner_map(shard_a)
        map_b = _tensor_owner_map(shard_b)
        common = sorted(set(map_a) & set(map_b))
        eligible_names: list[str] = []
        for name in common:
            _raise_if_cancelled(cancel_check)
            t_a = map_a[name][1]
            t_b = map_b[name][1]
            if t_a.shape != t_b.shape:
                shape_mismatch += 1
                continue
            if _pair_types_cross(t_a, t_b):
                cross_quant = True
            eligible_names.append(name)
        eligible = len(eligible_names)
        if eligible == 0:
            _append_aggregate_reasons(
                reasons,
                shape_mismatch=shape_mismatch,
            )
            return WeightComparison(
                state="not_checked" if not reasons and shape_mismatch == 0 else "partial",
                eligible_tensors=0,
                reasons=_dedupe_reasons(reasons)[:16],
            )
        pick_names = _spread_pick_names(eligible_names, WEIGHT_CMP_MAX_TENSORS)

        with ExitStack() as stack:
            mmap_a: dict[Path, mmap.mmap] = {}
            mmap_b: dict[Path, mmap.mmap] = {}
            for member in shard_a.members:
                fh = stack.enter_context(member.path.open("rb"))
                mmap_a[member.path] = stack.enter_context(
                    mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                )
            for member in shard_b.members:
                fh = stack.enter_context(member.path.open("rb"))
                mmap_b[member.path] = stack.enter_context(
                    mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                )
            for name in pick_names:
                _raise_if_cancelled(cancel_check)
                member_a, t_a = map_a[name]
                member_b, t_b = map_b[name]
                type_a = t_a.type_name.upper()
                type_b = t_b.type_name.upper()
                sampled += 1
                shared = _shared_prefix_elems(t_a, t_b)
                if shared is None:
                    unsupported += 1
                    continue
                n_elems, is_full = shared
                if not is_full:
                    prefix_only = True
                if type_a not in _SUPPORTED_TYPES or type_b not in _SUPPORTED_TYPES:
                    unsupported += 1
                    continue
                mm_a = mmap_a[member_a.path]
                mm_b = mmap_b[member_b.path]
                vec_a = _decode_prefix_n(member_a.gf, mm_a, t_a, n_elems, bytes_budget=bytes_budget)
                vec_b = _decode_prefix_n(member_b.gf, mm_b, t_b, n_elems, bytes_budget=bytes_budget)
                if vec_a is None or vec_b is None:
                    if bytes_budget[0] >= WEIGHT_CMP_MAX_BYTES:
                        reasons.append("byte budget cap reached")
                    else:
                        undecodable += 1
                    continue
                cos = _cosine(vec_a, vec_b)
                if cos is None:
                    nonfinite += 1
                    continue
                cosines.append(cos)
    except InterruptedError:
        reasons.append("cancelled")
        _append_aggregate_reasons(
            reasons,
            shape_mismatch=shape_mismatch,
            unsupported=unsupported,
            undecodable=undecodable,
            nonfinite=nonfinite,
            prefix_only=prefix_only,
            cross_quant=cross_quant,
        )
        return WeightComparison(
            state="partial",
            sampled_tensors=sampled,
            eligible_tensors=eligible,
            mean_cosine=round(sum(cosines) / len(cosines), 6) if cosines else None,
            cross_quantization=cross_quant,
            reasons=_dedupe_reasons(reasons)[:16],
        )

    _append_aggregate_reasons(
        reasons,
        shape_mismatch=shape_mismatch,
        unsupported=unsupported,
        undecodable=undecodable,
        nonfinite=nonfinite,
        prefix_only=prefix_only,
        cross_quant=cross_quant,
    )
    if capped_reason := _cap_reason(eligible, len(pick_names)):
        reasons.append(capped_reason)

    mean = round(sum(cosines) / len(cosines), 6) if cosines else None
    state = _resolve_state(
        eligible=eligible,
        sampled=sampled,
        picked=len(pick_names),
        cosines=len(cosines),
        incomplete_shards=bool(shard_a.missing or shard_b.missing or shard_a.errors or shard_b.errors),
        capped=len(eligible_names) > WEIGHT_CMP_MAX_TENSORS,
        byte_capped=bytes_budget[0] >= WEIGHT_CMP_MAX_BYTES,
        prefix_only=prefix_only,
        unsupported=unsupported,
        undecodable=undecodable,
        nonfinite=nonfinite,
    )
    return WeightComparison(
        state=state,
        sampled_tensors=sampled,
        eligible_tensors=eligible,
        mean_cosine=mean,
        cross_quantization=cross_quant,
        reasons=_dedupe_reasons(reasons)[:16],
    )


def _append_aggregate_reasons(
    reasons: list[str],
    *,
    shape_mismatch: int = 0,
    unsupported: int = 0,
    undecodable: int = 0,
    nonfinite: int = 0,
    prefix_only: bool = False,
    cross_quant: bool = False,
) -> None:
    if shape_mismatch:
        reasons.append(f"shape mismatch on {shape_mismatch} tensor pairs")
    if unsupported:
        reasons.append(f"unsupported quantization on {unsupported} samples")
    if undecodable:
        reasons.append(f"incomplete or undecodable payload on {undecodable} samples")
    if nonfinite:
        reasons.append(f"zero or non-finite sample on {nonfinite} samples")
    if prefix_only:
        reasons.append("prefix-only dequant sample (not full tensors)")
    if cross_quant:
        reasons.append("cross-quantization pairs present; per-side dequant cosine")


def _spread_pick_names(names: list[str], limit: int) -> list[str]:
    if len(names) <= limit:
        return list(names)
    idxs = _spread_indices(len(names), limit)
    return [names[i] for i in idxs]


def _cap_reason(eligible: int, picked: int) -> str | None:
    if eligible > WEIGHT_CMP_MAX_TENSORS:
        return f"tensor sample cap {WEIGHT_CMP_MAX_TENSORS} of {eligible} eligible"
    if picked < eligible:
        return f"sampled {picked} of {eligible} eligible tensors"
    return None


def _resolve_state(
    *,
    eligible: int,
    sampled: int,
    picked: int,
    cosines: int,
    incomplete_shards: bool,
    capped: bool,
    byte_capped: bool,
    prefix_only: bool,
    unsupported: int,
    undecodable: int,
    nonfinite: int,
) -> str:
    if incomplete_shards or capped or byte_capped or picked < eligible:
        return "partial"
    if prefix_only:
        return "partial"
    if unsupported or undecodable or nonfinite:
        return "partial"
    if cosines > 0 and sampled == picked and picked == eligible:
        return "complete"
    if cosines > 0 and sampled == picked:
        return "partial"
    if sampled == 0:
        return "not_checked"
    return "partial"


def _dedupe_reasons(reasons: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in reasons:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def not_applicable_weight_comparison(fmt: str) -> WeightComparison:
    return WeightComparison(
        state="not_applicable",
        reasons=[f"numeric weight comparison is GGUF-only (got {fmt})"],
    )