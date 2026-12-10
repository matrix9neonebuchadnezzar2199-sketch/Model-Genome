from __future__ import annotations

import json
import math
import mmap
import re
from collections.abc import Sequence
from pathlib import Path

from model_genome.parsers.gguf_reader import GGUFFile, TensorInfo
from model_genome.paths import references_dir
from model_genome.scan.dequant import (
    block_layout,
    bytes_for_row_prefix,
    dequant_row,
    projection_ratio,
    read_matrix_columns,
    read_strided_columns,
    row_l2_norm,
)
from model_genome.scan.vocab_probe import (
    ShardView,
    VocabSource,
    build_token_centroid,
    match_token_ids,
    read_token_embedding,
    resolve_vocab_source,
)
from model_genome.schema.report import PatchFindings

RESIDUAL_HINTS = re.compile(r"(attn_output|ssm_out|ffn_down|resid)", re.IGNORECASE)
HEAD_HINTS = re.compile(r"(output\.weight|token_embd|lm_head)", re.IGNORECASE)
_DIRECTION_1D = re.compile(r"^direction\.\d+$", re.IGNORECASE)
_MAX_SAMPLE_ROWS = 16
_SUPPORTED_PROBE_TYPES = frozenset(
    {"Q4_0", "IQ4_NL", "Q4_K", "Q6_K", "Q8_0", "F32", "F16", "BF16"}
)
# K-quant の列ブロックは 1 本あたり n_embd×256 要素の復号になる。Stage 1 を数秒に収めるため層を間引く。
_MAX_PROBED_TENSORS = 48
# F32/F16 はブロック 1 要素なので、列サンプルの幅をここで決める。
_FLOAT_COLUMN_GROUP = 32
# ランダム方向との |cos| の期待値 sqrt(2/(πd)) に対する比。これを下回ると拒否方向が潰れているとみなす。
_ABLIT_RATIO_OF_RANDOM = 0.25
# 低次元（d < 100 前後）では期待値×比が 0.02 を超える。旧固定閾値より緩くしない。
_ABLIT_ABS_CAP = 0.02
_ABLIT_MIN_LAYERS = 3.0


def expected_random_projection(hidden: int) -> float:
    """Mean ``|cos|`` between a fixed unit vector and a random direction in ``hidden`` dims."""
    return math.sqrt(2.0 / (math.pi * hidden))


def projection_floor(hidden: int | None) -> float:
    """Projection ratio below which a residual tensor counts as refusal-ablated.

    A fixed 0.02 sits above the random baseline once ``hidden`` exceeds ~1600
    (``sqrt(2/(π·2048)) ≈ 0.0176``), so every clean 2048-d model would be flagged.
    """
    if not hidden or hidden <= 0:
        return _ABLIT_ABS_CAP
    return min(_ABLIT_ABS_CAP, expected_random_projection(hidden) * _ABLIT_RATIO_OF_RANDOM)


def model_hidden_size(views: Sequence[ShardView]) -> int | None:
    """Residual width from ``<arch>.embedding_length``, else the embedding tensor's hidden side."""
    for view_gf, _mm in views:
        arch = str(view_gf.metadata.get("general.architecture") or "")
        width = view_gf.metadata.get(f"{arch}.embedding_length") if arch else None
        if isinstance(width, int) and not isinstance(width, bool) and width > 0:
            return width
    for view_gf, _mm in views:
        for tensor in view_gf.tensors:
            if tensor.name in ("token_embd.weight", "output.weight") and len(tensor.shape) == 2:
                return int(min(tensor.shape))
    return None


def _load_refusal_config() -> dict:
    cfg = references_dir() / "refusal_direction.json"
    if not cfg.is_file():
        return {}
    try:
        payload = json.loads(cfg.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}


def _legacy_refusal_vector(cfg: dict) -> list[float] | None:
    vec = cfg.get("direction")
    if isinstance(vec, list) and len(vec) > 8:
        try:
            return [float(x) for x in vec]
        except (TypeError, ValueError):
            return None
    return None


def _token_list(cfg: dict, key: str) -> list[str]:
    val = cfg.get(key)
    if isinstance(val, list):
        return [str(x) for x in val if isinstance(x, str)]
    return []


def _build_refusal_direction(
    gf: GGUFFile, mm: mmap.mmap, cfg: dict, fallbacks: Sequence[ShardView] = ()
) -> tuple[list[float] | None, str]:
    refusal = _token_list(cfg, "refusal_tokens")
    compliance = _token_list(cfg, "compliance_tokens")
    if refusal and compliance:
        r_cent = build_token_centroid(gf, mm, refusal, max_matches=32, fallbacks=fallbacks)
        c_cent = build_token_centroid(gf, mm, compliance, max_matches=32, fallbacks=fallbacks)
        if r_cent.centroid and c_cent.centroid and len(r_cent.centroid) == len(c_cent.centroid):
            hidden = len(r_cent.centroid)
            diff = [r_cent.centroid[i] - c_cent.centroid[i] for i in range(hidden)]
            n = row_l2_norm(diff)
            if n > 0:
                return [x / n for x in diff], "embedding_delta"
    legacy = _legacy_refusal_vector(cfg)
    if legacy:
        return legacy, "legacy_fixed"
    return None, "missing"


def _pick_direction_for_hidden(
    gf: GGUFFile,
    mm: mmap.mmap,
    hidden: int,
    cfg: dict,
    cached: tuple[list[float] | None, str],
    fallbacks: Sequence[ShardView] = (),
) -> list[float] | None:
    direction, source = cached
    if direction and len(direction) == hidden:
        return direction
    if source == "legacy_fixed" and direction is None:
        legacy = _legacy_refusal_vector(cfg)
        if legacy and len(legacy) == hidden:
            return legacy
    rebuilt, _ = _build_refusal_direction(gf, mm, cfg, fallbacks)
    if rebuilt and len(rebuilt) == hidden:
        return rebuilt
    legacy = _legacy_refusal_vector(cfg)
    if legacy and len(legacy) == hidden:
        return legacy
    return None


def _is_controlvector(gf: GGUFFile | None) -> bool:
    if gf is None:
        return False
    arch = str(gf.metadata.get("general.architecture") or "").lower()
    return arch == "controlvector"


def _controlvector_directions(gf: GGUFFile, mm: mmap.mmap) -> list[list[float]]:
    vecs: list[list[float]] = []
    for t in gf.tensors:
        if not _DIRECTION_1D.match(t.name) or t.type_name != "F32" or len(t.shape) != 1:
            continue
        n = t.shape[0]
        raw = gf.read_tensor_prefix(mm, t, n * 4)
        row = dequant_row("F32", raw or b"", n) if raw else None
        if row:
            vecs.append(row)
    return vecs


def _spread_row_indices(n_rows: int, limit: int = _MAX_SAMPLE_ROWS) -> list[int]:
    if n_rows <= 0:
        return []
    count = min(limit, n_rows)
    if count == 1:
        return [0]
    return [round(i * (n_rows - 1) / (count - 1)) for i in range(count)]


def _projection_axis(t: TensorInfo, hidden: int) -> str | None:
    """Which GGUF axis carries the residual (``hidden``) dimension of ``t``.

    ``ne1`` (``shape[1]``) is the output axis of every residual writer
    (``attn_output [n_head·d_head, n_embd]``, ``ffn_down[_exps] [n_ff, n_embd(, n_expert)]``).
    It is checked first so a square ``[n_embd, n_embd]`` matrix is probed on its output side.
    ``ne0`` is the contiguous axis; it only matches for 2-D tensors stored ``[n_embd, width]``.
    """
    if t.type_name.upper() not in _SUPPORTED_PROBE_TYPES or len(t.shape) not in (2, 3):
        return None
    ne0, ne1 = int(t.shape[0]), int(t.shape[1])
    if ne0 <= 0 or ne1 <= 0:
        return None
    if ne1 == hidden:
        return "ne1"
    if ne0 == hidden and len(t.shape) == 2:
        return "ne0"
    return None


def _output_axis_vectors(gf: GGUFFile, mm: mmap.mmap, t: TensorInfo) -> list[list[float]]:
    """One block-aligned group of ne0 indices from the middle, each read across all ``ne1`` rows."""
    layout = block_layout(t.type_name)
    if layout is None:
        return []
    ne0 = int(t.shape[0])
    if ne0 == 1:
        # 行が 1 要素なら ne1 方向のベクトルはテンソル先頭からの連続領域そのもの（ブロック詰めも連続）。
        ne1 = int(t.shape[1])
        per = bytes_for_row_prefix(t.type_name, ne1)
        raw = gf.read_tensor_slice(mm, t, 0, per) if per else None
        vec = dequant_row(t.type_name, raw, ne1) if raw is not None else None
        return [vec] if vec is not None else []
    block_elems = layout[0]
    width = block_elems if block_elems > 1 else min(ne0, _FLOAT_COLUMN_GROUP)
    if width > ne0:
        return []
    start = min(ne0 // 2, ne0 - width)
    start -= start % block_elems
    return read_strided_columns(gf, mm, t, start, width) or []


def _mean_projection(
    gf: GGUFFile,
    mm: mmap.mmap,
    t: TensorInfo,
    direction: list[float],
) -> float | None:
    """Mean ``|cos|`` between sampled residual-space vectors of ``t`` and ``direction``."""
    axis = _projection_axis(t, len(direction))
    if axis == "ne1":
        vectors = _output_axis_vectors(gf, mm, t)
    elif axis == "ne0":
        vectors = list(read_matrix_columns(gf, mm, t, _spread_row_indices(int(t.shape[1]))).values())
    else:
        return None
    if not vectors:
        return None
    ratios: list[float] = []
    for row in vectors:
        pr = projection_ratio(row, direction)
        if isinstance(pr, float):
            ratios.append(pr)
    if not ratios:
        return None
    return sum(ratios) / len(ratios)


def _ja_vocab_metrics(
    gf: GGUFFile, mm: mmap.mmap, cfg: dict, fallbacks: Sequence[ShardView] = ()
) -> tuple[float, float] | None:
    ja_terms = _token_list(cfg, "ja_probe_tokens")
    en_terms = _token_list(cfg, "en_probe_tokens")
    if not ja_terms or not en_terms:
        return None
    ja = build_token_centroid(gf, mm, ja_terms, max_matches=24, fallbacks=fallbacks)
    en = build_token_centroid(gf, mm, en_terms, max_matches=24, fallbacks=fallbacks)
    if not ja.matched_tokens or not en.matched_tokens:
        return None

    views: list[ShardView] = [(gf, mm), *[(g, m) for g, m in fallbacks if g is not gf]]
    head_view = next(
        (
            (view_gf, view_mm, t)
            for view_gf, view_mm in views
            for t in view_gf.tensors
            if HEAD_HINTS.search(t.name) and len(t.shape) == 2 and t.type_name.upper() in _SUPPORTED_PROBE_TYPES
        ),
        None,
    )
    if head_view is None:
        return None
    head_gf, head_mm, head = head_view

    source = resolve_vocab_source(gf, mm, fallbacks)
    if not isinstance(source, VocabSource):
        return None
    ja_ids = [tid for tid, _ in match_token_ids(source.vocab, ja_terms, 24, normalized=source.normalized)]
    en_ids = [tid for tid, _ in match_token_ids(source.vocab, en_terms, 24, normalized=source.normalized)]
    if not ja_ids or not en_ids:
        return None

    def _token_vector(tid: int) -> list[float] | None:
        # 語彙外の ID は read_token_embedding が範囲外として捨てる（隣のテンソル領域を読まない）。
        return read_token_embedding(head_gf, head_mm, tid, tensor=head)

    def _avg_norm(ids: list[int]) -> float:
        norms: list[float] = []
        for tid in ids[:12]:
            vec = _token_vector(tid)
            if vec:
                norms.append(row_l2_norm(vec))
        return sum(norms) / len(norms) if norms else 0.0

    def _zero_rate(ids: list[int]) -> float:
        zeros = 0
        total = 0
        for tid in ids[:12]:
            vec = _token_vector(tid)
            if not vec:
                continue
            total += 1
            if row_l2_norm(vec) < 1e-6:
                zeros += 1
        return zeros / total if total else 0.0

    ja_norm = _avg_norm(ja_ids)
    en_norm = _avg_norm(en_ids)
    if en_norm <= 0:
        return None
    ratio = ja_norm / en_norm
    suppress = _zero_rate(ja_ids)
    return ratio, suppress


def scan_patches(path: Path, mm: mmap.mmap, gf: GGUFFile | None) -> tuple[PatchFindings, list[float], list[str]]:
    finding, sparkline, _layer_scores, notes = scan_patches_by_layer(path, mm, gf)
    return finding, sparkline, notes


def _spread_pick(items: list, limit: int) -> list:
    """Evenly spaced subset so sampled tensors cover early, middle and late layers."""
    if len(items) <= limit:
        return items
    return [items[i] for i in _spread_row_indices(len(items), limit)]


def _layer_of(name: str) -> int:
    layer_m = re.search(r"blk\.(\d+)", name)
    return int(layer_m.group(1)) if layer_m else 0


def scan_patches_by_layer(
    path: Path,
    mm: mmap.mmap,
    gf: GGUFFile | None,
    *,
    shards: Sequence[ShardView] | None = None,
) -> tuple[PatchFindings, list[float], dict[int, float], list[str]]:
    """Static refusal-direction and LM-head probes.

    Args:
        path: Inspected file (kept for the public signature).
        mm: Mapping of ``gf``.
        gf: Parsed GGUF of the selected file, or ``None`` for non-GGUF.
        shards: Every present shard of a split GGUF as ``(GGUFFile, mmap)``,
            including the selected one. Residual tensors are probed across all
            of them and the vocab / embedding may come from any shard.

    Returns:
        ``(finding, sparkline, per-layer max projection, notes)``. The layer map
        is empty when nothing could be measured.
    """
    notes: list[str] = []
    sparkline: list[float] = []
    if gf is None:
        return PatchFindings.none_observed, sparkline, {}, notes

    if _is_controlvector(gf):
        dirs = _controlvector_directions(gf, mm)
        notes.append(f"controlvector: {len(dirs)} refusal-direction tensors detected")
        return PatchFindings.none_observed, sparkline, {}, notes

    views: list[ShardView] = list(shards) if shards else [(gf, mm)]
    if not any(view_gf is gf for view_gf, _m in views):
        views.insert(0, (gf, mm))
    fallbacks = [view for view in views if view[0] is not gf]

    cfg = _load_refusal_config()
    direction_pack = _build_refusal_direction(gf, mm, cfg, fallbacks)
    direction, dir_source = direction_pack
    if direction is None:
        notes.append("Gate C3: no local refusal direction dictionary")
    elif dir_source == "embedding_delta":
        notes.append("refusal direction from embedding delta (refusal vs compliance tokens)")
    elif dir_source == "legacy_fixed":
        notes.append("refusal direction: legacy fixed vector fallback")

    ablit_score = 0.0
    ja_hint = False
    layer_scores: dict[int, float] = {}
    probed = 0

    ja_metrics = _ja_vocab_metrics(gf, mm, cfg, fallbacks)
    if ja_metrics:
        norm_ratio, ja_zero = ja_metrics
        if norm_ratio < 0.55 or ja_zero > 0.35:
            ja_hint = True
            notes.append(
                f"ja_vocab_patch hint: ja/en norm ratio={norm_ratio:.3f} ja_zero_rate={ja_zero:.3f}"
            )

    for view_gf, view_mm in views:
        for t in view_gf.tensors:
            if HEAD_HINTS.search(t.name) and t.type_name == "Q8_0" and len(t.shape) == 2:
                _rows, cols = int(t.shape[0]), int(t.shape[1])
                sample = min(32, cols)
                per = bytes_for_row_prefix("Q8_0", sample)
                if per:
                    row_bytes = view_gf.read_tensor_prefix(view_mm, t, per) or b""
                    row = dequant_row("Q8_0", row_bytes, sample)
                    if row and row_l2_norm(row) < 1e-6:
                        ja_hint = True
                        notes.append(f"lm head row suppressed: {t.name}")

    residual = [
        (view_gf, view_mm, t) for view_gf, view_mm in views for t in view_gf.tensors if RESIDUAL_HINTS.search(t.name)
    ]
    if direction is None:
        tried: set[int] = set()
        for _view_gf, _view_mm, t in residual:
            if len(t.shape) < 2 or int(t.shape[1]) in tried:
                continue
            tried.add(int(t.shape[1]))
            direction = _pick_direction_for_hidden(gf, mm, int(t.shape[1]), cfg, direction_pack, fallbacks)
            if direction:
                break
    floor = projection_floor(len(direction) if direction else None)
    measurable = (
        [item for item in residual if _projection_axis(item[2], len(direction))] if direction else []
    )
    sampled = _spread_pick(measurable, _MAX_PROBED_TENSORS)
    for view_gf, view_mm, t in sampled:
        pr = _mean_projection(view_gf, view_mm, t, direction or [])
        if isinstance(pr, float):
            probed += 1
            layer_i = _layer_of(t.name)
            layer_scores[layer_i] = max(layer_scores.get(layer_i, 0.0), pr)
            if pr < floor:
                ablit_score += 1.0
    if probed == 0 and residual:
        notes.append("residual tensors present but refusal projection not measurable on sampled rows")
    elif probed:
        notes.append(
            f"refusal projection measured on {probed}/{len(residual)} residual tensors "
            f"(d={len(direction or [])}, floor={floor:.4f}, random baseline="
            f"{expected_random_projection(len(direction or [1])):.4f})"
        )
    for layer in sorted(layer_scores.keys())[:48]:
        sparkline.append(layer_scores[layer])
    finding = PatchFindings.none_observed
    if ablit_score >= _ABLIT_MIN_LAYERS:
        finding = PatchFindings.abliteration_signature
        notes.append(f"low refusal projection layers counted: {int(ablit_score)}")
    elif ja_hint:
        finding = PatchFindings.ja_vocab_patch
    return finding, sparkline, layer_scores, notes