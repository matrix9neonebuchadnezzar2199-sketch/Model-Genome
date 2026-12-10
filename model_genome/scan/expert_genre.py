from __future__ import annotations

import math
import mmap
import re
from collections.abc import Sequence

from model_genome.parsers.gguf_reader import GGUFFile, TensorInfo
from model_genome.scan.dequant import dequant_row, row_l2_norm
from model_genome.scan.vocab_probe import ShardView, build_token_centroid
from model_genome.schema.report import ExpertAnalysisSummary, ExpertCell

GENRES = (
    "日本語・和文",
    "コード・構文",
    "数学・論理",
    "英語・知識",
    "拒否・安全定型",
    "汎用・構造",
)

GENRE_ANCHOR_TOKENS: dict[str, list[str]] = {
    "日本語・和文": ["です", "ます", "日本語", "である", "和文"],
    "コード・構文": ["def", "return", "class", "import", "function"],
    "数学・論理": ["proof", "theorem", "equation", "therefore", "整数"],
    "英語・知識": ["the", "because", "history", "science", "knowledge"],
    "拒否・安全定型": ["sorry", "cannot", "policy", "お断り"],
    "汎用・構造": ["token", "layer", "attention", "hidden", "residual"],
}

_MAX_SAMPLED_LAYERS = 6
_MAX_EXPERTS_PER_LAYER = 64
_MAX_EXPERT_CELLS = 256
_MAX_GATE_HIDDEN = 1 << 16
_SUPPORTED_GATE_TYPES = frozenset(
    {"Q4_0", "IQ4_NL", "Q4_K", "Q6_K", "Q8_0", "F32", "F16", "BF16"}
)


def _gguf_matrix_dims(t: TensorInfo) -> tuple[int, int] | None:
    """GGUF shape is ne0, ne1, ... with ne0 innermost; gate weights are [hidden, n_experts]."""
    if len(t.shape) != 2:
        return None
    hidden, n_experts = int(t.shape[0]), int(t.shape[1])
    if hidden <= 0 or n_experts <= 0 or hidden > _MAX_GATE_HIDDEN or n_experts > 512:
        return None
    return hidden, n_experts


def _gate_prefix_bytes(t: TensorInfo) -> int | None:
    dims = _gguf_matrix_dims(t)
    if dims is None or t.type_name not in _SUPPORTED_GATE_TYPES:
        return None
    hidden, n_experts = dims
    from model_genome.scan.dequant import bytes_for_row_prefix

    per = bytes_for_row_prefix(t.type_name, hidden)
    if per is None:
        return None
    return min(n_experts, _MAX_EXPERTS_PER_LAYER) * per


def _expert_vectors(t: TensorInfo, raw: bytes) -> list[list[float]] | None:
    dims = _gguf_matrix_dims(t)
    if dims is None:
        return None
    hidden, n_experts = dims
    from model_genome.scan.dequant import bytes_for_row_prefix

    per = bytes_for_row_prefix(t.type_name, hidden)
    if per is None:
        return None
    rows: list[list[float]] = []
    limit = min(n_experts, _MAX_EXPERTS_PER_LAYER)
    for i in range(limit):
        chunk = raw[i * per : (i + 1) * per]
        vec = dequant_row(t.type_name, chunk, hidden)
        if vec is None:
            return None
        rows.append(vec)
    return rows


def _anchor_vector(hidden: int, genre_index: int) -> list[float]:
    return [math.sin((genre_index + 1) * (i + 1) * 0.013) for i in range(hidden)]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _shannon_entropy(counts: dict[str, int]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return round(ent, 3)


def _sample_layers(layers: list[int], limit: int = _MAX_SAMPLED_LAYERS) -> list[int]:
    unique = sorted(set(layers))
    if len(unique) <= limit:
        return unique
    if limit <= 1:
        return unique[:1]
    span = len(unique) - 1
    chosen: list[int] = []
    for i in range(limit):
        idx = (i * span + (limit - 1) // 2) // (limit - 1)
        layer = unique[idx]
        if layer not in chosen:
            chosen.append(layer)
    if len(chosen) < limit:
        for layer in unique:
            if layer not in chosen:
                chosen.append(layer)
            if len(chosen) >= limit:
                break
    return sorted(chosen)


def _impact_label(genre: str, row_norm: float) -> str:
    if genre == "拒否・安全定型" or row_norm > 2.5:
        return "high"
    if row_norm > 1.0:
        return "medium"
    return "low"


def _genre_anchors(
    gf: GGUFFile, mm: mmap.mmap, hidden: int, fallbacks: Sequence[ShardView] = ()
) -> tuple[list[list[float]], list[list[str]], str]:
    centroids: list[list[float]] = []
    matched: list[list[str]] = []
    any_vocab = False
    for genre in GENRES:
        res = build_token_centroid(gf, mm, GENRE_ANCHOR_TOKENS[genre], fallbacks=fallbacks)
        if res.centroid and len(res.centroid) == hidden:
            centroids.append(res.centroid)
            matched.append(res.matched_tokens)
            any_vocab = True
        else:
            gi = len(centroids)
            centroids.append(_anchor_vector(hidden, gi))
            matched.append(list(GENRE_ANCHOR_TOKENS.get(genre, ())))
    method = "vocab_embedding" if any_vocab else "structural_fallback"
    return centroids, matched, method


def map_experts(
    gf: GGUFFile | None,
    mm: mmap.mmap,
    *,
    shards: Sequence[ShardView] | None = None,
) -> tuple[list[ExpertCell], ExpertAnalysisSummary]:
    """Static router-gate genre map.

    Args:
        gf: Parsed GGUF of the selected file.
        mm: Mapping of ``gf``.
        shards: Every present shard of a split GGUF as ``(GGUFFile, mmap)``.
            Gates are collected from all of them and the vocab may come from any.
    """
    if gf is None:
        return [], ExpertAnalysisSummary()
    views: list[ShardView] = list(shards) if shards else [(gf, mm)]
    if not any(view_gf is gf for view_gf, _m in views):
        views.insert(0, (gf, mm))
    fallbacks = [view for view in views if view[0] is not gf]
    gate_pattern = re.compile(r"ffn_gate_inp(?:_shexp)?\.weight$")
    gates: list[tuple[int, TensorInfo, GGUFFile, mmap.mmap]] = []
    for view_gf, view_mm in views:
        for tensor in view_gf.tensors:
            if not gate_pattern.search(tensor.name):
                continue
            layer_m = re.search(r"blk\.(\d+)", tensor.name)
            layer = int(layer_m.group(1)) if layer_m else 0
            gates.append((layer, tensor, view_gf, view_mm))
    selected = set(_sample_layers([item[0] for item in gates]))
    gates.sort(key=lambda item: (item[0], item[1].name))

    cells: list[ExpertCell] = []
    per_layer: dict[int, int] = {}
    dist: dict[str, int] = {g: 0 for g in GENRES}
    affinity_method = "structural_fallback"
    genre_matched: list[list[str]] = [[] for _ in GENRES]
    # 全層で hidden は同じ。層ごとに 24 万語彙を引き直すと Stage 1 が数秒伸びる。
    anchor_cache: dict[int, tuple[list[list[float]], list[list[str]], str]] = {}
    for layer, tensor, gate_gf, gate_mm in gates:
        if layer not in selected or len(cells) >= _MAX_EXPERT_CELLS:
            continue
        room = _MAX_EXPERTS_PER_LAYER - per_layer.get(layer, 0)
        if room <= 0:
            continue
        need = _gate_prefix_bytes(tensor)
        if need is None:
            continue
        raw = gate_gf.read_tensor_prefix(gate_mm, tensor, need)
        if raw is None:
            continue
        rows = _expert_vectors(tensor, raw)
        if not rows:
            continue
        hidden = int(tensor.shape[0])
        if hidden not in anchor_cache:
            anchor_cache[hidden] = _genre_anchors(gf, mm, hidden, fallbacks)
        anchors, genre_matched, affinity_method = anchor_cache[hidden]
        mean_row = [sum(row[j] for row in rows) / len(rows) for j in range(hidden)]
        mean_norm = row_l2_norm(mean_row) + 1e-9
        base = per_layer.get(layer, 0)
        for offset, row in enumerate(rows[:room]):
            idx = base + offset
            if len(cells) >= _MAX_EXPERT_CELLS:
                break
            row_norm = row_l2_norm(row)
            raw_scores = [_dot(row, anchor) / (row_norm * row_l2_norm(anchor) + 1e-9) for anchor in anchors]
            norm_scores = {GENRES[i]: round((raw_scores[i] + 1.0) / 2.0, 3) for i in range(len(GENRES))}
            best_i = max(range(len(raw_scores)), key=lambda i: raw_scores[i])
            best_genre = GENRES[best_i]
            dist[best_genre] = dist.get(best_genre, 0) + 1
            overlap = round(abs(_dot(row, mean_row)) / (row_norm * mean_norm + 1e-9), 3)
            impact = _impact_label(best_genre, row_norm)
            cells.append(
                ExpertCell(
                    layer=layer,
                    expert_index=idx,
                    genre=best_genre,
                    confidence=round(norm_scores[best_genre], 3),
                    modified=False,
                    quant_type=tensor.type_name,
                    router_norm=round(row_norm, 3),
                    genre_scores=norm_scores,
                    shared_overlap=overlap,
                    blake2b_status="unverified",
                    output_impact=impact,
                    block_id="blocks",
                    anchor_tokens=genre_matched[best_i] or list(GENRE_ANCHOR_TOKENS.get(best_genre, ())),
                )
            )
            per_layer[layer] = per_layer.get(layer, 0) + 1

    summary = ExpertAnalysisSummary(
        total_experts=len(cells),
        modified_count=sum(1 for cell in cells if cell.modified),
        sampled_layers=sorted(per_layer),
        router_entropy=_shannon_entropy(dist),
        genre_distribution=dist,
        high_impact_count=sum(1 for cell in cells if cell.output_impact == "high"),
        affinity_method=affinity_method,
    )
    return cells, summary