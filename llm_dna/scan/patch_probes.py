from __future__ import annotations

import json
import mmap
import re
from pathlib import Path

from llm_dna.parsers.gguf_reader import GGUFFile, TensorInfo
from llm_dna.paths import references_dir
from llm_dna.scan.dequant import (
    bytes_for_row_prefix,
    dequant_row,
    projection_ratio,
    read_matrix_rows,
    row_l2_norm,
)
from llm_dna.scan.vocab_probe import build_token_centroid, match_token_ids
from llm_dna.schema.report import PatchFindings

RESIDUAL_HINTS = re.compile(r"(attn_output|ssm_out|ffn_down|resid)", re.I)
HEAD_HINTS = re.compile(r"(output\.weight|token_embd|lm_head)", re.I)
_DIRECTION_1D = re.compile(r"^direction\.\d+$", re.I)
_MAX_SAMPLE_ROWS = 16
_SUPPORTED_PROBE_TYPES = frozenset(
    {"Q4_0", "Q4_K", "Q6_K", "Q8_0", "F32", "F16", "BF16"}
)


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
    gf: GGUFFile, mm: mmap.mmap, cfg: dict
) -> tuple[list[float] | None, str]:
    refusal = _token_list(cfg, "refusal_tokens")
    compliance = _token_list(cfg, "compliance_tokens")
    if refusal and compliance:
        r_cent = build_token_centroid(gf, mm, refusal, max_matches=32)
        c_cent = build_token_centroid(gf, mm, compliance, max_matches=32)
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
    gf: GGUFFile, mm: mmap.mmap, hidden: int, cfg: dict, cached: tuple[list[float] | None, str]
) -> list[float] | None:
    direction, source = cached
    if direction and len(direction) == hidden:
        return direction
    if source == "legacy_fixed" and direction is None:
        legacy = _legacy_refusal_vector(cfg)
        if legacy and len(legacy) == hidden:
            return legacy
    rebuilt, _ = _build_refusal_direction(gf, mm, cfg)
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
    return [int(round(i * (n_rows - 1) / (count - 1))) for i in range(count)]


def _mean_projection_rows(
    gf: GGUFFile,
    mm: mmap.mmap,
    t: TensorInfo,
    direction: list[float],
) -> float | None:
    if len(t.shape) != 2 or t.type_name.upper() not in _SUPPORTED_PROBE_TYPES:
        return None
    n_rows, n_cols = int(t.shape[0]), int(t.shape[1])
    if n_cols != len(direction) or n_rows <= 0:
        return None
    indices = _spread_row_indices(n_rows)
    decoded = read_matrix_rows(gf, mm, t, indices)
    if not decoded:
        return None
    ratios: list[float] = []
    for row in decoded.values():
        pr = projection_ratio(row, direction)
        if isinstance(pr, float):
            ratios.append(pr)
    if not ratios:
        return None
    return sum(ratios) / len(ratios)


def _ja_vocab_metrics(
    gf: GGUFFile, mm: mmap.mmap, cfg: dict
) -> tuple[float, float] | None:
    ja_terms = _token_list(cfg, "ja_probe_tokens")
    en_terms = _token_list(cfg, "en_probe_tokens")
    if not ja_terms or not en_terms:
        return None
    ja = build_token_centroid(gf, mm, ja_terms, max_matches=24)
    en = build_token_centroid(gf, mm, en_terms, max_matches=24)
    if not ja.matched_tokens or not en.matched_tokens:
        return None

    head = None
    for t in gf.tensors:
        if HEAD_HINTS.search(t.name) and len(t.shape) == 2:
            head = t
            break
    if head is None:
        return None

    from llm_dna.scan.vocab_probe import _gguf_tokens

    vocab = _gguf_tokens(gf)
    if not vocab:
        return None
    ja_ids = [tid for tid, _ in match_token_ids(vocab, ja_terms, 24)]
    en_ids = [tid for tid, _ in match_token_ids(vocab, en_terms, 24)]
    if not ja_ids or not en_ids:
        return None

    n_rows, n_cols = int(head.shape[0]), int(head.shape[1])
    hidden = n_cols if n_rows > n_cols * 4 else n_rows
    width = n_rows if hidden == n_cols else n_cols
    per = bytes_for_row_prefix(head.type_name, hidden)
    if per is None:
        return None

    def _avg_norm(ids: list[int]) -> float:
        norms: list[float] = []
        layout_row = n_cols == hidden
        for tid in ids[:12]:
            offset = tid * per if not layout_row else tid * per
            raw = gf.read_tensor_slice(mm, head, offset, per)
            if raw is None:
                continue
            vec = dequant_row(head.type_name, raw, hidden)
            if vec:
                norms.append(row_l2_norm(vec))
        return sum(norms) / len(norms) if norms else 0.0

    def _zero_rate(ids: list[int]) -> float:
        zeros = 0
        total = 0
        layout_row = n_cols == hidden
        for tid in ids[:12]:
            offset = tid * per if not layout_row else tid * per
            raw = gf.read_tensor_slice(mm, head, offset, per)
            if raw is None:
                continue
            vec = dequant_row(head.type_name, raw, hidden)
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


def scan_patches_by_layer(
    path: Path, mm: mmap.mmap, gf: GGUFFile | None
) -> tuple[PatchFindings, list[float], dict[int, float], list[str]]:
    notes: list[str] = []
    sparkline: list[float] = []
    if gf is None:
        return PatchFindings.none_observed, sparkline, {}, notes

    if _is_controlvector(gf):
        dirs = _controlvector_directions(gf, mm)
        notes.append(f"controlvector: {len(dirs)} refusal-direction tensors detected")
        return PatchFindings.none_observed, sparkline, {}, notes

    cfg = _load_refusal_config()
    direction_pack = _build_refusal_direction(gf, mm, cfg)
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

    ja_metrics = _ja_vocab_metrics(gf, mm, cfg)
    if ja_metrics:
        norm_ratio, ja_zero = ja_metrics
        if norm_ratio < 0.55 or ja_zero > 0.35:
            ja_hint = True
            notes.append(
                f"ja_vocab_patch hint: ja/en norm ratio={norm_ratio:.3f} ja_zero_rate={ja_zero:.3f}"
            )

    for t in gf.tensors:
        if HEAD_HINTS.search(t.name) and t.type_name == "Q8_0" and len(t.shape) == 2:
            _rows, cols = int(t.shape[0]), int(t.shape[1])
            sample = min(32, cols)
            per = bytes_for_row_prefix("Q8_0", sample)
            if per:
                row_bytes = gf.read_tensor_prefix(mm, t, per) or b""
                row = dequant_row("Q8_0", row_bytes, sample)
                if row and row_l2_norm(row) < 1e-6:
                    ja_hint = True
                    notes.append(f"lm head row suppressed: {t.name}")

    for t in gf.tensors:
        if not RESIDUAL_HINTS.search(t.name):
            continue
        if direction is None and len(t.shape) == 2:
            sample_hidden = int(t.shape[1])
            direction = _pick_direction_for_hidden(gf, mm, sample_hidden, cfg, direction_pack)
        if not direction:
            continue
        pr = _mean_projection_rows(gf, mm, t, direction)
        if isinstance(pr, float):
            probed += 1
            layer_m = re.search(r"blk\.(\d+)", t.name)
            layer_i = int(layer_m.group(1)) if layer_m else 0
            layer_scores[layer_i] = max(layer_scores.get(layer_i, 0.0), pr)
            if pr < 0.02:
                ablit_score += 1.0
    if probed == 0 and any(RESIDUAL_HINTS.search(t.name) for t in gf.tensors):
        notes.append("residual tensors present but refusal projection not measurable on sampled rows")
    for layer in sorted(layer_scores.keys())[:48]:
        sparkline.append(layer_scores[layer])
    finding = PatchFindings.none_observed
    if ablit_score >= 3.0:
        finding = PatchFindings.abliteration_signature
        notes.append(f"low refusal projection layers counted: {int(ablit_score)}")
    elif ja_hint:
        finding = PatchFindings.ja_vocab_patch
    return finding, sparkline, layer_scores, notes