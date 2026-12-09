from __future__ import annotations

import mmap
import random
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from llm_dna.scan.dequant import (
    bytes_for_row_prefix,
    dequant_row,
    read_matrix_columns,
    read_matrix_rows,
    row_l2_norm,
)

if TYPE_CHECKING:
    from llm_dna.parsers.gguf_reader import GGUFFile, TensorInfo

_EMBED_NAMES = (
    "token_embd.weight",
    "model.embed_tokens.weight",
    "tok_embeddings.weight",
)
_OUTPUT_NAMES = (
    "output.weight",
    "lm_head.weight",
    "model.output.weight",
)

_SUPPORTED_TYPES = frozenset(
    {"Q4_0", "Q4_K", "Q6_K", "Q8_0", "F32", "F16", "BF16"}
)
_MAX_MATCHES = 64
_ROW_BUDGET_BYTES = 2 * 1024 * 1024

_STRIP_PREFIX_RE = re.compile(r"^[\u2581Ġ]")


def _norm_token(s: str) -> str:
    return _STRIP_PREFIX_RE.sub("", s).lower()


def _gguf_tokens(gf: GGUFFile) -> list[str] | None:
    for key in ("tokenizer.ggml.tokens", "tokenizer.tokens"):
        val = gf.metadata.get(key)
        if isinstance(val, list) and val and isinstance(val[0], str):
            return val
    return None


def _find_tensor(gf: GGUFFile, names: tuple[str, ...]) -> TensorInfo | None:
    by_name = {t.name: t for t in gf.tensors}
    for n in names:
        if n in by_name:
            return by_name[n]
    return None


def _hidden_side(a: int, b: int) -> tuple[str, int, int]:
    """Return layout tag, hidden dim, vocab/width dim."""
    if 64 <= a <= 65536 and b > a * 8:
        return "col_major", a, b
    if 64 <= b <= 65536 and a > b * 8:
        return "row_major", b, a
    if a <= b:
        return "row_major", b, a
    return "col_major", a, b


def match_token_ids(vocab: list[str], needles: list[str], max_k: int) -> list[tuple[int, str]]:
    norm_vocab = [_norm_token(t) for t in vocab]
    targets = {_norm_token(n): n for n in needles}
    hits: list[tuple[int, str]] = []
    for tid, nv in enumerate(norm_vocab):
        if nv in targets or any(t in nv or nv in _norm_token(t) for t in needles if len(t) >= 3):
            hits.append((tid, vocab[tid]))
        if len(hits) >= max_k:
            break
    return hits[:max_k]


def _l2_normalize(vec: list[float]) -> list[float] | None:
    n = row_l2_norm(vec)
    if n == 0:
        return None
    return [x / n for x in vec]


@dataclass
class TokenCentroidResult:
    centroid: list[float] | None
    matched_tokens: list[str]
    method: str = "vocab_embedding"
    hidden: int = 0
    tensor_name: str = ""


def build_token_centroid(
    gf: GGUFFile,
    mm: mmap.mmap,
    vocab_terms: list[str],
    *,
    max_matches: int = _MAX_MATCHES,
    seed: int = 0,
) -> TokenCentroidResult:
    """Build L2-normalized centroid from embedding rows for ``vocab_terms``.

    Resolves ``tokenizer.ggml.tokens``, finds ``token_embd.weight`` (or output),
    decodes up to ``max_matches`` token vectors (exact / prefix-stripped match).
    """
    empty = TokenCentroidResult(centroid=None, matched_tokens=[], method="missing_vocab")
    vocab = _gguf_tokens(gf)
    if not vocab:
        return empty

    embed = _find_tensor(gf, _EMBED_NAMES) or _find_tensor(gf, _OUTPUT_NAMES)
    if embed is None or len(embed.shape) != 2:
        return TokenCentroidResult(
            centroid=None, matched_tokens=[], method="missing_tensor", hidden=0
        )
    if embed.type_name.upper() not in _SUPPORTED_TYPES:
        return TokenCentroidResult(
            centroid=None,
            matched_tokens=[],
            method="unsupported_quant",
            tensor_name=embed.name,
        )

    layout, hidden, _width = _hidden_side(int(embed.shape[0]), int(embed.shape[1]))
    hits = match_token_ids(vocab, vocab_terms, max_matches)
    if not hits:
        return TokenCentroidResult(
            centroid=None,
            matched_tokens=[],
            method="no_token_match",
            hidden=hidden,
            tensor_name=embed.name,
        )

    ids = [tid for tid, _ in hits]
    rng = random.Random(seed)
    rng.shuffle(ids)

    vectors: dict[int, list[float]]
    if layout == "row_major":
        vectors = read_matrix_rows(gf, mm, embed, ids)
    else:
        vectors = read_matrix_columns(gf, mm, embed, ids)

    matched: list[str] = []
    accum: list[float] | None = None
    count = 0
    for tid, raw_tok in hits:
        vec = vectors.get(tid)
        if vec is None:
            continue
        if len(vec) != hidden:
            continue
        matched.append(raw_tok)
        if accum is None:
            accum = list(vec)
        else:
            for i in range(hidden):
                accum[i] += vec[i]
        count += 1
        if count >= max_matches:
            break

    if not accum or count == 0:
        return TokenCentroidResult(
            centroid=None,
            matched_tokens=[],
            method="decode_failed",
            hidden=hidden,
            tensor_name=embed.name,
        )
    avg = [x / count for x in accum]
    centroid = _l2_normalize(avg)
    return TokenCentroidResult(
        centroid=centroid,
        matched_tokens=matched,
        method="vocab_embedding",
        hidden=hidden,
        tensor_name=embed.name,
    )


def read_token_embedding(
    gf: GGUFFile,
    mm: mmap.mmap,
    token_id: int,
    tensor: TensorInfo | None = None,
) -> list[float] | None:
    """Decode a single token vector from an embedding tensor."""
    embed = tensor or _find_tensor(gf, _EMBED_NAMES) or _find_tensor(gf, _OUTPUT_NAMES)
    if embed is None or len(embed.shape) != 2:
        return None
    _layout, hidden, width = _hidden_side(int(embed.shape[0]), int(embed.shape[1]))
    if token_id < 0 or token_id >= width:
        return None
    per = bytes_for_row_prefix(embed.type_name, hidden)
    if per is None:
        return None
    # 向きは hidden 軸の選択にだけ効く。トークン 1 本は常に hidden 要素の連続領域で、
    # build_token_centroid が使う read_matrix_rows / read_matrix_columns と同じ token_id * per から読む。
    raw = gf.read_tensor_slice(mm, embed, token_id * per, per)
    if raw is None:
        return None
    vec = dequant_row(embed.type_name, raw, hidden)
    return vec