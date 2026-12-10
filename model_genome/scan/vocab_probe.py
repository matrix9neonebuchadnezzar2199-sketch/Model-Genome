from __future__ import annotations

import mmap
import random
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from model_genome.scan.dequant import (
    bytes_for_row_prefix,
    dequant_row,
    read_matrix_columns,
    read_matrix_rows,
    row_l2_norm,
)

if TYPE_CHECKING:
    from model_genome.parsers.gguf_reader import GGUFFile, TensorInfo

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
    {"Q4_0", "IQ4_NL", "Q4_K", "Q6_K", "Q8_0", "F32", "F16", "BF16"}
)
_MAX_MATCHES = 64
_ROW_BUDGET_BYTES = 2 * 1024 * 1024
# 1〜2 文字の断片は sorry / cannot 等の部分文字列になりやすく、無関係なトークンを大量に拾う。
_MIN_PARTIAL_LEN = 3

_STRIP_CHARS = "\u2581Ġ \t\r\n"

# (GGUFFile, mmap) の組。マルチシャードで語彙・埋め込みを別シャードから借りるときに使う。
ShardView = tuple["GGUFFile", mmap.mmap]


def _gpt2_byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2 ``bytes_to_unicode``: printable stand-in char -> raw byte."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    printable += list(range(ord("®"), ord("ÿ") + 1))
    chars = list(printable)
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(code): byte for byte, code in zip(printable, chars, strict=True)}


_BYTE_DECODER = _gpt2_byte_decoder()


def _decode_byte_level(token: str) -> str:
    """Decode a byte-level BPE token (Qwen / Llama-3 ``gpt2`` vocab) to text.

    Japanese tokens are stored as byte stand-ins (``ãģĻ`` 等) and never match
    readable anchors without this step. Partial UTF-8 sequences keep the raw form.
    """
    try:
        raw = bytes(_BYTE_DECODER[ch] for ch in token)
    except KeyError:
        return token
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return token


def _norm_token(s: str, *, byte_level: bool = False) -> str:
    text = _decode_byte_level(s) if byte_level else s
    return text.strip(_STRIP_CHARS).lower()


def _gguf_tokens(gf: GGUFFile) -> list[str] | None:
    for key in ("tokenizer.ggml.tokens", "tokenizer.tokens"):
        val = gf.metadata.get(key)
        if isinstance(val, list) and val and isinstance(val[0], str):
            return val
    return None


def _is_byte_level(gf: GGUFFile) -> bool:
    return str(gf.metadata.get("tokenizer.ggml.model") or "").lower() == "gpt2"


# 24 万語彙の正規化は 1 回 0.2 秒以上かかる。ジャンル 6 本・拒否/承諾・日英で毎回やり直さない。
_NORMALIZED_CACHE: weakref.WeakKeyDictionary[GGUFFile, list[str]] = weakref.WeakKeyDictionary()


def normalized_vocab(gf: GGUFFile) -> list[str] | None:
    """Return the normalized vocabulary of ``gf`` (cached per GGUFFile)."""
    cached = _NORMALIZED_CACHE.get(gf)
    if cached is not None:
        return cached
    vocab = _gguf_tokens(gf)
    if not vocab:
        return None
    byte_level = _is_byte_level(gf)
    normalized = [_norm_token(t, byte_level=byte_level) for t in vocab]
    _NORMALIZED_CACHE[gf] = normalized
    return normalized


def _find_tensor(gf: GGUFFile, names: tuple[str, ...]) -> TensorInfo | None:
    by_name = {t.name: t for t in gf.tensors}
    for n in names:
        if n in by_name:
            return by_name[n]
    return None


def _find_embedding_tensor(gf: GGUFFile) -> TensorInfo | None:
    """First 2-D embedding / LM-head tensor whose quant type we can decode.

    ``token_embd`` が未対応量子化でも、同じ語彙軸を持つ ``output.weight`` で代用できる。
    """
    by_name = {t.name: t for t in gf.tensors}
    for name in _EMBED_NAMES + _OUTPUT_NAMES:
        tensor = by_name.get(name)
        if tensor is not None and len(tensor.shape) == 2 and tensor.type_name.upper() in _SUPPORTED_TYPES:
            return tensor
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


def match_token_ids(
    vocab: list[str],
    needles: list[str],
    max_k: int,
    *,
    normalized: list[str] | None = None,
) -> list[tuple[int, str]]:
    """Match vocabulary entries to ``needles``: exact first, then safe substrings.

    Args:
        vocab: Raw vocabulary (returned token strings come from here).
        needles: Anchor words.
        max_k: Maximum hits.
        normalized: Pre-normalized vocabulary aligned with ``vocab``.

    Returns:
        ``(token_id, raw_token)`` pairs. Tokens that normalize to ``""`` never match.
    """
    norm_vocab = normalized if normalized is not None else [_norm_token(t) for t in vocab]
    targets = {nt for nt in (_norm_token(n) for n in needles) if nt}
    if not targets or max_k <= 0:
        return []
    hits: list[tuple[int, str]] = []
    taken: set[int] = set()
    for tid, nv in enumerate(norm_vocab):
        if nv and nv in targets:
            hits.append((tid, vocab[tid]))
            taken.add(tid)
            if len(hits) >= max_k:
                return hits
    long_targets = [nt for nt in targets if len(nt) >= _MIN_PARTIAL_LEN]
    if not long_targets:
        return hits
    for tid, nv in enumerate(norm_vocab):
        if tid in taken or len(nv) < _MIN_PARTIAL_LEN:
            continue
        if any(nt in nv or nv in nt for nt in long_targets):
            hits.append((tid, vocab[tid]))
            if len(hits) >= max_k:
                break
    return hits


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


@dataclass
class VocabSource:
    """Vocabulary and the decodable embedding it indexes, possibly from different shards."""

    vocab: list[str]
    normalized: list[str]
    embed_gf: GGUFFile
    embed_mm: mmap.mmap
    embed: TensorInfo
    byte_level: bool = False

    def display(self, token_id: int) -> str:
        """Readable form of a token for the UI (byte-level BPE is decoded, ``Ġ`` 等は落とす)."""
        raw = self.vocab[token_id]
        if not self.byte_level:
            return raw
        return _decode_byte_level(raw).strip() or raw


def resolve_vocab_source(
    gf: GGUFFile, mm: mmap.mmap, fallbacks: Sequence[ShardView] = ()
) -> VocabSource | TokenCentroidResult:
    """Find the tokenizer vocab and a decodable embedding across ``gf`` and its shards.

    Returns:
        A ``VocabSource``, or a ``TokenCentroidResult`` carrying the failure method.
    """
    views: list[ShardView] = [(gf, mm), *[(g, m) for g, m in fallbacks if g is not gf]]
    vocab_gf = next((g for g, _m in views if _gguf_tokens(g)), None)
    if vocab_gf is None:
        return TokenCentroidResult(centroid=None, matched_tokens=[], method="missing_vocab")
    vocab = _gguf_tokens(vocab_gf) or []
    normalized = normalized_vocab(vocab_gf) or []
    byte_level = _is_byte_level(vocab_gf)
    for view_gf, view_mm in views:
        embed = _find_embedding_tensor(view_gf)
        if embed is not None:
            return VocabSource(vocab, normalized, view_gf, view_mm, embed, byte_level)
    for view_gf, _view_mm in views:
        present = _find_tensor(view_gf, _EMBED_NAMES + _OUTPUT_NAMES)
        if present is not None and len(present.shape) == 2:
            return TokenCentroidResult(
                centroid=None, matched_tokens=[], method="unsupported_quant", tensor_name=present.name
            )
    return TokenCentroidResult(centroid=None, matched_tokens=[], method="missing_tensor", hidden=0)


def build_token_centroid(
    gf: GGUFFile,
    mm: mmap.mmap,
    vocab_terms: list[str],
    *,
    max_matches: int = _MAX_MATCHES,
    seed: int = 0,
    fallbacks: Sequence[ShardView] = (),
) -> TokenCentroidResult:
    """Build L2-normalized centroid from embedding rows for ``vocab_terms``.

    Resolves ``tokenizer.ggml.tokens``, picks the first decodable embedding /
    LM-head tensor, and decodes up to ``max_matches`` token vectors. When ``gf``
    is one shard of a split GGUF, ``fallbacks`` lets the vocab or embedding come
    from a sibling shard.
    """
    source = resolve_vocab_source(gf, mm, fallbacks)
    if isinstance(source, TokenCentroidResult):
        return source
    embed = source.embed
    layout, hidden, _width = _hidden_side(int(embed.shape[0]), int(embed.shape[1]))
    hits = match_token_ids(source.vocab, vocab_terms, max_matches, normalized=source.normalized)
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
        vectors = read_matrix_rows(source.embed_gf, source.embed_mm, embed, ids)
    else:
        vectors = read_matrix_columns(source.embed_gf, source.embed_mm, embed, ids)

    matched: list[str] = []
    accum: list[float] | None = None
    count = 0
    for tid, _raw_tok in hits:
        vec = vectors.get(tid)
        if vec is None:
            continue
        if len(vec) != hidden:
            continue
        matched.append(source.display(tid))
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
    embed = tensor or _find_embedding_tensor(gf)
    if embed is None or len(embed.shape) != 2:
        return None
    layout, hidden, width = _hidden_side(int(embed.shape[0]), int(embed.shape[1]))
    if token_id < 0 or token_id >= width:
        return None
    if layout == "row_major":
        # 語彙軸が ne0 のときトークン 1 本は行をまたぐストライド配置。連続読みすると別トークンが混ざる。
        return read_matrix_rows(gf, mm, embed, [token_id]).get(token_id)
    per = bytes_for_row_prefix(embed.type_name, hidden)
    if per is None:
        return None
    raw = gf.read_tensor_slice(mm, embed, token_id * per, per)
    if raw is None:
        return None
    return dequant_row(embed.type_name, raw, hidden)
