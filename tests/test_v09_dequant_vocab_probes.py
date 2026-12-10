"""v0.9.0 regression: Q4_0/Q4_K/Q6_K dequant, tensor slices, vocab probes."""
from __future__ import annotations

import mmap
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.scan.dequant import dequant_q4_0, dequant_q4_k, dequant_q6_k, dequant_row
from model_genome.scan.expert_genre import GENRES, map_experts
from model_genome.scan.patch_probes import scan_patches_by_layer
from model_genome.scan.vocab_probe import build_token_centroid, read_token_embedding
from model_genome.schema.report import PatchFindings
from tests.fixtures.gguf_builder import write_gguf, write_minimal_gguf

_GGML_F32 = 0
_GGML_Q4_1 = 3


def q4_0_reference_block() -> tuple[bytes, list[float]]:
    """ggml block_q4_0（先頭 fp16 d=0.5、続く qs[16]）。qs[j] は下位 j・上位 15-j。

    dequantize_row_q4_0 どおり y[j]=(j-8)*0.5、y[j+16]=(7-j)*0.5 になる。
    """
    qs = bytes(j | ((15 - j) << 4) for j in range(16))
    raw = struct.pack("<e", 0.5) + qs
    expected = [(j - 8) * 0.5 for j in range(16)] + [(7 - j) * 0.5 for j in range(16)]
    return raw, expected


def q4_k_reference_block() -> tuple[bytes, list[float]]:
    """1 スーパーブロック。d=1, dmin=0, scale=1, ニブル 1/2 → 1.0 が 32 個、2.0 が 32 個の繰り返し。"""
    scales = bytes([1]) * 12
    qs = bytes([0x21]) * 128
    raw = struct.pack("<e", 1.0) + struct.pack("<e", 0.0) + scales + qs
    pattern = [1.0] * 32 + [2.0] * 32
    return raw, pattern * 4


def q6_k_reference_block() -> tuple[bytes, list[float]]:
    """ql[0]=0x21 だけ非ゼロ。下位ニブルは y[0]=-31、上位ニブルは y[64]=-30。残りはスケール 1 × (0-32)。

    ggml の dequantize_row_q6_K と同じ配置（l ごとに y[l], y[l+32], y[l+64], y[l+96]）。
    """
    ql = bytearray(128)
    ql[0] = 0x21
    raw = bytes(ql) + bytes(64) + bytes([1]) * 16 + struct.pack("<e", 1.0)
    expected = [-32.0] * 256
    expected[0] = -31.0
    expected[64] = -30.0
    return raw, expected


def q6_k_signed_scale_block() -> tuple[bytes, list[float]]:
    """スケール -2（int8 の 0xFE）。全量子化値 0-32 → 全 256 値が 64.0 になる。"""
    raw = bytes(128) + bytes(64) + bytes([0xFE]) * 16 + struct.pack("<e", 1.0)
    return raw, [64.0] * 256


def _f32_columns(columns: list[list[float]]) -> bytes:
    return b"".join(struct.pack(f"<{len(col)}f", *col) for col in columns)


def _one_hot(width: int, index: int, value: float = 1.0) -> list[float]:
    row = [0.0] * width
    row[index] = value
    return row


def write_vocab_moe_gguf(path: Path) -> None:
    """6 ジャンル各 1 トークンの埋め込みと、コード方向に揃えたゲート 1 本。"""
    hidden = 32
    tokens = ["です", "def", "proof", "the", "sorry", "token"]
    columns = [_one_hot(hidden, i) for i in range(len(tokens))]
    gate = _one_hot(hidden, 1)
    write_gguf(
        path,
        metadata={
            "general.architecture": "test",
            "tokenizer.ggml.tokens": tokens,
        },
        tensors=[
            ("token_embd.weight", [hidden, len(tokens)], _GGML_F32, _f32_columns(columns)),
            ("blk.0.ffn_gate_inp.weight", [hidden, 1], _GGML_F32, _f32_columns([gate])),
        ],
    )


def write_gate_only_gguf(path: Path) -> None:
    hidden = 32
    gate = _one_hot(hidden, 0)
    write_gguf(
        path,
        metadata={"general.architecture": "test"},
        tensors=[("blk.0.ffn_gate_inp.weight", [hidden, 1], _GGML_F32, _f32_columns([gate]))],
    )


def write_prefix_embed_gguf(path: Path) -> None:
    """先頭 ▁ を剥がすと sorry に一致する埋め込み。"""
    hidden = 32
    tokens = ["▁sorry", "the"]
    columns = [_one_hot(hidden, 0), _one_hot(hidden, 3)]
    write_gguf(
        path,
        metadata={
            "general.architecture": "test",
            "tokenizer.ggml.tokens": tokens,
        },
        tensors=[("token_embd.weight", [hidden, len(tokens)], _GGML_F32, _f32_columns(columns))],
    )


def write_unsupported_embed_gguf(path: Path) -> None:
    """Q4_1 は語彙セントロイドの対応量子化に含めない。"""
    hidden = 32
    payload = bytes(20)  # Q4_1 block is 20 bytes / 32 elems
    write_gguf(
        path,
        metadata={
            "general.architecture": "test",
            "tokenizer.ggml.tokens": ["sorry"],
        },
        tensors=[("token_embd.weight", [hidden, 1], _GGML_Q4_1, payload)],
    )


def write_refusal_gguf(path: Path) -> None:
    """hidden=64。拒否語は +e0、承諾語は -e0。残差 1 行は拒否方向そのもの。"""
    hidden = 64
    tokens = ["sorry", "cannot", "yes", "sure"]
    plus = _one_hot(hidden, 0, 1.0)
    minus = _one_hot(hidden, 0, -1.0)
    columns = [plus, plus, minus, minus]
    write_gguf(
        path,
        metadata={
            "general.architecture": "test",
            "tokenizer.ggml.tokens": tokens,
        },
        tensors=[
            ("token_embd.weight", [hidden, len(tokens)], _GGML_F32, _f32_columns(columns)),
            ("blk.0.attn_output.weight", [1, hidden], _GGML_F32, _f32_columns([plus])),
        ],
    )


def write_ja_suppressed_gguf(path: Path) -> None:
    """日本語トークン列だけゼロ、英語列は 1。shape [8, 4] は列デコードと語彙比が同じストライドになる。"""
    hidden = 8
    tokens = ["です", "ます", "the", "because"]
    zeros = [0.0] * hidden
    ones = [1.0] * hidden
    columns = [zeros, zeros, ones, ones]
    write_gguf(
        path,
        metadata={
            "general.architecture": "test",
            "tokenizer.ggml.tokens": tokens,
        },
        tensors=[("output.weight", [hidden, len(tokens)], _GGML_F32, _f32_columns(columns))],
    )


@contextmanager
def mapped(path: Path) -> Iterator[mmap.mmap]:
    with path.open("rb") as handle:
        view = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            yield view
        finally:
            view.close()


def test_dequant_q4_0_known_nibbles() -> None:
    raw, expected = q4_0_reference_block()
    assert dequant_q4_0(raw, 32) == expected
    assert dequant_row("q4_0", raw, 32) == expected
    assert dequant_q4_0(raw, 31) is None
    assert dequant_q4_0(raw[:10], 32) is None


def test_dequant_q4_k_known_superblock() -> None:
    raw, expected = q4_k_reference_block()
    assert len(raw) == 144
    got = dequant_q4_k(raw, 256)
    assert got == expected
    assert dequant_row("Q4_K", raw, 256) == expected
    assert dequant_q4_k(raw, 255) is None
    assert dequant_q4_k(raw[:100], 256) is None


def test_dequant_q6_k_known_superblock() -> None:
    raw, expected = q6_k_reference_block()
    assert len(raw) == 210
    got = dequant_q6_k(raw, 256)
    assert got == expected
    assert got is not None
    assert got[0] == -31.0
    assert got[1] == -32.0
    assert got[2] == -32.0
    assert got[64] == -30.0
    assert dequant_row("Q6_K", raw, 256) == expected
    signed_raw, signed_expected = q6_k_signed_scale_block()
    assert dequant_q6_k(signed_raw, 256) == signed_expected
    assert dequant_q6_k(raw, 128) is None
    assert dequant_q6_k(raw[:-1], 256) is None
    assert dequant_row("NO_SUCH", raw, 256) is None


def test_read_tensor_slice_bounds(tmp_path: Path) -> None:
    path = tmp_path / "slice.gguf"
    write_minimal_gguf(path, n_elems=32)
    gf = GGUFFile(path)
    tensor = gf.tensors[0]
    span = tensor.expected_bytes()
    assert span == 34
    with mapped(path) as view:
        whole = gf.read_tensor_slice(view, tensor, 0, span or 0)
        assert whole is not None
        assert len(whole) == span
        mid = gf.read_tensor_slice(view, tensor, 10, 4)
        assert mid == whole[10:14]
        assert gf.read_tensor_slice(view, tensor, 0, 0) == b""
        assert gf.read_tensor_slice(view, tensor, span or 0, 0) == b""
        assert gf.read_tensor_slice(view, tensor, -1, 4) is None
        assert gf.read_tensor_slice(view, tensor, 0, -1) is None
        assert gf.read_tensor_slice(view, tensor, (span or 0) + 1, 0) is None
        assert gf.read_tensor_slice(view, tensor, 30, 10) is None
        assert gf.read_tensor_slice(view, tensor, span or 0, 1) is None

    truncated = tmp_path / "truncated.gguf"
    blob = path.read_bytes()
    truncated.write_bytes(blob[:-10])
    broken = GGUFFile(truncated)
    with mapped(truncated) as view:
        assert broken.read_tensor_slice(view, broken.tensors[0], 0, 4) is None


def test_vocab_centroid_strips_prefix_and_normalizes(tmp_path: Path) -> None:
    path = tmp_path / "vocab.gguf"
    write_prefix_embed_gguf(path)
    gf = GGUFFile(path)
    with mapped(path) as view:
        found = build_token_centroid(gf, view, ["sorry"])
        missing = build_token_centroid(gf, view, ["not-in-vocab-zzz"])
        row = read_token_embedding(gf, view, 0)
        assert read_token_embedding(gf, view, 99) is None
    assert found.method == "vocab_embedding"
    assert found.matched_tokens == ["▁sorry"]
    assert found.centroid is not None
    assert found.centroid[0] == pytest.approx(1.0)
    assert found.hidden == 32
    assert found.tensor_name == "token_embd.weight"
    assert missing.method == "no_token_match"
    assert missing.centroid is None
    assert row is not None
    assert row[0] == pytest.approx(1.0)


def test_vocab_centroid_missing_tokenizer_and_unsupported_quant(tmp_path: Path) -> None:
    bare = tmp_path / "bare.gguf"
    write_minimal_gguf(bare)
    gf = GGUFFile(bare)
    with mapped(bare) as view:
        missing = build_token_centroid(gf, view, ["the"])
    assert missing.method == "missing_vocab"
    assert missing.centroid is None

    odd = tmp_path / "q4_1.gguf"
    write_unsupported_embed_gguf(odd)
    odd_gf = GGUFFile(odd)
    with mapped(odd) as view:
        unsupported = build_token_centroid(odd_gf, view, ["sorry"])
    assert unsupported.method == "unsupported_quant"
    assert unsupported.centroid is None


def test_moe_genre_from_embedding_centroid(tmp_path: Path) -> None:
    path = tmp_path / "moe.gguf"
    write_vocab_moe_gguf(path)
    gf = GGUFFile(path)
    with mapped(path) as view:
        cells, summary = map_experts(gf, view)
    assert summary.affinity_method == "vocab_embedding"
    assert summary.total_experts == 1
    assert len(cells) == 1
    assert cells[0].genre == "コード・構文"
    assert set(cells[0].genre_scores) == set(GENRES)
    assert "def" in cells[0].anchor_tokens
    assert cells[0].genre_scores["コード・構文"] == pytest.approx(1.0)


def test_moe_structural_fallback_without_vocab(tmp_path: Path) -> None:
    path = tmp_path / "gate.gguf"
    write_gate_only_gguf(path)
    gf = GGUFFile(path)
    with mapped(path) as view:
        cells, summary = map_experts(gf, view)
    assert summary.affinity_method == "structural_fallback"
    assert len(cells) == 1
    assert len(cells[0].genre_scores) == 6


def test_refusal_projection_uses_embedding_delta_at_hidden_64(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "refusal.gguf"
    write_refusal_gguf(path)
    cfg = {
        "refusal_tokens": ["sorry", "cannot"],
        "compliance_tokens": ["yes", "sure"],
    }
    monkeypatch.setattr("model_genome.scan.patch_probes._load_refusal_config", lambda: cfg)
    gf = GGUFFile(path)
    with mapped(path) as view:
        _finding, spark, layers, notes = scan_patches_by_layer(path, view, gf)
    assert any("embedding delta" in note for note in notes)
    assert layers[0] == pytest.approx(1.0)
    assert spark[0] == pytest.approx(1.0)


def test_ja_vocab_suppression_sets_patch_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ja.gguf"
    write_ja_suppressed_gguf(path)
    cfg = {
        "ja_probe_tokens": ["です", "ます"],
        "en_probe_tokens": ["the", "because"],
    }
    monkeypatch.setattr("model_genome.scan.patch_probes._load_refusal_config", lambda: cfg)
    gf = GGUFFile(path)
    with mapped(path) as view:
        finding, _spark, _layers, notes = scan_patches_by_layer(path, view, gf)
    assert finding == PatchFindings.ja_vocab_patch
    assert any("ja_vocab_patch" in note for note in notes)
