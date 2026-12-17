"""Phase 16: bounded GGUF weight numeric comparison."""
from __future__ import annotations

import struct
from pathlib import Path

import pytest

from model_genome.scan.compare import compare_models
from model_genome.scan.weight_comparison import WEIGHT_CMP_MAX_ELEMS, compare_gguf_weights
from tests.fixtures.gguf_builder import q8_0_block, write_gguf, write_minimal_gguf

_Q8_0 = 8
_F32 = 0
_IQ4_NL = 20
_Q2_0 = 42
_TENSOR = "blk.0.attn_output.weight"


def _q8_payload(n_blocks: int = 1, scale: float = 1.0, quants: list[int] | None = None) -> bytes:
    out = bytearray()
    for _ in range(n_blocks):
        if quants is None:
            out += q8_0_block(scale=scale)
        else:
            out += q8_0_block(quants=quants, scale=scale)
    return bytes(out)


def test_same_q8_pair_high_cosine(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    write_gguf(
        left,
        tensors=[(_TENSOR, [32, 1], _Q8_0, _q8_payload(1, 0.25, list(range(-8, 24))))],
    )
    write_gguf(
        right,
        tensors=[(_TENSOR, [32, 1], _Q8_0, _q8_payload(1, 0.25, list(range(-8, 24))))],
    )
    wc = compare_gguf_weights(left, right)
    assert wc.eligible_tensors == 1
    assert wc.sampled_tensors == 1
    assert wc.mean_cosine is not None
    assert wc.mean_cosine == pytest.approx(1.0, abs=1e-5)
    assert wc.state == "complete"
    assert wc.cross_quantization is False


def test_different_payload_lower_cosine(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    write_gguf(
        left,
        tensors=[(_TENSOR, [32, 1], _Q8_0, _q8_payload(1, 0.25, list(range(-8, 24))))],
    )
    write_gguf(
        right,
        tensors=[(_TENSOR, [32, 1], _Q8_0, _q8_payload(1, 0.5, [(-1) ** i * (i + 1) for i in range(32)]))],
    )
    wc = compare_gguf_weights(left, right)
    assert wc.mean_cosine is not None
    assert wc.mean_cosine < 0.99


def test_cross_quant_f32_vs_q8_finite_cosine(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    values = [float(i + 1) for i in range(32)]
    f32_payload = struct.pack("<" + "f" * 32, *values)
    quants = [i + 1 for i in range(32)]
    write_gguf(left, tensors=[(_TENSOR, [32, 1], _F32, f32_payload)])
    write_gguf(right, tensors=[(_TENSOR, [32, 1], _Q8_0, _q8_payload(1, 1.0, quants))])
    wc = compare_gguf_weights(left, right)
    assert wc.cross_quantization is True
    assert wc.mean_cosine is not None
    assert wc.mean_cosine == pytest.approx(1.0, abs=1e-4)
    assert not any(_TENSOR in r for r in wc.reasons)


def test_cross_quant_flag_all_common_pairs(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    q8 = _q8_payload(1, 0.5, [2] * 32)
    iq4 = struct.pack("<e", 0.5) + bytes(j | ((15 - j) << 4) for j in range(16))
    write_gguf(
        left,
        tensors=[
            (_TENSOR, [32, 1], _Q8_0, q8),
            ("blk.1.ffn_up.weight", [32, 1], _Q8_0, q8),
        ],
    )
    write_gguf(
        right,
        tensors=[
            (_TENSOR, [32, 1], _IQ4_NL, iq4),
            ("blk.1.ffn_up.weight", [32, 1], _Q8_0, q8),
        ],
    )
    wc = compare_gguf_weights(left, right)
    assert wc.cross_quantization is True
    assert wc.eligible_tensors == 2


def test_unsupported_quant_no_cosine(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    q2_block = struct.pack("<e", 1.0) + bytes(64)
    write_gguf(left, tensors=[(_TENSOR, [32, 1], _Q2_0, q2_block)])
    write_gguf(right, tensors=[(_TENSOR, [32, 1], _Q2_0, q2_block)])
    wc = compare_gguf_weights(left, right)
    assert wc.mean_cosine is None
    assert any("unsupported quantization" in r for r in wc.reasons)
    assert not any(_TENSOR in r for r in wc.reasons)


def test_prefix_only_marks_partial(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    n_blocks = (WEIGHT_CMP_MAX_ELEMS // 32) + 4
    payload = _q8_payload(n_blocks, 0.5, [3] * 32)
    shape = [32, n_blocks]
    write_gguf(left, tensors=[(_TENSOR, shape, _Q8_0, payload)])
    write_gguf(right, tensors=[(_TENSOR, shape, _Q8_0, payload)])
    wc = compare_gguf_weights(left, right)
    assert wc.state == "partial"
    assert any("prefix-only" in r for r in wc.reasons)


def test_shape_mismatch_not_eligible(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    write_gguf(left, tensors=[(_TENSOR, [32, 1], _Q8_0, _q8_payload(1))])
    write_gguf(right, tensors=[(_TENSOR, [32, 2], _Q8_0, _q8_payload(2))])
    wc = compare_gguf_weights(left, right)
    assert wc.eligible_tensors == 0
    assert wc.mean_cosine is None
    assert any("shape mismatch" in r and "tensor pairs" in r for r in wc.reasons)


def test_truncated_payload_skipped(tmp_path: Path) -> None:
    path = tmp_path / "bad.gguf"
    write_gguf(path, tensors=[(_TENSOR, [32, 1], _Q8_0, _q8_payload(1)[:10])])
    wc = compare_gguf_weights(path, path)
    assert wc.eligible_tensors == 1
    assert wc.mean_cosine is None
    assert any("undecodable" in r for r in wc.reasons)


def test_compare_models_integrates_stage1(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    write_minimal_gguf(left, tensor_name=_TENSOR, n_elems=32)
    write_minimal_gguf(right, tensor_name=_TENSOR, n_elems=32)
    result = compare_models(str(left), str(right), mode="stage1")
    assert result.weight_comparison.eligible_tensors >= 1
    assert result.weight_comparison.state in {"complete", "partial"}


def test_compare_models_stage2_full(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    payload = _q8_payload(1, 0.5, [3] * 32)
    write_gguf(left, tensors=[(_TENSOR, [32, 1], _Q8_0, payload)])
    write_gguf(right, tensors=[(_TENSOR, [32, 1], _Q8_0, payload)])
    result = compare_models(str(left), str(right), mode="stage2_full")
    assert result.weight_comparison.mean_cosine is not None


def test_cancellation_partial(tmp_path: Path) -> None:
    left = tmp_path / "a.gguf"
    right = tmp_path / "b.gguf"
    payload = _q8_payload(1, 0.5, [2] * 32)
    write_gguf(
        left,
        tensors=[
            (_TENSOR, [32, 1], _Q8_0, payload),
            ("blk.1.ffn_up.weight", [32, 1], _Q8_0, payload),
        ],
    )
    write_gguf(
        right,
        tensors=[
            (_TENSOR, [32, 1], _Q8_0, payload),
            ("blk.1.ffn_up.weight", [32, 1], _Q8_0, payload),
        ],
    )
    calls = 0

    def cancel() -> bool:
        nonlocal calls
        calls += 1
        return calls > 1

    wc = compare_gguf_weights(left, right, cancel_check=cancel)
    assert wc.state == "partial"
    assert any("cancelled" in r for r in wc.reasons)