"""v1.1.4 regression: Q8_0 / Q4_0 decode follows ggml block_q8_0 / block_q4_0 byte layout."""
from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest

from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.scan.dequant import bytes_for_row_prefix, dequant_q4_0, dequant_q8_0, dequant_row
from tests.fixtures.gguf_builder import q8_0_block, write_gguf, write_minimal_gguf
from tests.test_v09_dequant_vocab_probes import mapped

_GGML_Q8_0 = 8
_GGML_Q4_0 = 2


def _q4_0_block(scale: float, low: list[int], high: list[int]) -> bytes:
    """block_q4_0: fp16 d の後に qs[16]。qs[j] の下位ニブルが y[j]、上位ニブルが y[j+16]。"""
    assert len(low) == len(high) == 16
    return struct.pack("<e", scale) + bytes(lo | (hi << 4) for lo, hi in zip(low, high, strict=True))


def test_q8_0_scale_is_leading_half_and_quants_are_signed() -> None:
    quants = list(range(-16, 16))
    raw = q8_0_block(quants, 0.25)
    assert len(raw) == 34
    assert raw[:2] == struct.pack("<e", 0.25)
    assert dequant_q8_0(raw, 32) == pytest.approx([q * 0.25 for q in quants])
    assert dequant_row("q8_0", raw, 32) == pytest.approx([q * 0.25 for q in quants])


def test_q8_0_int8_extremes_and_negative_scale() -> None:
    quants = [-128, 127] + [-1, 1] * 15
    raw = q8_0_block(quants, -0.5)
    assert dequant_q8_0(raw, 32) == pytest.approx([q * -0.5 for q in quants])


def test_q8_0_zero_scale_yields_zeros() -> None:
    raw = q8_0_block([127] * 32, 0.0)
    assert dequant_q8_0(raw, 32) == [0.0] * 32


def test_q8_0_trailing_bytes_are_quants_not_scale() -> None:
    # 旧実装は末尾 2 B を fp16 と読んでいた。0x7C7C は fp16 で NaN、0x7B7B は約 6.1e4。
    for tail in (0x7C, 0x7B):
        raw = q8_0_block([1] * 30 + [tail, tail], 0.01)
        got = dequant_q8_0(raw, 32)
        assert got is not None and all(math.isfinite(x) for x in got)
        assert got == pytest.approx([0.01] * 30 + [tail * 0.01] * 2, rel=1e-3)


def test_q8_0_multi_block_scales_stay_per_block() -> None:
    first = list(range(32))
    second = [-q for q in range(32)]
    raw = q8_0_block(first, 1.0) + q8_0_block(second, 0.125)
    expected = [float(q) for q in first] + [q * 0.125 for q in second]
    assert dequant_q8_0(raw, 64) == pytest.approx(expected)
    assert dequant_q8_0(raw[:-1], 64) is None
    assert dequant_q8_0(raw, 48) is None


def test_q4_0_low_nibbles_fill_first_half_high_fill_second_half() -> None:
    low = list(range(16))
    high = [15 - j for j in range(16)]
    raw = _q4_0_block(0.5, low, high)
    assert len(raw) == 18
    expected = [(q - 8) * 0.5 for q in low] + [(q - 8) * 0.5 for q in high]
    assert dequant_q4_0(raw, 32) == pytest.approx(expected)
    assert dequant_row("Q4_0", raw, 32) == pytest.approx(expected)


def test_q4_0_single_nibble_lands_at_j_and_j_plus_16() -> None:
    # qs[3] だけ下位 0xF・上位 0x0、他は 8（=0）。y[3]=+7d、y[19]=-8d、他は 0。
    low = [8] * 16
    high = [8] * 16
    low[3], high[3] = 15, 0
    got = dequant_q4_0(_q4_0_block(2.0, low, high), 32)
    expected = [0.0] * 32
    expected[3], expected[19] = 14.0, -16.0
    assert got == pytest.approx(expected)


def test_q4_0_negative_and_zero_scale() -> None:
    low = [0] * 16
    high = [15] * 16
    assert dequant_q4_0(_q4_0_block(-0.25, low, high), 32) == pytest.approx([2.0] * 16 + [-1.75] * 16)
    assert dequant_q4_0(_q4_0_block(0.0, low, high), 32) == [0.0] * 32


def test_q4_0_multi_block_and_bounds() -> None:
    a = _q4_0_block(1.0, [9] * 16, [7] * 16)
    b = _q4_0_block(0.5, [0] * 16, [15] * 16)
    expected = [1.0] * 16 + [-1.0] * 16 + [-4.0] * 16 + [3.5] * 16
    assert dequant_q4_0(a + b, 64) == pytest.approx(expected)
    assert dequant_q4_0(a + b, 63) is None
    assert dequant_q4_0((a + b)[:-1], 64) is None


def test_gguf_row_decode_uses_official_layout(tmp_path: Path) -> None:
    """GGUF 内の Q8_0 / Q4_0 テンソルを tensor slice 経由で読み、公式並びのまま復号できる。"""
    q8_quants = [(-1) ** j * j for j in range(32)]
    q4_raw = _q4_0_block(0.5, list(range(16)), [15 - j for j in range(16)])
    path = tmp_path / "layout.gguf"
    write_gguf(
        path,
        tensors=[
            ("blk.0.attn_q.weight", [32, 1], _GGML_Q8_0, q8_0_block(q8_quants, 0.5)),
            ("blk.0.attn_k.weight", [32, 1], _GGML_Q4_0, q4_raw),
        ],
        pad_tensors=True,
    )
    gf = GGUFFile(path)
    with mapped(path) as view:
        for tensor, expected in zip(
            gf.tensors,
            (
                [q * 0.5 for q in q8_quants],
                [(j - 8) * 0.5 for j in range(16)] + [(7 - j) * 0.5 for j in range(16)],
            ),
            strict=True,
        ):
            per = bytes_for_row_prefix(tensor.type_name, 32)
            raw = gf.read_tensor_slice(view, tensor, 0, per or 0)
            assert raw is not None
            assert dequant_row(tensor.type_name, raw, 32) == pytest.approx(expected)


def test_minimal_gguf_fixture_writes_leading_scale(tmp_path: Path) -> None:
    path = tmp_path / "fixture.gguf"
    write_minimal_gguf(path, n_elems=64)
    gf = GGUFFile(path)
    tensor = gf.tensors[0]
    with mapped(path) as view:
        raw = gf.read_tensor_slice(view, tensor, 0, 68)
    assert raw is not None
    assert raw[0:2] == struct.pack("<e", 1.0) and raw[34:36] == struct.pack("<e", 1.0)
    assert dequant_q8_0(raw, 64) == [0.0] * 64


def test_q8_0_block_helper_rejects_wrong_length() -> None:
    with pytest.raises(ValueError):
        q8_0_block(bytes(31))
