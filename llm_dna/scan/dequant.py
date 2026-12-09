from __future__ import annotations

import math
import struct


def dequant_q8_0(raw: bytes, n_elems: int) -> list[float] | None:
    """Dequantize GGUF Q8_0 bytes to float list (no numpy)."""
    block_elems, block_bytes = 32, 34
    if n_elems % block_elems:
        return None
    n_blocks = n_elems // block_elems
    need = n_blocks * block_bytes
    if len(raw) < need:
        return None
    out: list[float] = []
    pos = 0
    for _ in range(n_blocks):
        block = raw[pos : pos + block_bytes]
        pos += block_bytes
        scale = struct.unpack("<e", block[32:34])[0]
        scale_f = float(scale)
        quants = struct.unpack("<32b", block[:32])
        out.extend(q * scale_f for q in quants)
    return out


def dequant_f32(raw: bytes, n_elems: int) -> list[float] | None:
    need = n_elems * 4
    if len(raw) < need:
        return None
    return [float(x) for x in struct.unpack(f"<{n_elems}f", raw[:need])]


def dequant_f16(raw: bytes, n_elems: int) -> list[float] | None:
    need = n_elems * 2
    if len(raw) < need:
        return None
    return [float(x) for x in struct.unpack(f"<{n_elems}e", raw[:need])]


def dequant_bf16(raw: bytes, n_elems: int) -> list[float] | None:
    need = n_elems * 2
    if len(raw) < need:
        return None
    out: list[float] = []
    for i in range(0, need, 2):
        bits = struct.unpack("<H", raw[i : i + 2])[0]
        f32_bits = bits << 16
        out.append(struct.unpack("<f", struct.pack("<I", f32_bits))[0])
    return out


def dequant_row(type_name: str, raw: bytes, n_elems: int) -> list[float] | None:
    if type_name == "Q8_0":
        return dequant_q8_0(raw, n_elems)
    if type_name == "F32":
        return dequant_f32(raw, n_elems)
    if type_name == "F16":
        return dequant_f16(raw, n_elems)
    if type_name == "BF16":
        return dequant_bf16(raw, n_elems)
    return None


def row_l2_norm(row: list[float]) -> float:
    return math.sqrt(sum(x * x for x in row))


def projection_ratio(row: list[float], direction: list[float]) -> float | None:
    if len(row) != len(direction):
        return None
    d_norm = row_l2_norm(direction)
    if d_norm == 0:
        return None
    dot = sum(a * b for a, b in zip(row, direction, strict=True))
    proj = abs(dot) / d_norm
    w_norm = row_l2_norm(row)
    if w_norm == 0:
        return 0.0
    return proj / w_norm


def bytes_for_row_prefix(type_name: str, hidden: int) -> int | None:
    """Bytes to read from the start of a weight matrix for one row/column of size ``hidden``."""
    if type_name == "Q8_0":
        if hidden % 32:
            return None
        return (hidden // 32) * 34
    if type_name in ("F32",):
        return hidden * 4
    if type_name in ("F16", "BF16"):
        return hidden * 2
    return None