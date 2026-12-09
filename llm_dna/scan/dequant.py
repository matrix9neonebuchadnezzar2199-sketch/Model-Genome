from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mmap

    from llm_dna.parsers.gguf_reader import GGUFFile, TensorInfo

QK4_0 = 32
QK_K = 256
K_SCALE_SIZE = 12

_ROW_BYTES_BUDGET = 2 * 1024 * 1024


def _fp16_to_float(h: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0])


def dequant_q4_0(raw: bytes, n_elems: int) -> list[float] | None:
    """Dequantize GGUF Q4_0 bytes to ``n_elems`` floats (no numpy).

    Layout follows ggml ``block_q4_0 { ggml_half d; uint8_t qs[16]; }`` (18 bytes).

    Args:
        raw: Concatenated Q4_0 blocks.
        n_elems: Number of output floats (multiple of 32).

    Returns:
        Decoded floats, or ``None`` when ``n_elems`` is not block-aligned or ``raw`` is short.
    """
    block_elems, block_bytes = 32, 18
    half = block_elems // 2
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
        scale = _fp16_to_float(struct.unpack("<H", block[0:2])[0])
        qs = block[2:block_bytes]
        # dequantize_row_q4_0 は下位ニブルを y[0..15]、上位ニブルを y[16..31] へ書く（交互ではない）。
        out.extend(((qs[j] & 0x0F) - 8) * scale for j in range(half))
        out.extend(((qs[j] >> 4) - 8) * scale for j in range(half))
    return out


def dequant_q8_0(raw: bytes, n_elems: int) -> list[float] | None:
    """Dequantize GGUF Q8_0 bytes to float list (no numpy).

    Layout follows ggml ``block_q8_0 { ggml_half d; int8_t qs[32]; }`` (34 bytes).

    Args:
        raw: Concatenated Q8_0 blocks.
        n_elems: Number of output floats (multiple of 32).

    Returns:
        Decoded floats, or ``None`` when ``n_elems`` is not block-aligned or ``raw`` is short.
    """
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
        # スケール d は先頭 2 B。末尾から読むと qs[30..31] を fp16 と誤読し、1e4 級や NaN が出る。
        scale = _fp16_to_float(struct.unpack("<H", block[0:2])[0])
        quants = struct.unpack("<32b", block[2:block_bytes])
        out.extend(q * scale for q in quants)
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


def _get_scale_min_k4(j: int, scales: bytes) -> tuple[int, int]:
    q = scales
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
    return d, m


def dequant_q4_k(raw: bytes, n_elems: int) -> list[float] | None:
    """Dequantize one or more Q4_K super-blocks (256 elems each, 144 bytes)."""
    if n_elems % QK_K:
        return None
    n_blocks = n_elems // QK_K
    need = n_blocks * 144
    if len(raw) < need:
        return None
    out: list[float] = []
    pos = 0
    for _ in range(n_blocks):
        block = raw[pos : pos + 144]
        pos += 144
        d = _fp16_to_float(struct.unpack("<H", block[0:2])[0])
        dmin = _fp16_to_float(struct.unpack("<H", block[2:4])[0])
        scales = block[4 : 4 + K_SCALE_SIZE]
        qs = block[4 + K_SCALE_SIZE :]
        iscale = 0
        qpos = 0
        for _sub in range(QK_K // 64):
            sc, mn = _get_scale_min_k4(iscale, scales)
            d1 = d * sc
            m1 = dmin * mn
            sc, mn = _get_scale_min_k4(iscale + 1, scales)
            d2 = d * sc
            m2 = dmin * mn
            for l in range(32):
                out.append(d1 * (qs[qpos + l] & 0x0F) - m1)
            for l in range(32):
                out.append(d2 * (qs[qpos + l] >> 4) - m2)
            qpos += 32
            iscale += 2
    return out[:n_elems]


def dequant_q6_k(raw: bytes, n_elems: int) -> list[float] | None:
    """Dequantize Q6_K super-blocks (256 elems, 210 bytes)."""
    if n_elems % QK_K:
        return None
    n_blocks = n_elems // QK_K
    need = n_blocks * 210
    if len(raw) < need:
        return None
    out: list[float] = []
    pos = 0
    for _ in range(n_blocks):
        block = raw[pos : pos + 210]
        pos += 210
        d = _fp16_to_float(struct.unpack("<H", block[208:210])[0])
        ql = block[0:128]
        qh = block[128:192]
        # ggml の block_q6_K.scales は int8_t。符号なしで読むと負のスケールが 128〜255 に化ける。
        sc = struct.unpack("<16b", block[192:208])
        lq = 0
        lqh = 0
        lsc = 0
        for _chunk in range(2):
            # dequantize_row_q6_K は l ごとに y[l], y[l+32], y[l+64], y[l+96] へ書く。順に extend すると並びが崩れる。
            values = [0.0] * 128
            for l in range(32):
                is_idx = l // 16
                q1 = ((ql[lq + l] & 0x0F) | (((qh[lqh + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[lq + l + 32] & 0x0F) | (((qh[lqh + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[lq + l] >> 4) | (((qh[lqh + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[lq + l + 32] >> 4) | (((qh[lqh + l] >> 6) & 3) << 4)) - 32
                values[l] = d * sc[lsc + is_idx] * q1
                values[l + 32] = d * sc[lsc + is_idx + 2] * q2
                values[l + 64] = d * sc[lsc + is_idx + 4] * q3
                values[l + 96] = d * sc[lsc + is_idx + 6] * q4
            out.extend(values)
            lq += 64
            lqh += 32
            lsc += 8
    return out[:n_elems]


def dequant_row(type_name: str, raw: bytes, n_elems: int) -> list[float] | None:
    upper = type_name.upper()
    if upper == "Q4_0":
        return dequant_q4_0(raw, n_elems)
    if upper == "Q4_K":
        return dequant_q4_k(raw, n_elems)
    if upper == "Q6_K":
        return dequant_q6_k(raw, n_elems)
    if upper == "Q8_0":
        return dequant_q8_0(raw, n_elems)
    if upper == "F32":
        return dequant_f32(raw, n_elems)
    if upper == "F16":
        return dequant_f16(raw, n_elems)
    if upper == "BF16":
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
    """Bytes for one logical row/column of length ``hidden`` in GGUF blocked layout."""
    upper = type_name.upper()
    if upper == "Q4_0":
        if hidden % 32:
            return None
        return (hidden // 32) * 18
    if upper == "Q4_K":
        if hidden % 256:
            return None
        return (hidden // 256) * 144
    if upper == "Q6_K":
        if hidden % 256:
            return None
        return (hidden // 256) * 210
    if upper == "Q8_0":
        if hidden % 32:
            return None
        return (hidden // 32) * 34
    if upper in ("F32",):
        return hidden * 4
    if upper in ("F16", "BF16"):
        return hidden * 2
    return None


def read_matrix_rows(
    gf: GGUFFile,
    mm: mmap.mmap,
    tensor: TensorInfo,
    row_indices: list[int],
) -> dict[int, list[float]]:
    """Decode selected rows from a 2-D GGUF tensor (row index along shape[0]).

    Args:
        gf: Parsed GGUF handle.
        mm: File mapping.
        tensor: Target 2-D weight.
        row_indices: Row numbers along ``shape[0]`` (deduplicated by caller).

    Returns:
        Mapping of row index to decoded float vector. Omitted rows are not present.
    """
    if len(tensor.shape) != 2:
        return {}
    hidden = int(tensor.shape[1])
    per = bytes_for_row_prefix(tensor.type_name, hidden)
    if per is None or hidden <= 0:
        return {}
    total_bytes = 0
    out: dict[int, list[float]] = {}
    for row in row_indices:
        if row < 0:
            continue
        offset = row * per
        if total_bytes + per > _ROW_BYTES_BUDGET:
            break
        raw = gf.read_tensor_slice(mm, tensor, offset, per)
        if raw is None:
            continue
        vec = dequant_row(tensor.type_name, raw, hidden)
        if vec is not None:
            out[row] = vec
            total_bytes += per
    return out


def read_matrix_columns(
    gf: GGUFFile,
    mm: mmap.mmap,
    tensor: TensorInfo,
    column_indices: list[int],
) -> dict[int, list[float]]:
    """Decode selected columns when ``shape`` is ``[hidden, width]`` (ne0 = hidden)."""
    if len(tensor.shape) != 2:
        return {}
    hidden = int(tensor.shape[0])
    per = bytes_for_row_prefix(tensor.type_name, hidden)
    if per is None or hidden <= 0:
        return {}
    total_bytes = 0
    out: dict[int, list[float]] = {}
    for col in column_indices:
        if col < 0:
            continue
        offset = col * per
        if total_bytes + per > _ROW_BYTES_BUDGET:
            break
        raw = gf.read_tensor_slice(mm, tensor, offset, per)
        if raw is None:
            continue
        vec = dequant_row(tensor.type_name, raw, hidden)
        if vec is not None:
            out[col] = vec
            total_bytes += per
    return out