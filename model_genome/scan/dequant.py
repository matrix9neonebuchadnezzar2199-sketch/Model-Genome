from __future__ import annotations

import math
import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mmap

    from model_genome.parsers.gguf_reader import GGUFFile, TensorInfo

QK4_0 = 32
QK4_NL = 32
QK_K = 256
K_SCALE_SIZE = 12

# ggml-common.h の kvalues_iq4nl。IQ4_NL は 4bit インデックスでこの非線形テーブルを引く。
KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

_ROW_BYTES_BUDGET = 2 * 1024 * 1024

# (ブロック要素数, ブロックバイト数)。ggml-common.h の block_* 構造体サイズと一致させる。
_BLOCK_LAYOUT: dict[str, tuple[int, int]] = {
    "Q4_0": (32, 18),
    "IQ4_NL": (32, 18),
    "Q8_0": (32, 34),
    "Q4_K": (256, 144),
    "Q6_K": (256, 210),
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
}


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


def dequant_iq4_nl(raw: bytes, n_elems: int) -> list[float] | None:
    """Dequantize GGUF IQ4_NL bytes to ``n_elems`` floats (no numpy).

    Layout follows ggml ``block_iq4_nl { ggml_half d; uint8_t qs[16]; }`` (18 bytes).
    ``dequantize_row_iq4_nl`` writes ``d * kvalues_iq4nl[qs[j] & 0xf]`` to ``y[j]`` and
    ``d * kvalues_iq4nl[qs[j] >> 4]`` to ``y[j + 16]``.

    Args:
        raw: Concatenated IQ4_NL blocks.
        n_elems: Number of output floats (multiple of 32).

    Returns:
        Decoded floats, or ``None`` when ``n_elems`` is not block-aligned or ``raw`` is short.
    """
    block_elems, block_bytes = QK4_NL, 18
    half = block_elems // 2
    if n_elems % block_elems:
        return None
    n_blocks = n_elems // block_elems
    if len(raw) < n_blocks * block_bytes:
        return None
    table = KVALUES_IQ4NL
    out: list[float] = []
    pos = 0
    for _ in range(n_blocks):
        scale = _fp16_to_float(struct.unpack("<H", raw[pos : pos + 2])[0])
        qs = raw[pos + 2 : pos + block_bytes]
        pos += block_bytes
        out.extend(scale * table[qs[j] & 0x0F] for j in range(half))
        out.extend(scale * table[qs[j] >> 4] for j in range(half))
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


_DECODERS = {
    "Q4_0": dequant_q4_0,
    "IQ4_NL": dequant_iq4_nl,
    "Q4_K": dequant_q4_k,
    "Q6_K": dequant_q6_k,
    "Q8_0": dequant_q8_0,
    "F32": dequant_f32,
    "F16": dequant_f16,
    "BF16": dequant_bf16,
}


def dequant_row(type_name: str, raw: bytes, n_elems: int) -> list[float] | None:
    """Decode ``n_elems`` values of ``type_name``.

    Returns:
        Floats, or ``None`` for an unsupported type, a short buffer, or a block
        that decodes to NaN / Inf (a poisoned fp16 scale would otherwise spread
        NaN into every norm and cosine computed downstream).
    """
    decoder = _DECODERS.get(type_name.upper())
    if decoder is None:
        return None
    out = decoder(raw, n_elems)
    if out is None or not all(map(math.isfinite, out)):
        return None
    return out


def row_l2_norm(row: list[float]) -> float:
    return math.sqrt(sum(x * x for x in row))


def projection_ratio(row: list[float], direction: list[float]) -> float | None:
    if len(row) != len(direction):
        return None
    d_norm = row_l2_norm(direction)
    if d_norm == 0 or not math.isfinite(d_norm):
        return None
    dot = sum(a * b for a, b in zip(row, direction, strict=True))
    proj = abs(dot) / d_norm
    w_norm = row_l2_norm(row)
    if not math.isfinite(w_norm) or not math.isfinite(proj):
        return None
    if w_norm == 0:
        return 0.0
    return proj / w_norm


def block_layout(type_name: str) -> tuple[int, int] | None:
    """Return ``(block_elems, block_bytes)`` for decodable types, else ``None``."""
    return _BLOCK_LAYOUT.get(type_name.upper())


def bytes_for_row_prefix(type_name: str, hidden: int) -> int | None:
    """Bytes for ``hidden`` consecutive ne0 elements in GGUF blocked layout."""
    layout = block_layout(type_name)
    if layout is None or hidden < 0:
        return None
    block_elems, block_bytes = layout
    if hidden % block_elems:
        return None
    return (hidden // block_elems) * block_bytes


def _slab_count(tensor: TensorInfo) -> int:
    count = 1
    for dim in tensor.shape[2:]:
        count *= int(dim)
    return count


def read_strided_columns(
    gf: GGUFFile,
    mm: mmap.mmap,
    tensor: TensorInfo,
    col_start: int,
    col_count: int,
    *,
    slab: int = 0,
) -> list[list[float]] | None:
    """Decode vectors along ``ne1`` for the ne0 indices ``[col_start, col_start + col_count)``.

    GGUF ``shape = [ne0, ne1, ...]`` stores ``ne0`` contiguously, so the vector
    for a fixed ne0 index runs across rows with a stride of one row. Residual
    writers (``attn_output`` / ``ssm_out`` / ``ffn_down``) are ``[n_in, n_embd]``,
    which puts the residual (output) axis on ``ne1``. Each row is read as one
    block-aligned slice, so ``col_start`` and ``col_count`` must be multiples of
    the type's block size.

    Args:
        gf: Parsed GGUF handle.
        mm: File mapping.
        tensor: 2-D or 3-D tensor. For 3-D (``*_exps``) ``slab`` selects the expert.
        col_start: First ne0 index (block-aligned).
        col_count: Number of ne0 indices (block-aligned, > 0).
        slab: Index over ``shape[2:]`` flattened.

    Returns:
        ``col_count`` vectors of length ``ne1``, or ``None`` when the geometry is
        unsupported, exceeds the read budget, or any row fails to decode.
    """
    if len(tensor.shape) < 2:
        return None
    ne0, ne1 = int(tensor.shape[0]), int(tensor.shape[1])
    if ne0 <= 0 or ne1 <= 0 or col_count <= 0 or col_start < 0 or col_start + col_count > ne0:
        return None
    if slab < 0 or slab >= _slab_count(tensor):
        return None
    row_bytes = bytes_for_row_prefix(tensor.type_name, ne0)
    lead = bytes_for_row_prefix(tensor.type_name, col_start)
    span = bytes_for_row_prefix(tensor.type_name, col_count)
    if row_bytes is None or lead is None or not span:
        return None
    if ne1 * span > _ROW_BYTES_BUDGET:
        return None
    base = slab * ne1 * row_bytes
    columns = [[0.0] * ne1 for _ in range(col_count)]
    for row in range(ne1):
        raw = gf.read_tensor_slice(mm, tensor, base + row * row_bytes + lead, span)
        if raw is None:
            return None
        values = dequant_row(tensor.type_name, raw, col_count)
        if values is None:
            return None
        for j, value in enumerate(values):
            columns[j][row] = value
    return columns


def read_matrix_rows(
    gf: GGUFFile,
    mm: mmap.mmap,
    tensor: TensorInfo,
    row_indices: list[int],
) -> dict[int, list[float]]:
    """Decode vectors along ``ne1`` (length ``shape[1]``) for selected ne0 indices.

    This is the strided direction in GGUF memory: element ``(i0, i1)`` lives at
    ``i1 * row_bytes + i0``. Indices sharing one quant block are decoded together.

    Args:
        gf: Parsed GGUF handle.
        mm: File mapping.
        tensor: Target 2-D weight.
        row_indices: Indices along ``shape[0]`` (deduplicated by caller).

    Returns:
        Mapping of index to decoded float vector. Omitted indices are not present.
    """
    if len(tensor.shape) != 2:
        return {}
    layout = block_layout(tensor.type_name)
    ne0, ne1 = int(tensor.shape[0]), int(tensor.shape[1])
    if layout is None or ne0 <= 0 or ne1 <= 0:
        return {}
    block_elems = layout[0]
    groups: dict[int, list[int]] = {}
    for index in row_indices:
        if 0 <= index < ne0:
            groups.setdefault(index - index % block_elems, []).append(index)
    out: dict[int, list[float]] = {}
    total_bytes = 0
    for start, members in groups.items():
        width = min(block_elems, ne0 - start)
        cost = ne1 * (bytes_for_row_prefix(tensor.type_name, width) or 0)
        if not cost or total_bytes + cost > _ROW_BYTES_BUDGET:
            break
        columns = read_strided_columns(gf, mm, tensor, start, width)
        if columns is None:
            continue
        total_bytes += cost
        for index in members:
            out[index] = columns[index - start]
    return out


def read_matrix_columns(
    gf: GGUFFile,
    mm: mmap.mmap,
    tensor: TensorInfo,
    column_indices: list[int],
) -> dict[int, list[float]]:
    """Decode contiguous ne0-length vectors for selected ne1 indices (``shape = [hidden, width]``)."""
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