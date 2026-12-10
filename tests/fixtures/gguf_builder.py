"""Build minimal valid GGUF v3 files for offline tests."""
from __future__ import annotations

import struct
from pathlib import Path


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_metadata_value(value: str | list[str]) -> bytes:
    """GGUF string、または string 配列 1 個分の型タグ付きペイロード。"""
    if isinstance(value, str):
        return struct.pack("<I", 8) + _pack_str(value)
    payload = struct.pack("<IIQ", 9, 8, len(value))
    for item in value:
        payload += _pack_str(item)
    return payload


Q8_0_BLOCK_ELEMS = 32


def q8_0_block(quants: bytes | list[int] = bytes(Q8_0_BLOCK_ELEMS), scale: float = 1.0) -> bytes:
    """One ggml ``block_q8_0``: fp16 ``d`` in the first 2 bytes, then ``int8_t qs[32]`` (34 bytes).

    Args:
        quants: 32 raw bytes, or 32 signed ints in ``-128..127``.
        scale: Block scale ``d`` stored as fp16.

    Returns:
        The 34-byte block.
    """
    qs = bytes(quants) if isinstance(quants, bytes) else struct.pack(f"<{Q8_0_BLOCK_ELEMS}b", *quants)
    if len(qs) != Q8_0_BLOCK_ELEMS:
        raise ValueError(f"Q8_0 block needs {Q8_0_BLOCK_ELEMS} quants, got {len(qs)}")
    return struct.pack("<e", scale) + qs


def write_gguf(
    path: Path,
    *,
    metadata: dict[str, str | list[str]] | None = None,
    tensors: list[tuple[str, list[int], int, bytes]],
    alignment: int = 32,
    pad_tensors: bool = False,
    version: int = 3,
) -> None:
    """Write a GGUF v2 or v3 file with caller-supplied metadata and tensor payloads.

    Args:
        path: Destination path.
        metadata: KV map. Values are strings or string arrays (tokenizer tokens).
        tensors: ``(name, shape, ggml_type_id, payload)`` in file order.
        alignment: Data-section alignment. Defaults to 32, matching the reader.
        pad_tensors: Zero-pad every payload to ``alignment`` like llama.cpp's writer.
    """

    def padded(payload: bytes) -> bytes:
        if not pad_tensors:
            return payload
        return payload + b"\x00" * ((alignment - len(payload) % alignment) % alignment)

    kv = dict(metadata or {"general.architecture": "test"})
    header = bytearray()
    header += struct.pack("<I", 0x46554747)
    header += struct.pack("<IQQ", version, len(tensors), len(kv))
    for key, value in kv.items():
        header += _pack_str(key)
        header += _pack_metadata_value(value)
    offset = 0
    for name, shape, type_id, _payload in tensors:
        header += _pack_str(name)
        header += struct.pack("<I", len(shape))
        header += struct.pack(f"<{len(shape)}Q", *shape)
        header += struct.pack("<IQ", type_id, offset)
        offset += len(padded(_payload))
    pad = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * pad
    blob = bytes(header)
    for _name, _shape, _type_id, payload in tensors:
        blob += padded(payload)
    path.write_bytes(blob)


def write_minimal_gguf(
    path: Path,
    *,
    tensor_name: str = "blk.0.attn_output.weight",
    n_elems: int = 32,
    include_chat_template: str | None = None,
    extra_tensors: list[tuple[str, int]] | None = None,
) -> None:
    """Q8_0 tensor(s) with zeroed quant blocks (projection probes)."""
    magic = 0x46554747
    version = 3
    tensor_specs = [(tensor_name, n_elems)]
    if extra_tensors:
        tensor_specs.extend(extra_tensors)
    n_tensors = len(tensor_specs)
    kv_items: list[tuple[str, object]] = [("general.architecture", "test")]
    if include_chat_template is not None:
        kv_items.append(("tokenizer.chat_template", include_chat_template))
    n_kv = len(kv_items)
    header = bytearray()
    header += struct.pack("<I", magic)
    header += struct.pack("<IQQ", version, n_tensors, n_kv)
    for key, val in kv_items:
        header += _pack_str(key)
        if isinstance(val, str):
            header += struct.pack("<I", 8)
            header += _pack_str(val)
        else:
            raise TypeError(val)
    offset = 0
    for name, elems in tensor_specs:
        if "ffn_gate_inp" in name:
            n_exp = max(1, elems // 32)
            shape = [32, n_exp]
            elems = shape[0] * shape[1]
        else:
            shape = [1, elems]
        header += _pack_str(name)
        header += struct.pack("<I", len(shape))
        header += struct.pack("<QQ", *shape)
        header += struct.pack("<IQ", 8, offset)  # Q8_0
        n_blocks = elems // 32
        offset += n_blocks * 34
    align = 32
    pad = (align - (len(header) % align)) % align
    header += b"\x00" * pad
    tensor_data = bytearray()
    for _, elems in tensor_specs:
        n_blocks = elems // 32
        for _ in range(n_blocks):
            tensor_data += q8_0_block()
    path.write_bytes(bytes(header) + bytes(tensor_data))