"""Minimal GGUF writer for benchmark fixtures (repo scripts only, not in wheel)."""
from __future__ import annotations

import struct
from pathlib import Path

Q8_0_BLOCK_ELEMS = 32
_Q8_0_TYPE = 8


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_metadata_value(value: str | list[str]) -> bytes:
    if isinstance(value, str):
        return struct.pack("<I", 8) + _pack_str(value)
    payload = struct.pack("<IIQ", 9, 8, len(value))
    for item in value:
        payload += _pack_str(item)
    return payload


def q8_0_block(quants: bytes | list[int] = bytes(Q8_0_BLOCK_ELEMS), scale: float = 1.0) -> bytes:
    qs = bytes(quants) if isinstance(quants, bytes) else struct.pack(f"<{Q8_0_BLOCK_ELEMS}b", *quants)
    if len(qs) != Q8_0_BLOCK_ELEMS:
        raise ValueError(f"Q8_0 block needs {Q8_0_BLOCK_ELEMS} quants, got {len(qs)}")
    return struct.pack("<e", scale) + qs


def default_q8_tensor(name: str = "blk.0.attn_q.weight") -> tuple[str, list[int], int, bytes]:
    """One valid Q8_0 tile: shape ``[32, 1]``, 34-byte block payload."""
    return (name, [32, 1], _Q8_0_TYPE, q8_0_block())


def write_gguf(
    path: Path,
    *,
    metadata: dict[str, str | list[str]] | None = None,
    tensors: list[tuple[str, list[int], int, bytes]],
    alignment: int = 32,
    pad_tensors: bool = False,
    version: int = 3,
) -> None:
    def padded(payload: bytes) -> bytes:
        if not pad_tensors:
            return payload
        return payload + b"\x00" * ((alignment - len(payload) % alignment) % alignment)

    kv = dict(metadata or {"general.architecture": "bench"})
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