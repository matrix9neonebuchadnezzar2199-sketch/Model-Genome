"""Build minimal valid GGUF v3 files for offline tests."""
from __future__ import annotations

import struct
from pathlib import Path


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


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
            tensor_data += bytes(32)
            tensor_data += struct.pack("<e", 1.0)
    path.write_bytes(bytes(header) + bytes(tensor_data))