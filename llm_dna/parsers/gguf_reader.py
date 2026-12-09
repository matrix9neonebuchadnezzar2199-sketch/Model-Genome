"""GGUF v3 header reader (mmap-friendly). No ggml execution."""
from __future__ import annotations

import dataclasses
import hashlib
import mmap
import pathlib
import struct
from typing import Any, BinaryIO

GGUF_MAGIC = 0x46554747

GGML_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    42: "Q2_0",
}

# 巨大テンソルを丸ごとコピーせずにハッシュする。
_HASH_CHUNK = 1 << 20

GGUF_META = {
    0: ("u8", 1),
    1: ("i8", 1),
    2: ("u16", 2),
    3: ("i16", 2),
    4: ("u32", 4),
    5: ("i32", 4),
    6: ("f32", 4),
    7: ("bool", 1),
    8: ("string", None),
    9: ("array", None),
    10: ("u64", 8),
    11: ("i64", 8),
    12: ("f64", 8),
}

BLOCK_GEOMETRY: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "F64": (1, 8),
    "I8": (1, 1),
    "I16": (1, 2),
    "I32": (1, 4),
    "I64": (1, 8),
    "Q4_0": (32, 18),
    "Q4_1": (32, 20),
    "Q5_0": (32, 22),
    "Q5_1": (32, 24),
    "Q8_0": (32, 34),
    "Q8_1": (32, 36),
    "IQ4_NL": (32, 18),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74),
    "IQ2_S": (256, 82),
    "IQ3_XXS": (256, 98),
    "IQ3_S": (256, 110),
    "IQ1_S": (256, 50),
    "IQ1_M": (256, 56),
    "IQ4_XS": (256, 136),
    "Q2_0": (32, 10),
}


@dataclasses.dataclass
class TensorInfo:
    name: str
    shape: list[int]
    type_id: int
    type_name: str
    offset: int

    @property
    def elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def expected_bytes(self) -> int | None:
        geom = BLOCK_GEOMETRY.get(self.type_name)
        if geom is None:
            return None
        block_elems, block_bytes = geom
        if self.elements % block_elems:
            return None
        return self.elements // block_elems * block_bytes


class GGUFFile:
    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.metadata: dict[str, Any] = {}
        self.tensors: list[TensorInfo] = []
        self.version = 0
        self.alignment = 32
        self.file_size = self.path.stat().st_size
        with self.path.open("rb") as fh:
            try:
                self._parse(fh)
            except ValueError:
                raise
            except (struct.error, KeyError, OverflowError, MemoryError, UnicodeError) as exc:
                # 切り詰め・未知の型 ID・長さ偽装は全て「壊れたヘッダ」として呼び出し側へ返す。
                raise ValueError(f"malformed GGUF header at offset {fh.tell()}: {type(exc).__name__}") from exc
        self.data_start = self._data_start

    def _need(self, fh: BinaryIO, nbytes: int) -> None:
        """Reject a declared length that cannot fit in the rest of the file."""
        if nbytes < 0 or nbytes > self.file_size - fh.tell():
            raise ValueError(f"GGUF declared length {nbytes} exceeds file at offset {fh.tell()}")

    def _parse(self, fh: BinaryIO) -> None:
        magic = struct.unpack("<I", fh.read(4))[0]
        if magic != GGUF_MAGIC:
            raise ValueError(f"not GGUF (magic {magic:#x})")
        self.version, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if self.version != 3:
            raise ValueError(f"GGUF v{self.version} unsupported (need v3)")
        for _ in range(n_kv):
            key = self._str(fh)
            self.metadata[key] = self._value(fh)
        for _ in range(n_tensors):
            name = self._str(fh)
            (n_dims,) = struct.unpack("<I", fh.read(4))
            self._need(fh, 8 * n_dims)
            shape = list(struct.unpack(f"<{n_dims}Q", fh.read(8 * n_dims)))
            type_id, offset = struct.unpack("<IQ", fh.read(12))
            self.tensors.append(
                TensorInfo(name, shape, type_id, GGML_TYPES.get(type_id, f"type{type_id}"), offset)
            )
        align = self.metadata.get("general.alignment")
        if isinstance(align, int) and align:
            self.alignment = align
        pos = fh.tell()
        self._data_start = (pos + self.alignment - 1) // self.alignment * self.alignment

    def _str(self, fh: BinaryIO) -> str:
        (n,) = struct.unpack("<Q", fh.read(8))
        self._need(fh, n)
        return fh.read(n).decode("utf-8", "replace")

    def _value(self, fh: BinaryIO):
        (t,) = struct.unpack("<I", fh.read(4))
        name, size = GGUF_META[t]
        if name == "string":
            return self._str(fh)
        if name == "array":
            (et,) = struct.unpack("<I", fh.read(4))
            (count,) = struct.unpack("<Q", fh.read(8))
            ename, esize = GGUF_META[et]
            if ename == "array":
                raise ValueError("nested GGUF arrays unsupported")
            # 文字列要素も最低 8 バイトの長さ接頭辞を持つ。
            self._need(fh, count * (esize or 8))
            if ename == "string":
                return [self._str(fh) for _ in range(count)]
            fmt = {
                "u8": "B",
                "i8": "b",
                "u16": "H",
                "i16": "h",
                "u32": "I",
                "i32": "i",
                "f32": "f",
                "bool": "?",
                "u64": "Q",
                "i64": "q",
                "f64": "d",
            }[ename]
            raw = fh.read(esize * count)
            return list(struct.unpack(f"<{count}{fmt}", raw))
        fmt = {
            "u8": "B",
            "i8": "b",
            "u16": "H",
            "i16": "h",
            "u32": "I",
            "i32": "i",
            "f32": "f",
            "bool": "?",
            "u64": "Q",
            "i64": "q",
            "f64": "d",
        }[name]
        return struct.unpack(f"<{fmt}", fh.read(size))[0]

    def tensor_byte_range(self, t: TensorInfo) -> tuple[int, int] | None:
        nbytes = t.expected_bytes()
        if nbytes is None:
            return None
        start = self.data_start + t.offset
        end = start + nbytes
        return start, end

    def validate_bounds(self) -> list[str]:
        issues: list[str] = []
        offsets_seen: dict[int, str] = {}
        empty_names = 0
        for t in self.tensors:
            if not t.name.strip():
                empty_names += 1
            if not t.shape or any(d <= 0 for d in t.shape):
                issues.append(f"invalid tensor shape: {t.name!r} {t.shape}")
            if t.offset in offsets_seen and t.name != offsets_seen[t.offset]:
                issues.append(f"duplicate tensor offset {t.offset}: {offsets_seen[t.offset]} vs {t.name}")
            else:
                offsets_seen[t.offset] = t.name
            rng = self.tensor_byte_range(t)
            if rng is None:
                issues.append(f"unmapped geometry: {t.name} ({t.type_name})")
                continue
            start, end = rng
            if end > self.file_size:
                issues.append(f"tensor past EOF: {t.name} end={end} size={self.file_size}")
        if empty_names >= max(3, len(self.tensors) // 4):
            issues.append(f"suspect corrupt header: {empty_names} tensors with empty names")
        suffix = self.path.suffix.lower()
        if suffix in (".part", ".tmp", ".download") or self.path.name.lower().endswith(".gguf.part"):
            issues.append("incomplete download extension (.part)")
        return issues

    def _mapped_range(self, mm: mmap.mmap, t: TensorInfo) -> tuple[int, int] | None:
        """Byte span only when it lies fully inside the mapping. Past-EOF spans are not read."""
        rng = self.tensor_byte_range(t)
        if rng is None:
            return None
        start, end = rng
        if start < 0 or end > len(mm) or start > end:
            return None
        return start, end

    def read_tensor_bytes(self, mm: mmap.mmap, t: TensorInfo) -> bytes | None:
        rng = self._mapped_range(mm, t)
        if rng is None:
            return None
        start, end = rng
        return mm[start:end]

    def read_tensor_prefix(self, mm: mmap.mmap, t: TensorInfo, nbytes: int) -> bytes | None:
        """Copy at most ``nbytes`` from the start of a tensor. Large tensors stay on the mapping."""
        rng = self._mapped_range(mm, t)
        if rng is None:
            return None
        start, end = rng
        return mm[start : min(end, start + max(0, nbytes))]

    def blake2b_tensor(self, mm: mmap.mmap, t: TensorInfo) -> str | None:
        rng = self._mapped_range(mm, t)
        if rng is None:
            return None
        start, end = rng
        hasher = hashlib.blake2b(digest_size=16)
        pos = start
        while pos < end:
            nxt = min(pos + _HASH_CHUNK, end)
            hasher.update(mm[pos:nxt])
            pos = nxt
        return hasher.hexdigest()

    def by_type(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def find(self, needle: str) -> list[TensorInfo]:
        return [t for t in self.tensors if needle in t.name]