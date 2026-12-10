"""GGUF v2/v3 header reader (mmap-friendly). No ggml execution.

v2 and v3 both store tensor and KV counts as uint64. v1 uses uint32 and is rejected.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
import mmap
import pathlib
import struct
from collections.abc import Callable
from typing import Any, BinaryIO

from model_genome.parsers.tensor_io import blake2b_streaming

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
    # 31〜33 と 36〜38 は ggml.h で GGUF から除去済みの再配置型。番号は再利用されない。
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
    43: "F8_E4M3",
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
    # ggml-common.h block_q2_0: QK2_0=64 要素を fp16 scale 2B + 2bit×64=16B の 18B に詰める。
    "Q2_0": (64, 18),
    # 以下は ggml-common.h の static_assert と gguf-py GGML_QUANT_SIZES の両方で照合した値。
    "TQ1_0": (256, 54),
    "TQ2_0": (256, 66),
    "MXFP4": (32, 17),
    "NVFP4": (64, 36),
    "Q1_0": (128, 18),
    "F8_E4M3": (1, 1),
}

# 重なり警告はファイルごとにこの件数で打ち切る（壊れたヘッダで notes が膨らまないように）。
_MAX_OVERLAP_WARNINGS = 8

# 未知型の構造推論で試すブロック要素数。既存 ggml 型は全てこのどれか。大きい方から試して最小の分数表現を採る。
_CANDIDATE_BLOCK_ELEMS = (256, 128, 64, 32, 16, 8, 4, 2, 1)
# ブロック 1 個あたりのバイト数の候補がこれより多いと、厳密なジオメトリは決められない。
_MAX_EXACT_CANDIDATES = 4
# 行ごとにスケールを持つ派生型は要素あたり密度が tensor ごとに僅かに揺れる。その揺れを許す幅。
_DENSITY_TOLERANCE = 0.02
# 既知 ggml 型の範囲（Q1_0 の 1.125bpw 〜 F64 の 64bpw）を少し広げた妥当域。外れたら実スパンが壊れている。
_MIN_PLAUSIBLE_BPW = 0.5
_MAX_PLAUSIBLE_BPW = 64.0


@dataclasses.dataclass
class TensorInfo:
    name: str
    shape: list[int]
    type_id: int
    type_name: str
    offset: int
    # 型表に無い型で、GGUFFile がオフセット構造から推論した本体バイト数。既知型では常に None。
    inferred_bytes: int | None = dataclasses.field(default=None, compare=False, repr=False)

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


@dataclasses.dataclass
class InferredTypeGeometry:
    """Geometry recovered from tensor offsets for a type missing from ``BLOCK_GEOMETRY``.

    ``block_elems`` / ``block_bytes`` are set only when one block layout fits
    every tensor of the type exactly. Otherwise the spans are the observed
    offset gaps and ``bits_per_weight`` is an estimate.
    """

    type_name: str
    tensor_count: int
    bits_per_weight: float
    block_elems: int | None = None
    block_bytes: int | None = None


class GGUFFile:
    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.metadata: dict[str, Any] = {}
        self.tensors: list[TensorInfo] = []
        self.version = 0
        self.alignment = 32
        self.inferred_types: list[InferredTypeGeometry] = []
        self._inference_issues: list[str] = []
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
        self._infer_unknown_geometry()

    def _need(self, fh: BinaryIO, nbytes: int) -> None:
        """Reject a declared length that cannot fit in the rest of the file."""
        if nbytes < 0 or nbytes > self.file_size - fh.tell():
            raise ValueError(f"GGUF declared length {nbytes} exceeds file at offset {fh.tell()}")

    def _parse(self, fh: BinaryIO) -> None:
        magic = struct.unpack("<I", fh.read(4))[0]
        if magic != GGUF_MAGIC:
            raise ValueError(f"not GGUF (magic {magic:#x})")
        self.version, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if self.version not in (2, 3):
            raise ValueError(f"GGUF v{self.version} unsupported (need v2 or v3)")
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

    def _infer_unknown_geometry(self) -> None:
        """Recover byte spans for tensors whose type is not in ``BLOCK_GEOMETRY``.

        llama.cpp's loader requires every tensor to start at the running
        size of the data section, padded to ``alignment``. So the gap from a
        tensor's offset to the next offset (the data-section end for the last
        tensor) is its payload plus at most ``alignment - 1`` zero bytes.
        Tensors of one type share one bytes-per-element density, which lets
        a truncated tail or a forged offset show up as a contradiction.

        Results go to ``TensorInfo.inferred_bytes``, ``inferred_types`` and
        ``_inference_issues``. Known-type tensors are never touched.
        """
        unknown = [t for t in self.tensors if t.type_name not in BLOCK_GEOMETRY]
        if not unknown:
            return
        data_size = self.file_size - self.data_start
        ordered = sorted(self.tensors, key=lambda tensor: tensor.offset)
        next_offset = {id(cur): nxt.offset for cur, nxt in itertools.pairwise(ordered)}
        trailing_id = id(ordered[-1])
        spans: dict[int, int] = {}
        groups: dict[str, list[TensorInfo]] = {}
        for t in unknown:
            span = next_offset.get(id(t), data_size) - t.offset
            if self._unknown_span_issue(t, span):
                continue
            spans[id(t)] = span
            groups.setdefault(t.type_name, []).append(t)
        for type_name, members in groups.items():
            self._infer_type_group(type_name, members, spans, trailing_id)

    def _unknown_span_issue(self, t: TensorInfo, span: int) -> bool:
        """Record a per-tensor layout violation. Returns True when the tensor cannot be inferred."""
        label = f"{t.name} ({t.type_name})"
        if t.elements <= 0:
            # 形状の不正は validate_bounds が invalid tensor shape として報告する。
            return True
        if t.offset < 0 or self.data_start + t.offset >= self.file_size:
            self._inference_issues.append(
                f"unknown-type tensor past EOF: {label} offset={t.offset} size={self.file_size}"
            )
            return True
        if t.offset % self.alignment:
            self._inference_issues.append(
                f"unknown-type tensor misaligned: {label} offset={t.offset} alignment={self.alignment}"
            )
            return True
        if span <= 0:
            self._inference_issues.append(
                f"unknown-type tensor has no payload span (duplicate offset): {label} span={span}"
            )
            return True
        return False

    def _fit_exact_geometry(
        self, members: list[TensorInfo], spans: dict[int, int]
    ) -> tuple[int, int] | None:
        """Find the single ``(block_elems, block_bytes)`` whose sizes fit every span within padding.

        Returns:
            The layout with the largest block size among equivalent ones, or
            None when no layout fits or several distinct densities fit.
        """
        pad = self.alignment - 1
        densities: set[tuple[int, int]] = set()
        chosen: tuple[int, int] | None = None
        for block_elems in _CANDIDATE_BLOCK_ELEMS:
            if any(t.elements % block_elems for t in members):
                continue
            lowest = 1
            highest: int | None = None
            for t in members:
                blocks = t.elements // block_elems
                span = spans[id(t)]
                lowest = max(lowest, -(-(span - pad) // blocks))
                highest = span // blocks if highest is None else min(highest, span // blocks)
            if highest is None or lowest > highest:
                continue
            if highest - lowest + 1 > _MAX_EXACT_CANDIDATES:
                return None
            for block_bytes in range(lowest, highest + 1):
                common = math.gcd(block_bytes, block_elems)
                densities.add((block_elems // common, block_bytes // common))
                if chosen is None:
                    chosen = (block_elems, block_bytes)
        if len(densities) != 1:
            return None
        return chosen

    def _infer_type_group(
        self,
        type_name: str,
        members: list[TensorInfo],
        spans: dict[int, int],
        trailing_id: int,
    ) -> None:
        """Infer one unknown type, or record why its spans contradict each other."""
        interior = [t for t in members if id(t) != trailing_id]
        trailing = next((t for t in members if id(t) == trailing_id), None)
        exact = self._fit_exact_geometry(members, spans)
        if exact is None and interior and trailing is not None:
            # 中間テンソルだけで厳密に決まるなら、末尾のずれはパディングでは説明できない。
            interior_exact = self._fit_exact_geometry(interior, spans)
            if interior_exact is not None:
                self._report_trailing_mismatch(trailing, spans[id(trailing)], interior_exact)
                return
        if exact is not None:
            block_elems, block_bytes = exact
            sizes = {id(t): t.elements // block_elems * block_bytes for t in members}
            bpw = 8.0 * block_bytes / block_elems
        else:
            approx = self._approximate_density(type_name, interior, trailing, spans)
            if approx is None:
                return
            sizes = {id(t): spans[id(t)] for t in members}
            bpw = 8.0 * approx
        if not _MIN_PLAUSIBLE_BPW <= bpw <= _MAX_PLAUSIBLE_BPW:
            self._inference_issues.append(
                f"unknown-type density implausible: {type_name} {len(members)} tensors ~{bpw:.2f} bpw"
            )
            return
        for t in members:
            t.inferred_bytes = sizes[id(t)]
        self.inferred_types.append(
            InferredTypeGeometry(
                type_name=type_name,
                tensor_count=len(members),
                bits_per_weight=bpw,
                block_elems=exact[0] if exact else None,
                block_bytes=exact[1] if exact else None,
            )
        )

    def _report_trailing_mismatch(self, t: TensorInfo, span: int, geometry: tuple[int, int]) -> None:
        block_elems, block_bytes = geometry
        label = f"{t.name} ({t.type_name})"
        if t.elements % block_elems:
            self._inference_issues.append(
                f"unknown-type geometry mismatch: {label} elements={t.elements} not a multiple of {block_elems}"
            )
            return
        predicted = t.elements // block_elems * block_bytes
        if span < predicted:
            self._inference_issues.append(
                f"unknown-type tensor truncated: {label} span={span} < predicted={predicted}"
            )
        else:
            self._inference_issues.append(
                f"unknown-type tensor trailing bytes: {label} span={span} > predicted={predicted}"
                f"+{self.alignment - 1}"
            )

    def _approximate_density(
        self,
        type_name: str,
        interior: list[TensorInfo],
        trailing: TensorInfo | None,
        spans: dict[int, int],
    ) -> float | None:
        """Bytes per element shared by the type, checked with ``_DENSITY_TOLERANCE``.

        Interior spans are fixed by two header offsets. The trailing span
        also depends on the file size, so it is checked against the interior
        density instead of shaping it. Returns None after recording an issue.
        """
        pad = self.alignment - 1

        def bounds(t: TensorInfo) -> tuple[float, float]:
            span = spans[id(t)]
            return max(0, span - pad) / t.elements, span / t.elements

        reference = interior or [t for t in (trailing,) if t is not None]
        lows, highs = zip(*(bounds(t) for t in reference), strict=True)
        density_low, density_high = max(lows), min(highs)
        if density_low > density_high * (1 + _DENSITY_TOLERANCE):
            self._inference_issues.append(
                f"unknown-type density mismatch: {type_name} {len(reference)} tensors "
                f"bytes/element {min(highs):.4f}-{max(lows):.4f}"
            )
            return None
        if interior and trailing is not None:
            tail_low, tail_high = bounds(trailing)
            label = f"{trailing.name} ({type_name})"
            if tail_high < density_low * (1 - _DENSITY_TOLERANCE):
                self._inference_issues.append(
                    f"unknown-type tensor truncated: {label} span={spans[id(trailing)]} "
                    f"< predicted~{math.ceil(density_low * trailing.elements)}"
                )
                return None
            if tail_low > density_high * (1 + _DENSITY_TOLERANCE):
                self._inference_issues.append(
                    f"unknown-type tensor trailing bytes: {label} span={spans[id(trailing)]} "
                    f"> predicted~{math.floor(density_high * trailing.elements) + pad}"
                )
                return None
        return (density_low + density_high) / 2

    def effective_bytes(self, t: TensorInfo) -> int | None:
        """Payload size: the block table for known types, the inferred span for unknown ones."""
        exact = t.expected_bytes()
        if exact is not None:
            return exact
        return t.inferred_bytes

    def inferred_type_notes(self) -> list[str]:
        """One human-readable note per unknown type whose geometry was inferred."""
        notes: list[str] = []
        for geom in self.inferred_types:
            note = (
                f"未知の量子化型 {geom.type_name} をオフセット構造から動的推論 "
                f"({geom.tensor_count} 本, 約 {geom.bits_per_weight:.2f} bpw"
            )
            if geom.block_elems is not None:
                note += f", ブロック {geom.block_elems} 要素 / {geom.block_bytes} B"
            notes.append(note + ")")
        return notes

    def tensor_byte_range(self, t: TensorInfo) -> tuple[int, int] | None:
        nbytes = self.effective_bytes(t)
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
                # 未知型の失敗理由は推論側が具体的に記録している。既知型で割り切れないのは型表との矛盾。
                if t.type_name in BLOCK_GEOMETRY:
                    issues.append(f"unmapped geometry: {t.name} ({t.type_name})")
                continue
            _start, end = rng
            if end > self.file_size:
                issues.append(f"tensor past EOF: {t.name} end={end} size={self.file_size}")
        issues.extend(self._inference_issues)
        if empty_names >= max(3, len(self.tensors) // 4):
            issues.append(f"suspect corrupt header: {empty_names} tensors with empty names")
        suffix = self.path.suffix.lower()
        if suffix in (".part", ".tmp", ".download") or self.path.name.lower().endswith(".gguf.part"):
            issues.append("incomplete download extension (.part)")
        return issues

    def overlap_warnings(self) -> list[str]:
        """Report tensor byte spans that run into the next tensor.

        A real GGUF packs tensors back to back, so an overlap means either a
        block-geometry table entry is wrong or the header lies. Same-offset
        pairs are already reported by ``validate_bounds`` as duplicates.

        Returns:
            Up to ``_MAX_OVERLAP_WARNINGS`` messages plus a count line when
            more overlaps exist. Empty when spans are disjoint.
        """
        spans: list[tuple[int, int, str]] = []
        for t in self.tensors:
            rng = self.tensor_byte_range(t)
            if rng is not None and rng[1] > rng[0]:
                spans.append((rng[0], rng[1], t.name))
        spans.sort()
        warnings: list[str] = []
        total = 0
        for (start, end, name), (next_start, _next_end, next_name) in itertools.pairwise(spans):
            if next_start >= end or next_start == start:
                continue
            total += 1
            if len(warnings) < _MAX_OVERLAP_WARNINGS:
                warnings.append(
                    f"tensor overlap: {name} end={end} runs {end - next_start} bytes into {next_name}"
                )
        if total > len(warnings):
            warnings.append(f"tensor overlap: {total - len(warnings)} more overlapping spans")
        return warnings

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

    def read_tensor_slice(
        self, mm: mmap.mmap, t: TensorInfo, byte_offset: int, byte_len: int
    ) -> bytes | None:
        """Copy ``byte_len`` bytes from ``byte_offset`` within a tensor payload.

        Args:
            mm: Read-only mapping of the GGUF file.
            t: Tensor index entry.
            byte_offset: Offset from the start of the tensor data (>= 0).
            byte_len: Number of bytes to copy (>= 0).

        Returns:
            Slice bytes, or None when the span is invalid or past EOF.
        """
        if byte_offset < 0 or byte_len < 0:
            return None
        rng = self._mapped_range(mm, t)
        if rng is None:
            return None
        start, end = rng
        span = end - start
        if byte_offset > span:
            return None
        slice_end = byte_offset + byte_len
        if slice_end > span:
            return None
        return mm[start + byte_offset : start + slice_end]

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

    def blake2b_tensor_stream(
        self,
        fh: BinaryIO,
        t: TensorInfo,
        *,
        cancel: Callable[[], bool] | None = None,
        on_chunk: Callable[[int], None] | None = None,
    ) -> str | None:
        """Hash one tensor with 4MiB reads instead of mmap page faults.

        Same digest as ``blake2b_tensor``. Used for full-file Stage 2 so a
        51GB GGUF does not pull every touched page into the working set.

        Args:
            fh: Binary handle on the same file this header was read from.
            t: Tensor index entry.
            cancel: Polled before each chunk. It may raise ``InterruptedError``.
            on_chunk: Called with each chunk length. It may raise to abort.

        Returns:
            Hex digest, or None for unknown geometry, a past-EOF span, or a short read.
        """
        rng = self.tensor_byte_range(t)
        if rng is None:
            return None
        start, end = rng
        if start < 0 or end > self.file_size or start > end:
            return None
        return blake2b_streaming(fh, start, end, cancel=cancel, on_chunk=on_chunk)

    def by_type(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def find(self, needle: str) -> list[TensorInfo]:
        return [t for t in self.tensors if needle in t.name]