"""Static pickle opcode scan. Nothing is ever unpickled or imported."""
from __future__ import annotations

import io
import pickletools
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

# 呼び出し可能オブジェクトを取り出す・呼ぶ・状態を流し込むオペコード。
DANGEROUS_OPCODES = frozenset(
    {
        "GLOBAL",
        "INST",
        "OBJ",
        "NEWOBJ",
        "NEWOBJ_EX",
        "STACK_GLOBAL",
        "REDUCE",
        "BUILD",
    }
)

# モジュール境界で照合する（"os" が "container" や "cosine" に部分一致しないように）。
DANGEROUS_MODULE_ROOTS = frozenset(
    {
        "os", "posix", "nt", "subprocess", "sys", "builtins", "__builtin__", "importlib", "runpy",
        "shutil", "socket", "pty", "ctypes", "pickle", "_pickle", "marshal", "webbrowser", "code",
        "codeop", "commands", "platform", "multiprocessing", "asyncio", "http", "urllib", "requests",
        "signal", "tempfile", "pathlib", "io", "operator", "functools", "types", "inspect", "pdb",
    }
)
DANGEROUS_NAMES = frozenset(
    {"eval", "exec", "execfile", "compile", "system", "popen", "getattr", "setattr", "delattr",
     "__import__", "open", "apply", "spawnl", "spawnv", "startfile", "run", "call", "check_output"}
)

_TORCH_STORAGES = (
    "Float", "Double", "Half", "BFloat16", "Long", "Int", "Short", "Char", "Byte", "Bool",
    "ComplexFloat", "ComplexDouble", "QUInt8", "QInt8", "QInt32", "QUInt4x2", "QUInt2x4",
)
_TORCH_DTYPES = (
    "float32", "float", "float16", "half", "bfloat16", "float64", "double", "int8", "uint8",
    "int16", "short", "int32", "int", "int64", "long", "bool", "complex64", "complex128",
    "float8_e4m3fn", "float8_e5m2",
)
_SAFE_BUILTIN_TYPES = ("set", "frozenset", "bytearray", "bytes", "slice", "complex", "range",
                       "int", "float", "str", "list", "dict", "tuple", "bool", "object")

# PyTorch / NumPy の state_dict が使う再構築関数と値型だけ。任意クラスの構築はすべて検出対象。
SAFE_GLOBALS = frozenset(
    {
        "collections.OrderedDict",
        "collections.defaultdict",
        "torch._utils._rebuild_tensor",
        "torch._utils._rebuild_tensor_v2",
        "torch._utils._rebuild_tensor_v3",
        "torch._utils._rebuild_parameter",
        "torch._utils._rebuild_parameter_with_state",
        "torch._utils._rebuild_qtensor",
        "torch._utils._rebuild_sparse_tensor",
        "torch._utils._rebuild_nested_tensor",
        "torch._utils._rebuild_meta_tensor_no_storage",
        "torch._utils._rebuild_wrapper_subclass",
        "torch._utils._rebuild_device_tensor_from_numpy",
        "torch._tensor._rebuild_from_type_v2",
        "torch.UntypedStorage",
        "torch.storage.UntypedStorage",
        "torch.storage.TypedStorage",
        "torch.device",
        "torch.Size",
        "torch.strided",
        "torch.sparse_coo",
        "torch.per_tensor_affine",
        "torch.contiguous_format",
        "torch.channels_last",
        "torch.preserve_format",
        "numpy.core.multiarray._reconstruct",
        "numpy._core.multiarray._reconstruct",
        "numpy.core.multiarray.scalar",
        "numpy._core.multiarray.scalar",
        "numpy.ndarray",
        "numpy.dtype",
        "_codecs.encode",
        "copyreg._reconstructor",
        "copy_reg._reconstructor",
        *(f"torch.{name}Storage" for name in _TORCH_STORAGES),
        *(f"torch.{name}" for name in _TORCH_DTYPES),
        *(f"builtins.{name}" for name in _SAFE_BUILTIN_TYPES),
        *(f"__builtin__.{name}" for name in _SAFE_BUILTIN_TYPES),
    }
)

_STRING_OPS = frozenset(
    {"STRING", "BINSTRING", "SHORT_BINSTRING", "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8"}
)
_MEMO_PUT_OPS = frozenset({"PUT", "BINPUT", "LONG_BINPUT"})
_MEMO_GET_OPS = frozenset({"GET", "BINGET", "LONG_BINGET"})
_EXT_OPS = frozenset({"EXT1", "EXT2", "EXT4"})
# 値をスタックに積まないオペコード。STACK_GLOBAL の直前 2 値を追うときに数えない。
_NO_PUSH_OPS = frozenset({"PROTO", "FRAME", "MEMOIZE", "STOP", "POP", "POP_MARK"}) | _MEMO_PUT_OPS

MAX_ZIP_ENTRIES = 4096
MAX_ZIP_PICKLE_BYTES = 64 * 1024 * 1024
# メンバー読み取り時の展開サイズ合計上限（zip 内の圧縮爆弾対策）。
MAX_ZIP_DECOMPRESSED_AGG = 256 * 1024 * 1024


@dataclass
class PickleScanResult:
    ok: bool
    hits: list[str]
    signal_hits: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    pickles: int = 0
    # 先頭の pickle がオペコード列として読めなかった理由。形式推定が外れたファイルの判定に使う。
    parse_error: str | None = None
    bytes_scanned: int = 0
    bytes_available: int = 0
    opcodes_scanned: int = 0
    opcode_budget_hit: bool = False
    zip_entries_total: int | None = None
    zip_entries_scanned: int = 0
    zip_pkl_members_total: int | None = None
    zip_pkl_members_scanned: int = 0
    zip_unreadable: bool = False
    decompression_budget_hit: bool = False
    zip_entry_cap_exceeded: bool = False
    segment_parse_interrupted: bool = False
    trailing_non_pickle: bool = False
    member_byte_cap_hits: int = 0
    member_opcode_budget_hits: int = 0
    member_parse_errors: int = 0
    unparsed_tail_bytes: int = 0


def classify_global(module: str, name: str) -> str | None:
    """Return a hit message for a global reference, or ``None`` when it is allowlisted."""
    qualified = f"{module}.{name}"
    if qualified in SAFE_GLOBALS:
        return None
    root = module.split(".", 1)[0]
    if root in DANGEROUS_MODULE_ROOTS or name in DANGEROUS_NAMES:
        return f"dangerous global {qualified}"
    return f"non-allowlisted global {qualified}"


_PROTO_MAGIC = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
_LEGACY_FIRST = frozenset(b"(c]})KJINldSVXFGi")


def _looks_like_pickle_start(chunk: bytes) -> bool:
    """True when bytes plausibly start another pickle (not raw tensor storage)."""
    trimmed = chunk.lstrip(b"\x00")
    if not trimmed:
        return False
    if trimmed[:2] in _PROTO_MAGIC:
        return True
    return trimmed[0] in _LEGACY_FIRST


def _split_global_arg(arg: object) -> tuple[str, str] | None:
    if not isinstance(arg, str):
        return None
    parts = arg.split(" ", 1)
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


class _SegmentScanner:
    """Walk one pickle's opcodes, tracking just enough stack to resolve STACK_GLOBAL operands."""

    def __init__(self) -> None:
        self.hits: list[str] = []
        self.recent: list[object] = []
        self.memo: dict[int, object] = {}
        self.ops = 0

    def feed(self, name: str, arg: object) -> None:
        self.ops += 1
        if name in ("GLOBAL", "INST"):
            pair = _split_global_arg(arg)
            hit = classify_global(*pair) if pair else f"{name} unparsable argument {arg!r}"
            if hit:
                self.hits.append(f"{name} {hit}")
            self.recent.append(None)
        elif name == "STACK_GLOBAL":
            module = self.recent[-2] if len(self.recent) >= 2 else None
            attr = self.recent[-1] if self.recent else None
            if isinstance(module, str) and isinstance(attr, str):
                hit = classify_global(module, attr)
                if hit:
                    self.hits.append(f"STACK_GLOBAL {hit}")
            else:
                # 名前を静的に解決できない STACK_GLOBAL は安全と断定できない。
                self.hits.append("STACK_GLOBAL with unresolved module/name operands")
            del self.recent[-2:]
            self.recent.append(None)
        elif name in _EXT_OPS:
            self.hits.append(f"{name} copyreg extension-registry global (code {arg!r})")
            self.recent.append(None)
        elif name in _STRING_OPS:
            self.recent.append(arg.decode("latin-1") if isinstance(arg, bytes) else arg)
        elif name in _MEMO_PUT_OPS:
            if isinstance(arg, int):
                self.memo[arg] = self.recent[-1] if self.recent else None
        elif name == "MEMOIZE":
            self.memo[len(self.memo)] = self.recent[-1] if self.recent else None
        elif name in _MEMO_GET_OPS:
            self.recent.append(self.memo.get(arg) if isinstance(arg, int) else None)
        elif name not in _NO_PUSH_OPS:
            self.recent.append(None)
        if len(self.recent) > 64:
            del self.recent[:-8]


def scan_pickle_bytes(data: bytes, *, max_ops: int = 50_000) -> PickleScanResult:
    """Scan every pickle concatenated in ``data`` without unpickling.

    Every global reference (``GLOBAL`` / ``INST`` / ``STACK_GLOBAL`` / ``EXT*``)
    must be on ``SAFE_GLOBALS``; that is the only way a pickle can obtain a
    callable for ``REDUCE`` / ``BUILD`` / ``NEWOBJ*`` / ``OBJ``. Scanning
    continues after each ``STOP`` (legacy ``torch.save`` writes several pickles
    back to back). Bytes after the first pickle that do not form a complete
    pickle (raw tensor storage) end the scan with a note instead of a hit.

    Args:
        data: Raw bytes (a capped prefix of the file is fine).
        max_ops: Opcode budget across all pickles.

    Returns:
        ``ok`` is False when any hit is found or the first pickle cannot be parsed.
    """
    signal_hits: list[str] = []
    notes: list[str] = []
    parse_error: str | None = None
    stream = io.BytesIO(data)
    total = len(data)
    pickles = 0
    op_count = 0
    opcode_budget_hit = False
    segment_parse_interrupted = False
    trailing_non_pickle = False
    while stream.tell() < total and op_count <= max_ops:
        start = stream.tell()
        if not data[start : start + 4096].strip(b"\x00"):
            break
        segment = _SegmentScanner()
        try:
            for op, arg, _pos in pickletools.genops(stream):
                segment.feed(op.name, arg)
                if op_count + segment.ops > max_ops:
                    opcode_budget_hit = True
                    break
        except Exception as exc:  # noqa: BLE001 — pickletools は ValueError 以外も投げる。形式プローブのみ。
            remainder = data[start:]
            if pickles == 0:
                parse_error = f"pickle parse error at offset {start}: {exc}"
                signal_hits.extend(segment.hits)
            elif _looks_like_pickle_start(remainder):
                parse_error = f"pickle parse error at offset {start}: {exc}"
                segment_parse_interrupted = True
                signal_hits.extend(f"pickle#{pickles + 1}: {hit}" for hit in segment.hits)
            else:
                trailing_non_pickle = True
                notes.append(f"pickle scan stopped at offset {start}: trailing non-pickle data")
            break
        op_count += segment.ops
        pickles += 1
        for hit in segment.hits:
            signal_hits.append(f"pickle#{pickles}: {hit}" if pickles > 1 else hit)
        if opcode_budget_hit:
            break
    if op_count > max_ops:
        opcode_budget_hit = True
        notes.append(f"opcode count exceeds budget {max_ops}")
    bytes_scanned = stream.tell()
    unparsed_tail = 0
    if bytes_scanned < total and not trailing_non_pickle:
        unparsed_tail = total - bytes_scanned
    scan_incomplete = bool(
        opcode_budget_hit
        or parse_error
        or segment_parse_interrupted
        or unparsed_tail
    )
    ok = not signal_hits and not scan_incomplete
    return PickleScanResult(
        ok=ok,
        hits=list(signal_hits),
        signal_hits=signal_hits,
        notes=notes,
        pickles=pickles,
        parse_error=parse_error,
        bytes_scanned=bytes_scanned,
        bytes_available=total,
        opcodes_scanned=op_count,
        opcode_budget_hit=opcode_budget_hit,
        segment_parse_interrupted=segment_parse_interrupted,
        trailing_non_pickle=trailing_non_pickle,
        unparsed_tail_bytes=unparsed_tail,
    )


def scan_zip_pickles(
    path: Path,
    *,
    max_entries: int = MAX_ZIP_ENTRIES,
    max_entry_bytes: int = MAX_ZIP_PICKLE_BYTES,
    max_decompressed_agg: int = MAX_ZIP_DECOMPRESSED_AGG,
    max_ops: int = 50_000,
) -> PickleScanResult:
    """Scan ``*.pkl`` members of a ZIP container (PyTorch ``torch.save`` zip format).

    Members are read into memory with a size cap. Nothing is extracted to disk.

    Returns:
        Aggregated result; ``pickles`` counts the scanned ``.pkl`` members.
    """
    signal_hits: list[str] = []
    notes: list[str] = []
    scanned = 0
    zip_entries_total: int | None = None
    zip_entries_scanned = 0
    pkl_members_total = 0
    pkl_members_scanned = 0
    decompressed_agg = 0
    decompression_budget_hit = False
    zip_unreadable = False
    zip_entry_cap_exceeded = False
    member_byte_cap_hits = 0
    member_opcode_budget_hits = 0
    member_parse_errors = 0
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            zip_entries_total = len(infos)
            pkl_members_total = sum(
                1
                for info in infos
                if not info.is_dir() and info.filename.lower().endswith(".pkl")
            )
            zip_entry_cap_exceeded = len(infos) > max_entries
            if zip_entry_cap_exceeded:
                notes.append(f"zip entries {len(infos)} exceed cap {max_entries}; scanned the first {max_entries}")
            for info in infos[:max_entries]:
                zip_entries_scanned += 1
                if info.is_dir() or not info.filename.lower().endswith(".pkl"):
                    continue
                planned_read = min(int(info.file_size), max_entry_bytes) if info.file_size else max_entry_bytes
                if decompressed_agg + planned_read > max_decompressed_agg:
                    decompression_budget_hit = True
                    notes.append(
                        f"aggregate pickle read would exceed {max_decompressed_agg}; "
                        "stopped before next pickle member"
                    )
                    break
                with archive.open(info) as member:
                    blob = member.read(max_entry_bytes + 1)
                read_len = min(len(blob), max_entry_bytes)
                decompressed_agg += read_len
                if len(blob) > max_entry_bytes:
                    member_byte_cap_hits += 1
                    notes.append("zip pickle member exceeds per-member byte cap; scanned prefix only")
                    blob = blob[:max_entry_bytes]
                result = scan_pickle_bytes(blob, max_ops=max_ops)
                pkl_members_scanned += 1
                scanned += 1
                signal_hits.extend(f"{info.filename}: {hit}" for hit in result.signal_hits)
                notes.extend(f"{info.filename}: {note}" for note in result.notes)
                if result.parse_error or result.segment_parse_interrupted:
                    member_parse_errors += 1
                if result.opcode_budget_hit:
                    member_opcode_budget_hits += 1
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, NotImplementedError, RuntimeError) as exc:
        # 暗号化・未対応圧縮・壊れた ZIP は中身を読めない。安全とも危険とも言わない。
        zip_unreadable = True
        notes.append(f"zip container unreadable: {type(exc).__name__}: {exc}")
    zip_incomplete = bool(
        zip_unreadable
        or decompression_budget_hit
        or zip_entry_cap_exceeded
        or member_byte_cap_hits
        or member_opcode_budget_hits
        or member_parse_errors
        or (pkl_members_total is not None and pkl_members_scanned < pkl_members_total)
    )
    ok = not signal_hits and not zip_incomplete
    return PickleScanResult(
        ok=ok,
        hits=list(signal_hits),
        signal_hits=signal_hits,
        notes=notes,
        pickles=scanned,
        zip_entries_total=zip_entries_total,
        zip_entries_scanned=zip_entries_scanned,
        zip_pkl_members_total=pkl_members_total if zip_entries_total is not None else None,
        zip_pkl_members_scanned=pkl_members_scanned,
        zip_unreadable=zip_unreadable,
        decompression_budget_hit=decompression_budget_hit,
        zip_entry_cap_exceeded=zip_entry_cap_exceeded if zip_entries_total is not None else False,
        member_byte_cap_hits=member_byte_cap_hits if zip_entries_total is not None else 0,
        member_opcode_budget_hits=member_opcode_budget_hits if zip_entries_total is not None else 0,
        member_parse_errors=member_parse_errors if zip_entries_total is not None else 0,
        parse_error=None,
        opcode_budget_hit=member_opcode_budget_hits > 0 if zip_entries_total is not None else False,
        segment_parse_interrupted=member_parse_errors > 0 if zip_entries_total is not None else False,
    )