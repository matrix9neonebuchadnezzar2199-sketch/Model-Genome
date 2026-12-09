from __future__ import annotations

import io
import pickletools
import re
from dataclasses import dataclass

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

DANGEROUS_GLOBALS = re.compile(
    r"(os|posix|nt|subprocess|builtins|__builtin__|eval|exec|compile|system|popen)",
    re.IGNORECASE,
)


@dataclass
class PickleScanResult:
    ok: bool
    hits: list[str]


def scan_pickle_bytes(data: bytes, *, max_ops: int = 50_000) -> PickleScanResult:
    hits: list[str] = []
    try:
        ops = list(pickletools.genops(io.BytesIO(data)))
    except Exception as exc:  # noqa: BLE001 — format probe only
        return PickleScanResult(ok=False, hits=[f"pickle parse error: {exc}"])
    if len(ops) > max_ops:
        hits.append(f"opcode count {len(ops)} exceeds budget")
    for op, arg, _pos in ops:
        name = op.name
        if name in DANGEROUS_OPCODES:
            arg_s = repr(arg)
            if name == "GLOBAL" and isinstance(arg, str):
                if DANGEROUS_GLOBALS.search(arg):
                    hits.append(f"GLOBAL {arg}")
            elif name in ("REDUCE", "STACK_GLOBAL"):
                hits.append(f"{name} {arg_s}")
    return PickleScanResult(ok=len(hits) == 0, hits=hits)