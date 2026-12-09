from __future__ import annotations

import mmap
from pathlib import Path

from llm_dna.guard.jinja_scan import scan_chat_template
from llm_dna.guard.pickle_scan import scan_pickle_bytes
from llm_dna.guard.safetensors_scan import scan_safetensors_header
from llm_dna.parsers.gguf_reader import GGUFFile
from llm_dna.schema.report import SecurityAssessment

_SAFETENSORS_HEADER_CAP = 16 * 1024 * 1024


def _header_opens_json(head: bytes) -> bool:
    """Safetensors JSON 開始。``head[8:12] == b'{'`` は長さが違い常に False。"""
    if len(head) >= 9 and head[8:9] == b"{":
        return True
    return head[8:12].lstrip().startswith(b"{")


def detect_format(path: Path, head: bytes) -> str:
    if head[:4] == b"GGUF":
        return "gguf"
    if head[:8] == b"PK\x03\x04":
        return "zip_like"
    if len(head) >= 8:
        import struct

        try:
            (nlen,) = struct.unpack("<Q", head[:8])
            length_ok = 8 < nlen < 16_000_000
            named_safetensors = path.suffix.lower() == ".safetensors"
            if (named_safetensors or length_ok) and _header_opens_json(head):
                return "safetensors"
        except struct.error:
            pass
    if head[:2] in (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05"):
        return "pickle"
    return "unknown"


def run_security_guard(path: Path, mm: mmap.mmap | None) -> tuple[SecurityAssessment, list[str]]:
    notes: list[str] = []
    with path.open("rb") as f:
        head = f.read(256)
    fmt = detect_format(path, head)
    if fmt == "gguf":
        try:
            gf = GGUFFile(path)
        except ValueError as exc:
            return SecurityAssessment.structure_anomaly, [str(exc)]
        issues = gf.validate_bounds()
        # 重なりは型表の誤りでも起きる。判定は変えず、警告として notes にだけ残す。
        notes.extend(gf.overlap_warnings())
        notes.extend(gf.inferred_type_notes())
        tpl = gf.metadata.get("tokenizer.chat_template")
        template_bad = False
        if isinstance(tpl, str):
            jr = scan_chat_template(tpl)
            if not jr.ok:
                notes.extend(jr.findings)
                template_bad = True
        if issues:
            notes.extend(issues)
            return SecurityAssessment.structure_anomaly, notes
        if template_bad:
            return SecurityAssessment.template_anomaly, notes
        return SecurityAssessment.no_known_indicators, notes
    if fmt == "safetensors":
        # 大規模モデルのヘッダは 512KiB を超える。pipeline と同じ 16MiB 上限で読む。
        with path.open("rb") as f:
            hdr = f.read(min(path.stat().st_size, 8 + _SAFETENSORS_HEADER_CAP))
        sr = scan_safetensors_header(hdr, path.stat().st_size, max_header=_SAFETENSORS_HEADER_CAP)
        if not sr.ok:
            return SecurityAssessment.structure_anomaly, sr.issues
        return SecurityAssessment.no_known_indicators, notes
    if fmt == "pickle":
        with path.open("rb") as f:
            blob = f.read(min(path.stat().st_size, 4 * 1024 * 1024))
        pr = scan_pickle_bytes(blob)
        if not pr.ok:
            return SecurityAssessment.malicious_opcode_detected, pr.hits
        return SecurityAssessment.no_known_indicators, notes
    if head[:4] != b"GGUF" and path.suffix.lower() in (".gguf", ".safetensors"):
        return SecurityAssessment.structure_anomaly, ["magic byte mismatch (extension spoof)"]
    return SecurityAssessment.inconclusive, [f"unsupported format hint: {fmt}"]