from __future__ import annotations

import mmap
import re
import struct
from pathlib import Path

from model_genome.guard.jinja_scan import scan_chat_template
from model_genome.guard.pickle_scan import scan_pickle_bytes, scan_zip_pickles
from model_genome.guard.safetensors_scan import scan_safetensors_header
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.parsers.shard_set import ShardSet, open_shard_set
from model_genome.schema.report import SecurityAssessment

_SAFETENSORS_HEADER_CAP = 16 * 1024 * 1024
_PICKLE_SCAN_CAP = 4 * 1024 * 1024
_PICKLE_SUFFIXES = frozenset({".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".joblib"})
# protocol 0/1 の pickle は PROTO を持たない。先頭に来うるオペコード（MARK / GLOBAL / 空コンテナ / 定数）。
_LEGACY_PICKLE_FIRST = frozenset(b"(c]})KJINldSVXFGi")
# 拡張子に関係なく、テキスト GLOBAL で始まる典型的な protocol 0 ペイロード（cos\nsystem\n 等）。
_PROTO0_GLOBAL_RE = re.compile(rb"^c[A-Za-z_][\w.]*\n[A-Za-z_]\w*\n")
_CHAT_TEMPLATE_KEY = "tokenizer.chat_template"


def _header_opens_json(head: bytes) -> bool:
    """Safetensors JSON 開始。``head[8:12] == b'{'`` は長さが違い常に False。"""
    if len(head) >= 9 and head[8:9] == b"{":
        return True
    return head[8:12].lstrip().startswith(b"{")


def _looks_like_legacy_pickle(path: Path, head: bytes) -> bool:
    if _PROTO0_GLOBAL_RE.match(head):
        return True
    return path.suffix.lower() in _PICKLE_SUFFIXES and bool(head) and head[0] in _LEGACY_PICKLE_FIRST


def detect_format(path: Path, head: bytes) -> str:
    if head[:4] == b"GGUF":
        return "gguf"
    # 4 バイトのマジックは 4 バイトで比べる（head[:8] との比較は常に False で ZIP を素通ししていた）。
    if head[:4] == b"PK\x03\x04":
        return "zip_like"
    if len(head) >= 8:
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
    if _looks_like_legacy_pickle(path, head):
        return "pickle_legacy"
    return "unknown"


def _template_findings(gf: GGUFFile) -> list[str]:
    """Scan ``tokenizer.chat_template`` and every named ``tokenizer.chat_template.<name>``."""
    findings: list[str] = []
    for key, value in gf.metadata.items():
        if key != _CHAT_TEMPLATE_KEY and not key.startswith(_CHAT_TEMPLATE_KEY + "."):
            continue
        if not isinstance(value, str):
            continue
        result = scan_chat_template(value)
        if not result.ok:
            label = "" if key == _CHAT_TEMPLATE_KEY else f"[{key}] "
            findings.extend(f"{label}{finding}" for finding in result.findings)
    return findings


def _gguf_assessment(path: Path, shard_set: ShardSet | None) -> tuple[SecurityAssessment, list[str]]:
    shards = shard_set if shard_set is not None else open_shard_set(path)
    selected_error = next(
        (msg for p, msg in shards.errors.items() if p.resolve() == path.resolve()), None
    )
    if selected_error is not None:
        return SecurityAssessment.structure_anomaly, [selected_error]
    notes: list[str] = []
    issues: list[str] = []
    template_bad = False
    selected = path.resolve()
    for member in shards.members:
        prefix = "" if member.path.resolve() == selected else f"[{member.path.name}] "
        gf = member.gf
        # 重なりは型表の誤りでも起きる。判定は変えず、警告として notes にだけ残す。
        notes.extend(prefix + note for note in gf.overlap_warnings())
        notes.extend(prefix + note for note in gf.inferred_type_notes())
        findings = _template_findings(gf)
        if findings:
            notes.extend(prefix + finding for finding in findings)
            template_bad = True
        issues.extend(prefix + issue for issue in gf.validate_bounds())
    # 兄弟シャードが壊れていればモデル全体を読み込めない。構造異常として扱う。
    issues.extend(f"[{p.name}] shard unreadable: {msg}" for p, msg in shards.errors.items())
    notes.extend(f"missing shard: {p.name}" for p in shards.missing)
    if issues:
        notes.extend(issues)
        return SecurityAssessment.structure_anomaly, notes
    if template_bad:
        return SecurityAssessment.template_anomaly, notes
    return SecurityAssessment.no_known_indicators, notes


def _read_prefix(path: Path, cap: int) -> bytes:
    with path.open("rb") as f:
        return f.read(min(path.stat().st_size, cap))


def run_security_guard(
    path: Path, mm: mmap.mmap | None, *, shard_set: ShardSet | None = None
) -> tuple[SecurityAssessment, list[str]]:
    """Zero-execution security checks for one model file (or its whole shard set).

    Args:
        path: Selected file.
        mm: Unused mapping kept for the public signature.
        shard_set: Pre-parsed shard set for a GGUF. Parsed here when omitted.

    Returns:
        Assessment and evidence notes.
    """
    notes: list[str] = []
    with path.open("rb") as f:
        head = f.read(256)
    fmt = detect_format(path, head)
    if fmt == "gguf":
        return _gguf_assessment(path, shard_set)
    if fmt == "safetensors":
        # 大規模モデルのヘッダは 512KiB を超える。pipeline と同じ 16MiB 上限で読む。
        hdr = _read_prefix(path, 8 + _SAFETENSORS_HEADER_CAP)
        sr = scan_safetensors_header(hdr, path.stat().st_size, max_header=_SAFETENSORS_HEADER_CAP)
        if not sr.ok:
            return SecurityAssessment.structure_anomaly, sr.issues
        return SecurityAssessment.no_known_indicators, notes
    if fmt == "pickle":
        pr = scan_pickle_bytes(_read_prefix(path, _PICKLE_SCAN_CAP))
        if not pr.ok:
            return SecurityAssessment.malicious_opcode_detected, pr.hits + pr.notes
        return SecurityAssessment.no_known_indicators, pr.notes
    if fmt == "pickle_legacy":
        pr = scan_pickle_bytes(_read_prefix(path, _PICKLE_SCAN_CAP))
        real_hits = [hit for hit in pr.hits if hit != pr.parse_error]
        if real_hits:
            return SecurityAssessment.malicious_opcode_detected, pr.hits + pr.notes
        if pr.parse_error:
            # 拡張子と先頭 1 バイトからの推定なので、読めなければ pickle ではなかった可能性が高い。
            return SecurityAssessment.inconclusive, [f"legacy pickle probe: {pr.parse_error}"]
        return SecurityAssessment.no_known_indicators, ["protocol 0/1 pickle scanned", *pr.notes]
    if fmt == "zip_like":
        zr = scan_zip_pickles(path)
        if zr.hits:
            return SecurityAssessment.malicious_opcode_detected, zr.hits + zr.notes
        if zr.pickles:
            return SecurityAssessment.no_known_indicators, [f"zip: {zr.pickles} pickle member(s) scanned", *zr.notes]
        return SecurityAssessment.inconclusive, [f"unsupported format hint: {fmt}", *zr.notes]
    if head[:4] != b"GGUF" and path.suffix.lower() in (".gguf", ".safetensors"):
        return SecurityAssessment.structure_anomaly, ["magic byte mismatch (extension spoof)"]
    return SecurityAssessment.inconclusive, [f"unsupported format hint: {fmt}"]
