from __future__ import annotations

import mmap
import re
import struct
from pathlib import Path

from model_genome.guard.jinja_scan import scan_chat_template
from model_genome.guard.pickle_scan import (
    MAX_ZIP_ENTRIES,
    MAX_ZIP_DECOMPRESSED_AGG,
    MAX_ZIP_PICKLE_BYTES,
    PickleScanResult,
    scan_pickle_bytes,
    scan_zip_pickles,
)
from model_genome.guard.safetensors_scan import scan_safetensors_header
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.parsers.shard_set import ShardSet, open_shard_set
from model_genome.schema.report import InspectionScopeArea, SecurityAssessment

_SAFETENSORS_HEADER_CAP = 16 * 1024 * 1024
_PICKLE_SCAN_CAP = 4 * 1024 * 1024
_FORMAT_PROBE_CAP = 256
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


def _push_scope(scope: list[InspectionScopeArea] | None, entry: InspectionScopeArea) -> None:
    if scope is not None:
        scope.append(entry)


def _pickle_scan_incomplete(pr: PickleScanResult) -> bool:
    return bool(
        pr.zip_unreadable
        or pr.opcode_budget_hit
        or pr.parse_error
        or pr.segment_parse_interrupted
        or pr.decompression_budget_hit
        or pr.zip_entry_cap_exceeded
        or pr.member_byte_cap_hits
        or pr.member_opcode_budget_hits
        or pr.member_parse_errors
        or pr.unparsed_tail_bytes
    )


def pickle_scope_incomplete(entry: InspectionScopeArea | None) -> bool:
    """True when pickle/ZIP static scan did not finish with ``complete`` coverage."""
    if entry is None:
        return False
    return entry.area == "pickle_zip" and entry.state in ("partial", "not_checked")


def build_pickle_zip_scope(
    pr: PickleScanResult,
    *,
    prefix_capped: bool = False,
    prefix_cap: int | None = None,
    file_size: int | None = None,
) -> InspectionScopeArea:
    """Map a :class:`PickleScanResult` to ``inspection_scope.pickle_zip``."""
    reasons: list[str] = []

    if pr.zip_unreadable:
        return InspectionScopeArea(
            area="pickle_zip",
            state="not_checked",
            checked=0,
            total=pr.zip_pkl_members_total,
            unit="zip_member",
            reasons=["zip_unreadable"][:8],
        )

    if pr.zip_entries_total is not None:
        checked = pr.zip_pkl_members_scanned
        total = pr.zip_pkl_members_total
        unit = "zip_member"
        if pr.zip_entry_cap_exceeded:
            reasons.append(
                f"zip_entry_cap {MAX_ZIP_ENTRIES} of {pr.zip_entries_total} entries"
            )
        if pr.decompression_budget_hit:
            reasons.append(f"decompression_agg_cap {MAX_ZIP_DECOMPRESSED_AGG}")
        if pr.member_byte_cap_hits:
            reasons.append(f"member_byte_cap {MAX_ZIP_PICKLE_BYTES} ({pr.member_byte_cap_hits} member(s))")
        if pr.member_opcode_budget_hits:
            reasons.append(f"member_opcode_budget ({pr.member_opcode_budget_hits} member(s))")
        if pr.member_parse_errors:
            reasons.append(f"member_parse_error ({pr.member_parse_errors} member(s))")
        if checked == 0 and total == 0 and pr.zip_entry_cap_exceeded:
            unit = "zip_entry"
            checked = pr.zip_entries_scanned
            total = pr.zip_entries_total
        state = "complete"
        if _pickle_scan_incomplete(pr) or (total is not None and checked < total):
            state = "partial" if checked or pr.zip_entry_cap_exceeded else "not_checked"
        if checked == 0 and total == 0 and not pr.zip_entry_cap_exceeded:
            state = "not_checked"
            reasons.append("no_pickle_members")
        return InspectionScopeArea(
            area="pickle_zip",
            state=state,
            checked=checked,
            total=total,
            unit=unit,
            reasons=reasons[:8],
        )

    checked = pr.bytes_scanned
    total = file_size if file_size is not None else pr.bytes_available
    unit = "byte"
    if prefix_capped and file_size is not None and prefix_cap is not None and file_size > prefix_cap:
        reasons.append(f"file_prefix_cap {prefix_cap} of {file_size} bytes")
    if pr.opcode_budget_hit:
        reasons.append(f"opcode_budget ({pr.opcodes_scanned} ops)")
    if pr.parse_error:
        reasons.append("parse_error")
    if pr.segment_parse_interrupted:
        reasons.append("segment_parse_interrupted")
    if pr.unparsed_tail_bytes:
        reasons.append(f"unparsed_tail_bytes {pr.unparsed_tail_bytes}")
    state = "complete"
    tail_ok = pr.trailing_non_pickle and pr.unparsed_tail_bytes == 0
    bytes_full = checked >= (total or 0) or tail_ok
    if _pickle_scan_incomplete(pr) or not bytes_full:
        state = "partial" if pr.pickles or pr.bytes_scanned else "not_checked"
    return InspectionScopeArea(
        area="pickle_zip",
        state=state,
        checked=checked,
        total=total,
        unit=unit,
        reasons=reasons[:8],
    )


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


def _pickle_assessment(pr: PickleScanResult, scope_entry: InspectionScopeArea | None) -> SecurityAssessment:
    if pr.signal_hits:
        return SecurityAssessment.malicious_opcode_detected
    if _pickle_scan_incomplete(pr) or pickle_scope_incomplete(scope_entry):
        return SecurityAssessment.inconclusive
    return SecurityAssessment.no_known_indicators


def run_security_guard(
    path: Path,
    mm: mmap.mmap | None,
    *,
    shard_set: ShardSet | None = None,
    scope: list[InspectionScopeArea] | None = None,
) -> tuple[SecurityAssessment, list[str]]:
    """Zero-execution security checks for one model file (or its whole shard set).

    Args:
        path: Selected file.
        mm: Unused mapping kept for the public signature.
        shard_set: Pre-parsed shard set for a GGUF. Parsed here when omitted.
        scope: Optional list that receives ``file_format`` and ``pickle_zip`` scope rows.

    Returns:
        Assessment and evidence notes.
    """
    notes: list[str] = []
    file_size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(256)
    fmt = detect_format(path, head)
    probe_total = min(file_size, _FORMAT_PROBE_CAP)
    probe_checked = len(head)
    fmt_reasons = [f"detected={fmt}"]
    if file_size > _FORMAT_PROBE_CAP:
        fmt_reasons.append(f"header_probe_limited_{_FORMAT_PROBE_CAP}_of_{file_size}_bytes")
    if fmt == "unknown":
        fmt_reasons.append("format not recognized from header probe")
        fmt_state = "partial"
    else:
        fmt_state = "complete" if probe_checked >= probe_total else "partial"
    _push_scope(
        scope,
        InspectionScopeArea(
            area="file_format",
            state=fmt_state,
            checked=probe_checked,
            total=probe_total,
            unit="byte",
            reasons=fmt_reasons[:8],
        ),
    )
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
        blob = _read_prefix(path, _PICKLE_SCAN_CAP)
        pr = scan_pickle_bytes(blob)
        scope_entry = build_pickle_zip_scope(
            pr,
            prefix_capped=file_size > _PICKLE_SCAN_CAP,
            prefix_cap=_PICKLE_SCAN_CAP,
            file_size=file_size,
        )
        _push_scope(scope, scope_entry)
        assessment = _pickle_assessment(pr, scope_entry)
        if assessment == SecurityAssessment.malicious_opcode_detected:
            return assessment, pr.signal_hits + pr.notes
        if assessment == SecurityAssessment.inconclusive:
            detail = [pr.parse_error] if pr.parse_error else []
            return assessment, detail + pr.notes + ["pickle scan inconclusive"]
        return SecurityAssessment.no_known_indicators, pr.notes
    if fmt == "pickle_legacy":
        blob = _read_prefix(path, _PICKLE_SCAN_CAP)
        pr = scan_pickle_bytes(blob)
        scope_entry = build_pickle_zip_scope(
            pr,
            prefix_capped=file_size > _PICKLE_SCAN_CAP,
            prefix_cap=_PICKLE_SCAN_CAP,
            file_size=file_size,
        )
        _push_scope(scope, scope_entry)
        assessment = _pickle_assessment(pr, scope_entry)
        if assessment == SecurityAssessment.malicious_opcode_detected:
            return assessment, pr.signal_hits + pr.notes
        if assessment == SecurityAssessment.inconclusive:
            probe = f"legacy pickle probe: {pr.parse_error}" if pr.parse_error else "legacy pickle scan inconclusive"
            return assessment, [probe, *pr.notes]
        return SecurityAssessment.no_known_indicators, ["protocol 0/1 pickle scanned", *pr.notes]
    if fmt == "zip_like":
        zr = scan_zip_pickles(path)
        scope_entry = build_pickle_zip_scope(zr)
        _push_scope(scope, scope_entry)
        assessment = _pickle_assessment(zr, scope_entry)
        if assessment == SecurityAssessment.malicious_opcode_detected:
            return assessment, zr.signal_hits + zr.notes
        if zr.zip_unreadable:
            return SecurityAssessment.inconclusive, [f"unsupported format hint: {fmt}", *zr.notes]
        if assessment == SecurityAssessment.inconclusive:
            return assessment, [*zr.notes, "zip pickle scan inconclusive"]
        if zr.pickles:
            return SecurityAssessment.no_known_indicators, [f"zip: {zr.pickles} pickle member(s) scanned", *zr.notes]
        return SecurityAssessment.inconclusive, [f"unsupported format hint: {fmt}", *zr.notes]
    if head[:4] != b"GGUF" and path.suffix.lower() in (".gguf", ".safetensors"):
        return SecurityAssessment.structure_anomaly, ["magic byte mismatch (extension spoof)"]
    return SecurityAssessment.inconclusive, [f"unsupported format hint: {fmt}"]