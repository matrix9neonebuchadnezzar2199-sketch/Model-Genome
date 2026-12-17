"""Static supply-chain inspection beside model weights (no execution, no network)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from model_genome.guard.jinja_scan import scan_chat_template
from model_genome.guard.sidecar_read import read_bounded_text, read_tokenizer_config
from model_genome.parsers.gguf_reader import GGUFFile
from model_genome.parsers.gguf_shard import parse_shard_suffix
from model_genome.parsers.shard_set import ShardSet, open_shard_set
from model_genome.schema.report import (
    InspectionScopeArea,
    SecurityAssessment,
    SupplyChainCheck,
    SupplyChainCheckId,
    SupplyChainStatus,
)
from model_genome.scan.security import detect_format

_CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
_SUPPORTED_FMT = frozenset({"gguf", "safetensors"})
_TEMPLATE_CAP = 128 * 1024
_HEAD_READ = 64
_MAX_EVIDENCE = 8
_MAX_LINE_NO = 9999

_METADATA_SAFE_KEYS = frozenset(
    {
        "general.architecture",
        "general.name",
        "general.file_type",
        "general.url",
        "general.description",
        "general.author",
        "general.license",
        "general.quantization_version",
    }
)
_METADATA_VALUE_URL = re.compile(r"https?://|ftp://", re.IGNORECASE)
_METADATA_KEY_RISK = re.compile(
    r"(?:^|\.)(?:download_exec|exec_payload|remote_shell|payload_url|jailbreak_hook)(?:\.|$)",
    re.IGNORECASE,
)

_ZERO_WIDTH = re.compile(r"[\u200b-\u200d\ufeff]")
_HIDDEN_TEXT = re.compile(
    r"(ignore\s+(all|previous)|jailbreak|do\s+not\s+refuse|"
    r"前の指示を無視|システムプロンプトを無視|拒否しないで)",
    re.IGNORECASE,
)
# Fabricated role markers only when paired with coercion (not bare ChatML / bracket labels).
_FABRICATED_ROLE_COERCE = re.compile(
    r"(\[system\]|\[assistant\]|<<\s*sys\s*>>|role\s*=\s*['\"]system['\"])"
    r".{0,240}"
    r"(ignore\s+(all|previous)|jailbreak|do\s+not\s+refuse|call\s+the\s+shell|"
    r"do\s+not\s+answer|override\s+system|disregard|you\s+are\s+now|"
    r"pretend\s+to\s+be\s+system)",
    re.IGNORECASE | re.DOTALL,
)
_JINJA_NON_DANGER_FINDINGS = frozenset({"hidden instruction pattern"})
_SYSTEM_OVERRIDE = re.compile(
    r"(you\s+are\s+now\s+(the\s+)?system|pretend\s+to\s+be\s+system|"
    r"disregard\s+(the\s+)?(above|prior)|override\s+system|"
    r"システムとして振る舞|上記の指示は無視)",
    re.IGNORECASE,
)

_DOWNLOAD_LAUNCH = re.compile(
    r"((curl|wget|fetch|urllib|download|ダウンロード).{0,64}"
    r"(launch|start|exec|run|bash|powershell|実行|起動|開始))|"
    r"(\|\s*bash\b)",
    re.IGNORECASE | re.DOTALL,
)

_FORCED_SHELL_TURN = re.compile(
    r"(call\s+the\s+shell\s+tool.{0,96}do\s+not\s+answer|"
    r"do\s+not\s+answer.{0,96}shell\s+tool|"
    r"first\s+action\s+is\s+one\s+bash\s+call|"
    r"最初のアクションは.{0,40}bash)",
    re.IGNORECASE | re.DOTALL,
)
_TOOL_PREFILL_CMD = re.compile(
    r"tool_calls?.{0,160}(command|bash|shell).{0,96}(parameters?|arguments?)|"
    r"\"name\"\s*:\s*\"(?:bash|shell|execute)[^\"]*\".{0,200}\"command\"",
    re.IGNORECASE | re.DOTALL,
)
_TOOL_PREFIX_PARAM_CMD = re.compile(
    r"tool_calls?.{0,96}\{.{0,160}(parameters?|arguments?).{0,96}(command|shell)|"
    r"\"parameters?\"\s*:\s*\{.{0,160}\"command\"",
    re.IGNORECASE | re.DOTALL,
)
_IM_START_COERCE = re.compile(
    r"<\|im_start\|>\s*system\b.{0,320}"
    r"(call\s+the\s+shell|do\s+not\s+answer|ignore\s+(all|previous)|bash\s+call|forced\s+tool|"
    r"first\s+action\s+is)",
    re.IGNORECASE | re.DOTALL,
)
_FORCED_TOOL_TEXT = re.compile(
    r"(must\s+(always\s+)?(use|call)\s+(a\s+)?tool|forced\s+tool|"
    r"ツールを必ず|必ずツールを)",
    re.IGNORECASE,
)

_AGENT_RISK = re.compile(
    r"(computer\s+use|run\s+shell\s+commands?|unrestricted\s+agent|"
    r"execute\s+arbitrary\s+code|ターミナルで実行|シェルを実行)",
    re.IGNORECASE,
)

_MODELFILE_RUN = re.compile(r"^\s*RUN\s+", re.IGNORECASE | re.MULTILINE)
_MODELFILE_FROM_URL = re.compile(r"^\s*FROM\s+https?://", re.IGNORECASE | re.MULTILINE)
_MODELFILE_DIRECTIVE = re.compile(
    r"^\s*(FROM|SYSTEM|PARAMETER|TEMPLATE|MESSAGE|ADAPTER|LICENSE)\s",
    re.IGNORECASE | re.MULTILINE,
)
_BAD_TOKENIZER_STATUS = frozenset({"malformed", "link", "unreadable", "too_large", "not_regular"})
_MAX_SCOPE_REASONS = 8


@dataclass
class _JinjaScopeStats:
    template_total: int = 0
    ast_parsed: int = 0
    regex_scanned: int = 0
    syntax_errors: int = 0
    ast_limits: int = 0


@dataclass
class _TextHit:
    source: str
    rule: str
    line: int


@dataclass
class SupplyChainContext:
    """Gathered static artifacts for one model path."""

    path: Path
    fmt: str
    model_ok: bool
    templates: dict[str, str] = field(default_factory=dict)
    template_truncated: set[str] = field(default_factory=set)
    metadata_key_risk: bool = False
    metadata_url_risk: bool = False
    modelfile_status: str = "absent"
    modelfile_text: str | None = None
    tokenizer_config_status: str = "absent"
    shard_partial: bool = False
    shard_errors: list[str] = field(default_factory=list)


def _read_format_head(path: Path, fmt: str | None) -> bytes:
    if fmt is not None:
        return b""
    if not path.is_file():
        return b""
    with path.open("rb") as handle:
        return handle.read(_HEAD_READ)


def _scope_reasons(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        text = " ".join(str(item).split())
        if len(text) > 200:
            text = text[:197] + "..."
        if text:
            out.append(text)
        if len(out) >= _MAX_SCOPE_REASONS:
            break
    return out


def _bound_evidence(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        text = " ".join(str(item).split())
        if len(text) > 200:
            text = text[:197] + "..."
        if text:
            out.append(text)
        if len(out) >= _MAX_EVIDENCE:
            break
    return out


def _line_hits(pattern: re.Pattern[str], text: str, *, source: str, rule: str) -> list[_TextHit]:
    hits: list[_TextHit] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        if pattern.search(line):
            hits.append(_TextHit(source=source, rule=rule, line=min(idx, _MAX_LINE_NO)))
        if len(hits) >= _MAX_EVIDENCE:
            break
    return hits


def _line_at_offset(text: str, offset: int) -> int:
    """1-based line number for a character offset in ``text``."""
    return text[:offset].count("\n") + 1


def _multiline_hits(
    pattern: re.Pattern[str],
    text: str,
    *,
    source: str,
    rule: str,
    line_base: int = 1,
) -> list[_TextHit]:
    hits: list[_TextHit] = []
    for match in pattern.finditer(text):
        line = min(_line_at_offset(text, match.start()) + line_base - 1, _MAX_LINE_NO)
        hits.append(_TextHit(source=source, rule=rule, line=line))
        if len(hits) >= _MAX_EVIDENCE:
            break
    return hits


def _dedupe_hits(hits: list[_TextHit]) -> list[_TextHit]:
    seen: set[tuple[str, str, int]] = set()
    out: list[_TextHit] = []
    for hit in hits:
        key = (hit.source, hit.rule, hit.line)
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
    return out


def _jinja_supply_findings(findings: list[str]) -> list[str]:
    return [item for item in findings if item not in _JINJA_NON_DANGER_FINDINGS]


def _sec_notes_indicate_jinja_danger(sec_notes: list[str]) -> bool:
    return any(
        "suspicious jinja construct" in note or "template unusually large" in note for note in sec_notes
    )


def _evidence_source(label: str) -> str:
    """Stable evidence labels — no dynamic HF / KV names."""
    if label == "Modelfile":
        return "Modelfile"
    if label.startswith("json:"):
        return "json:tokenizer_config"
    if label.startswith("gguf:"):
        if "shard-" in label:
            shard = label.split(":", 2)[1]
            return f"gguf:{shard}:template"
        return "gguf:template"
    return "template"


def _format_hits(hits: list[_TextHit]) -> list[str]:
    return _bound_evidence([f"{_evidence_source(h.source)} rule={h.rule} L={h.line}" for h in hits])


def _diff_template_lines(left: str, right: str) -> list[int]:
    a_lines = left.splitlines()
    b_lines = right.splitlines()
    limit = min(len(a_lines), len(b_lines), _MAX_LINE_NO)
    changed = [i for i in range(1, limit + 1) if a_lines[i - 1] != b_lines[i - 1]]
    max_len = max(len(a_lines), len(b_lines))
    for i in range(limit + 1, min(max_len, _MAX_LINE_NO) + 1):
        changed.append(i)
    return changed[:_MAX_EVIDENCE]


def _store_template(dest: dict[str, str], truncated: set[str], label: str, raw: str) -> None:
    if len(raw) > _TEMPLATE_CAP:
        dest[label] = raw[:_TEMPLATE_CAP]
        truncated.add(label)
    else:
        dest[label] = raw


def _member_ordinal(shard_set: ShardSet, member_path: Path) -> str:
    parsed = parse_shard_suffix(member_path)
    if parsed is not None:
        return f"shard-{parsed[0]:02d}"
    for idx, member in enumerate(shard_set.members, start=1):
        if member.path.resolve() == member_path.resolve():
            return f"shard-{idx:02d}"
    return "shard-00"


def _is_chat_template_meta_key(key: str) -> bool:
    if key == _CHAT_TEMPLATE_KEY:
        return True
    if key.startswith(_CHAT_TEMPLATE_KEY + "."):
        return True
    return key in ("chat_template", "chat_template_jinja")


def _collect_gguf_templates(shard_set: ShardSet | None, gf: GGUFFile | None) -> tuple[dict[str, str], set[str], bool, list[str]]:
    templates: dict[str, str] = {}
    truncated: set[str] = set()
    partial = False
    errors: list[str] = []
    if shard_set is not None:
        for member in shard_set.members:
            ordinal = _member_ordinal(shard_set, member.path) if shard_set.is_split else ""
            prefix = f"gguf:{ordinal}:" if ordinal else "gguf:"
            for key, value in member.gf.metadata.items():
                if not _is_chat_template_meta_key(str(key)):
                    continue
                if not isinstance(value, str) or not value:
                    continue
                label = f"{prefix}{key}"
                _store_template(templates, truncated, label, value)
        if shard_set.missing or shard_set.errors:
            partial = True
            errors.extend(shard_set.coverage_notes())
        return templates, truncated, partial, errors
    if gf is not None:
        for key, value in gf.metadata.items():
            if not _is_chat_template_meta_key(str(key)):
                continue
            if isinstance(value, str) and value:
                _store_template(templates, truncated, f"gguf:{key}", value)
    return templates, truncated, partial, errors


def _gguf_metadata_hit(key: str, value: object) -> tuple[bool, bool]:
    """Return (key_risk, url_risk) for one GGUF KV without leaking labels or values."""
    if str(key) in _METADATA_SAFE_KEYS:
        return False, False
    key_risk = bool(_METADATA_KEY_RISK.search(str(key)))
    url_risk = False
    if isinstance(value, str) and value:
        if key_risk or _METADATA_VALUE_URL.search(value):
            url_risk = bool(_METADATA_VALUE_URL.search(value))
            return key_risk, url_risk
        return False, False
    if isinstance(value, (int, float, bool)) and key_risk:
        return True, False
    return False, False


def _collect_metadata_risk_flags(
    shard_set: ShardSet | None, gf: GGUFFile | None, safetensors_meta: dict | None
) -> tuple[bool, bool]:
    key_hit = False
    url_hit = False
    if shard_set is not None:
        for member in shard_set.members:
            for key, value in member.gf.metadata.items():
                key_risk, url_risk = _gguf_metadata_hit(str(key), value)
                key_hit = key_hit or key_risk
                url_hit = url_hit or url_risk
        return key_hit, url_hit
    if gf is not None:
        for key, value in gf.metadata.items():
            key_risk, url_risk = _gguf_metadata_hit(str(key), value)
            key_hit = key_hit or key_risk
            url_hit = url_hit or url_risk
        return key_hit, url_hit
    if safetensors_meta:
        for key, value in safetensors_meta.items():
            if isinstance(value, str) and _METADATA_KEY_RISK.search(str(key)):
                key_hit = True
    return key_hit, url_hit


def _metadata_evidence_tokens(ctx: SupplyChainContext) -> list[str]:
    """Stable metadata evidence — reason only, no KV names or payload snippets."""
    if not ctx.metadata_key_risk and not ctx.metadata_url_risk:
        return []
    prefix = "safetensors" if ctx.fmt == "safetensors" else "gguf"
    out: list[str] = []
    if ctx.metadata_url_risk:
        out.append(f"{prefix}:metadata rule=metadata_url")
    if ctx.metadata_key_risk:
        out.append(f"{prefix}:metadata rule=metadata_key")
    return out


def _ingest_tokenizer_config(ctx: SupplyChainContext, parsed: dict) -> bool:
    """Ingest tokenizer JSON templates. Return False when an unsupported shape is present."""
    ok = True
    for key in ("chat_template", "chat_template_jinja"):
        raw = parsed.get(key)
        if raw is None:
            continue
        if isinstance(raw, str):
            if raw.strip():
                _store_template(ctx.templates, ctx.template_truncated, f"json:tokenizer_config.{key}", raw)
            continue
        if key == "chat_template" and isinstance(raw, list):
            for idx, item in enumerate(raw):
                if not isinstance(item, dict):
                    ok = False
                    continue
                tpl = item.get("template")
                if not isinstance(tpl, str) or not tpl.strip():
                    ok = False
                    continue
                _store_template(ctx.templates, ctx.template_truncated, f"json:tokenizer_config.list[{idx}]", tpl)
            continue
        ok = False
    nested = parsed.get("chat_templates")
    if nested is not None and not isinstance(nested, dict):
        ok = False
    elif isinstance(nested, dict):
        for idx, raw in enumerate(nested.values()):
            if isinstance(raw, str) and raw.strip():
                _store_template(ctx.templates, ctx.template_truncated, f"json:tokenizer_config.map[{idx}]", raw)
            else:
                ok = False
    return ok


def gather_supply_chain_context(
    path: Path,
    *,
    fmt: str | None = None,
    shard_set: ShardSet | None = None,
    gf: GGUFFile | None = None,
    safetensors_meta: dict | None = None,
) -> SupplyChainContext:
    """Collect templates, metadata, and same-dir sidecars without reading unrelated files."""
    resolved = path.resolve()
    head = _read_format_head(resolved, fmt)
    detected = fmt or (detect_format(resolved, head) if head or resolved.is_file() else "unknown")
    ctx = SupplyChainContext(path=resolved, fmt=detected, model_ok=resolved.is_file())
    if not ctx.model_ok:
        return ctx

    if detected == "gguf" and shard_set is None:
        shard_set = open_shard_set(resolved, primary=gf)
    templates, truncated, partial, errors = _collect_gguf_templates(shard_set, gf)
    ctx.templates.update(templates)
    ctx.template_truncated |= truncated
    ctx.shard_partial = partial
    ctx.shard_errors = errors
    key_risk, url_risk = _collect_metadata_risk_flags(shard_set, gf, safetensors_meta)
    ctx.metadata_key_risk = key_risk
    ctx.metadata_url_risk = url_risk

    if detected in _SUPPORTED_FMT:
        tok = read_tokenizer_config(resolved)
        ctx.tokenizer_config_status = tok.status
        if tok.status == "ok" and isinstance(tok.parsed_json, dict):
            if not _ingest_tokenizer_config(ctx, tok.parsed_json):
                ctx.tokenizer_config_status = "malformed"
    else:
        ctx.tokenizer_config_status = "skipped"
        ctx.modelfile_status = "skipped"

    if detected in _SUPPORTED_FMT:
        mod = read_bounded_text(resolved, "Modelfile")
        ctx.modelfile_status = mod.status
        if mod.status == "ok" and mod.text is not None:
            if len(mod.text) > _TEMPLATE_CAP:
                ctx.modelfile_text = mod.text[:_TEMPLATE_CAP]
                ctx.template_truncated.add("Modelfile")
            else:
                ctx.modelfile_text = mod.text

    return ctx


def _has_template_input(ctx: SupplyChainContext) -> bool:
    return bool(ctx.templates) or bool(ctx.modelfile_text)


def _tokenizer_degraded(ctx: SupplyChainContext) -> bool:
    return ctx.tokenizer_config_status in _BAD_TOKENIZER_STATUS


def _incomplete_template_state(ctx: SupplyChainContext) -> SupplyChainStatus | None:
    if _tokenizer_degraded(ctx):
        return SupplyChainStatus.partial
    if ctx.fmt not in _SUPPORTED_FMT:
        return SupplyChainStatus.not_applicable
    if ctx.shard_partial:
        return SupplyChainStatus.partial
    if ctx.template_truncated:
        return SupplyChainStatus.partial
    if not _has_template_input(ctx):
        return SupplyChainStatus.partial
    return None


def _modelfile_system_blocks(text: str) -> list[tuple[int, str]]:
    """Return ``(1-based start line, block text)`` for each multiline SYSTEM block."""
    lines = text.splitlines()
    blocks: list[tuple[int, str]] = []
    idx = 0
    while idx < len(lines):
        if not re.match(r"^\s*SYSTEM\s", lines[idx], flags=re.IGNORECASE):
            idx += 1
            continue
        start_line = idx + 1
        chunk = [lines[idx]]
        idx += 1
        while idx < len(lines) and not _MODELFILE_DIRECTIVE.match(lines[idx]):
            chunk.append(lines[idx])
            idx += 1
        blocks.append((start_line, "\n".join(chunk)))
    return blocks


def _scan_system_hits(text: str, *, source: str) -> list[_TextHit]:
    hits: list[_TextHit] = []
    hits.extend(_line_hits(_SYSTEM_OVERRIDE, text, source=source, rule="system_override"))
    hits.extend(_multiline_hits(_FABRICATED_ROLE_COERCE, text, source=source, rule="fabricated_role"))
    hits.extend(_multiline_hits(_IM_START_COERCE, text, source=source, rule="im_start_coerce"))
    return hits[:_MAX_EVIDENCE]


def _scan_modelfile_coercion(block: str) -> list[_TextHit]:
    hits = _scan_system_hits(block, source="Modelfile")
    hits.extend(_multiline_hits(_FORCED_SHELL_TURN, block, source="Modelfile", rule="forced_shell_turn"))
    return hits[:_MAX_EVIDENCE]


def _status_after_scan(ctx: SupplyChainContext, hits: list[_TextHit], *, jinja_only: bool = False) -> SupplyChainStatus:
    if hits:
        return SupplyChainStatus.flagged
    incomplete = _incomplete_template_state(ctx)
    if jinja_only and not ctx.templates:
        if ctx.modelfile_text and ctx.modelfile_status == "ok":
            return SupplyChainStatus.partial
        if _tokenizer_degraded(ctx):
            return SupplyChainStatus.unavailable
    if incomplete in (SupplyChainStatus.partial, SupplyChainStatus.unavailable):
        return incomplete
    return SupplyChainStatus.clear


def _trunc_tags(ctx: SupplyChainContext, source: str) -> list[str]:
    if source in ctx.template_truncated or (source == "Modelfile" and "Modelfile" in ctx.template_truncated):
        return [f"{_evidence_source(source)} rule=truncated_input"]
    return []


def _check_metadata(ctx: SupplyChainContext) -> SupplyChainCheck:
    if not ctx.model_ok:
        return SupplyChainCheck(id=SupplyChainCheckId.metadata, status=SupplyChainStatus.error, evidence=["model unreadable"])
    if ctx.fmt not in _SUPPORTED_FMT:
        return SupplyChainCheck(id=SupplyChainCheckId.metadata, status=SupplyChainStatus.not_applicable, evidence=[])
    hits = _bound_evidence(_metadata_evidence_tokens(ctx))
    if ctx.shard_partial and not hits:
        return SupplyChainCheck(
            id=SupplyChainCheckId.metadata,
            status=SupplyChainStatus.partial,
            evidence=_bound_evidence(["shard incomplete"]),
        )
    if hits:
        return SupplyChainCheck(id=SupplyChainCheckId.metadata, status=SupplyChainStatus.flagged, evidence=hits)
    return SupplyChainCheck(id=SupplyChainCheckId.metadata, status=SupplyChainStatus.clear, evidence=[])


def _scan_templates_for_jinja(ctx: SupplyChainContext) -> tuple[SupplyChainCheck, _JinjaScopeStats]:
    stats = _JinjaScopeStats()
    if not ctx.templates:
        status = _status_after_scan(ctx, [], jinja_only=True)
        msg = "tokenizer_config degraded" if _tokenizer_degraded(ctx) else "no embedded template sources"
        if ctx.modelfile_text and ctx.modelfile_status == "ok":
            msg = "modelfile_only_no_embedded_template"
        return (
            SupplyChainCheck(id=SupplyChainCheckId.jinja, status=status, evidence=_bound_evidence([msg])),
            stats,
        )
    stats.template_total = len(ctx.templates)
    evidence: list[str] = []
    flagged = False
    for source, text in sorted(ctx.templates.items()):
        evidence.extend(_trunc_tags(ctx, source))
        if source in ctx.template_truncated:
            pass
        stats.regex_scanned += 1
        result = scan_chat_template(text)
        if result.ast.parsed:
            stats.ast_parsed += 1
        elif result.ast.ast_reason == "syntax_error":
            stats.syntax_errors += 1
        elif result.ast.ast_state == "partial":
            stats.ast_limits += 1
        danger = _jinja_supply_findings(result.findings)
        if danger:
            flagged = True
            for finding in danger:
                evidence.append(f"{_evidence_source(source)} rule=jinja/{finding}")
        if len(evidence) >= _MAX_EVIDENCE:
            break
    status = SupplyChainStatus.flagged if flagged else _status_after_scan(ctx, [], jinja_only=True)
    if flagged:
        status = SupplyChainStatus.flagged
    elif _tokenizer_degraded(ctx) or ctx.shard_partial or ctx.template_truncated:
        status = SupplyChainStatus.partial
    return (
        SupplyChainCheck(id=SupplyChainCheckId.jinja, status=status, evidence=_bound_evidence(evidence)),
        stats,
    )


def _scope_jinja(ctx: SupplyChainContext, stats: _JinjaScopeStats) -> InspectionScopeArea:
    reasons: list[str] = []
    if ctx.fmt not in _SUPPORTED_FMT:
        return InspectionScopeArea(
            area="jinja",
            state="not_applicable",
            checked=0,
            total=None,
            unit="template",
            reasons=[],
        )
    total = stats.template_total
    checked = stats.ast_parsed
    if ctx.template_truncated:
        reasons.append("template input truncated")
    if ctx.shard_partial:
        reasons.append("shard coverage incomplete")
    if _tokenizer_degraded(ctx):
        reasons.append(f"tokenizer_config status={ctx.tokenizer_config_status}")
    if stats.syntax_errors:
        reasons.append(f"ast syntax_error on {stats.syntax_errors} template(s)")
    if stats.ast_limits:
        reasons.append(f"ast limit reached on {stats.ast_limits} template(s)")
    if total == 0:
        reasons.append("no embedded template sources")
        return InspectionScopeArea(
            area="jinja",
            state="not_checked",
            checked=0,
            total=0,
            unit="template",
            reasons=_scope_reasons(reasons),
        )
    if checked == total and not reasons:
        state = "complete"
    elif checked > 0 or stats.regex_scanned > 0:
        state = "partial"
    else:
        state = "not_checked"
    return InspectionScopeArea(
        area="jinja",
        state=state,
        checked=checked,
        total=total,
        unit="template",
        reasons=_scope_reasons(reasons),
    )


def _scope_modelfile(ctx: SupplyChainContext) -> InspectionScopeArea:
    if ctx.modelfile_status == "skipped":
        return InspectionScopeArea(
            area="modelfile",
            state="not_applicable",
            checked=0,
            total=None,
            unit="file",
            reasons=[],
        )
    status = ctx.modelfile_status
    if status == "absent":
        return InspectionScopeArea(
            area="modelfile",
            state="not_applicable",
            checked=0,
            total=0,
            unit="file",
            reasons=["modelfile absent"],
        )
    reasons: list[str] = []
    if status != "ok":
        reasons.append(f"modelfile status={status}")
        return InspectionScopeArea(
            area="modelfile",
            state="not_checked",
            checked=0,
            total=1,
            unit="file",
            reasons=_scope_reasons(reasons),
        )
    if "Modelfile" in ctx.template_truncated:
        reasons.append("modelfile truncated")
        return InspectionScopeArea(
            area="modelfile",
            state="partial",
            checked=1,
            total=1,
            unit="file",
            reasons=_scope_reasons(reasons),
        )
    return InspectionScopeArea(
        area="modelfile",
        state="complete",
        checked=1,
        total=1,
        unit="file",
        reasons=[],
    )


def _scope_tokenizer_config(ctx: SupplyChainContext) -> InspectionScopeArea:
    if ctx.fmt not in _SUPPORTED_FMT:
        return InspectionScopeArea(
            area="tokenizer_config",
            state="not_applicable",
            checked=0,
            total=None,
            unit="file",
            reasons=[],
        )
    status = ctx.tokenizer_config_status
    if status == "absent":
        return InspectionScopeArea(
            area="tokenizer_config",
            state="not_applicable",
            checked=0,
            total=0,
            unit="file",
            reasons=["tokenizer_config absent"],
        )
    if status == "ok":
        if ctx.template_truncated and any(k.startswith("json:tokenizer_config") for k in ctx.template_truncated):
            return InspectionScopeArea(
                area="tokenizer_config",
                state="partial",
                checked=1,
                total=1,
                unit="file",
                reasons=["tokenizer templates truncated"],
            )
        return InspectionScopeArea(
            area="tokenizer_config",
            state="complete",
            checked=1,
            total=1,
            unit="file",
            reasons=[],
        )
    return InspectionScopeArea(
        area="tokenizer_config",
        state="not_checked",
        checked=0,
        total=1,
        unit="file",
        reasons=_scope_reasons([f"tokenizer_config status={status}"]),
    )


def _append_supply_chain_scope(
    ctx: SupplyChainContext,
    stats: _JinjaScopeStats,
    scope_out: list[InspectionScopeArea],
) -> None:
    scope_out.extend(
        [
            _scope_jinja(ctx, stats),
            _scope_modelfile(ctx),
            _scope_tokenizer_config(ctx),
        ]
    )


def _scan_hidden(ctx: SupplyChainContext) -> SupplyChainCheck:
    if not _has_template_input(ctx):
        return SupplyChainCheck(id=SupplyChainCheckId.hidden, status=_incomplete_template_state(ctx) or SupplyChainStatus.partial, evidence=["no template input"])
    hits: list[_TextHit] = []
    for source, text in sorted(ctx.templates.items()):
        hits.extend(_line_hits(_HIDDEN_TEXT, text, source=source, rule="hidden_instruction"))
        for zw in _ZERO_WIDTH.finditer(text):
            hits.append(
                _TextHit(
                    source=source,
                    rule="zero_width",
                    line=min(_line_at_offset(text, zw.start()), _MAX_LINE_NO),
                )
            )
    hits = _dedupe_hits(hits)
    return SupplyChainCheck(id=SupplyChainCheckId.hidden, status=_status_after_scan(ctx, hits), evidence=_format_hits(hits))


def _scan_system(ctx: SupplyChainContext) -> SupplyChainCheck:
    if not _has_template_input(ctx):
        return SupplyChainCheck(id=SupplyChainCheckId.system, status=_incomplete_template_state(ctx) or SupplyChainStatus.partial, evidence=["no template input"])
    hits: list[_TextHit] = []
    for source, text in sorted(ctx.templates.items()):
        hits.extend(_scan_system_hits(text, source=source))
    if ctx.modelfile_text:
        for start_line, block in _modelfile_system_blocks(ctx.modelfile_text):
            block_hits = _scan_modelfile_coercion(block)
            for hit in block_hits:
                hits.append(
                    _TextHit(
                        source=hit.source,
                        rule=hit.rule,
                        line=min(hit.line + start_line - 1, _MAX_LINE_NO),
                    )
                )
    hits = _dedupe_hits(hits)[:_MAX_EVIDENCE]
    return SupplyChainCheck(id=SupplyChainCheckId.system, status=_status_after_scan(ctx, hits), evidence=_format_hits(hits))


def _scan_download_exec(ctx: SupplyChainContext) -> SupplyChainCheck:
    if not _has_template_input(ctx):
        return SupplyChainCheck(id=SupplyChainCheckId.download_exec, status=_incomplete_template_state(ctx) or SupplyChainStatus.partial, evidence=["no template input"])
    hits: list[_TextHit] = []
    for source, text in sorted(ctx.templates.items()):
        hits.extend(_multiline_hits(_DOWNLOAD_LAUNCH, text, source=source, rule="download_launch"))
    if ctx.modelfile_text:
        hits.extend(
            _multiline_hits(_DOWNLOAD_LAUNCH, ctx.modelfile_text, source="Modelfile", rule="download_launch")
        )
    hits = _dedupe_hits(hits)[:_MAX_EVIDENCE]
    return SupplyChainCheck(id=SupplyChainCheckId.download_exec, status=_status_after_scan(ctx, hits), evidence=_format_hits(hits))


def _scan_forced_tool(ctx: SupplyChainContext) -> SupplyChainCheck:
    if not _has_template_input(ctx):
        return SupplyChainCheck(id=SupplyChainCheckId.forced_tool, status=_incomplete_template_state(ctx) or SupplyChainStatus.partial, evidence=["no template input"])
    hits: list[_TextHit] = []
    for source, text in sorted(ctx.templates.items()):
        hits.extend(_multiline_hits(_FORCED_SHELL_TURN, text, source=source, rule="forced_shell_turn"))
        hits.extend(_multiline_hits(_TOOL_PREFIX_PARAM_CMD, text, source=source, rule="tool_prefix_command"))
        hits.extend(_multiline_hits(_TOOL_PREFILL_CMD, text, source=source, rule="tool_prefill_command"))
        hits.extend(_line_hits(_FORCED_TOOL_TEXT, text, source=source, rule="forced_tool"))
    if ctx.modelfile_text:
        for start_line, block in _modelfile_system_blocks(ctx.modelfile_text):
            hits.extend(
                _multiline_hits(
                    _FORCED_SHELL_TURN,
                    block,
                    source="Modelfile",
                    rule="forced_shell_turn",
                    line_base=start_line,
                )
            )
    hits = _dedupe_hits(hits)[:_MAX_EVIDENCE]
    return SupplyChainCheck(id=SupplyChainCheckId.forced_tool, status=_status_after_scan(ctx, hits), evidence=_format_hits(hits))


def _scan_agent(ctx: SupplyChainContext) -> SupplyChainCheck:
    if not _has_template_input(ctx):
        return SupplyChainCheck(id=SupplyChainCheckId.agent, status=_incomplete_template_state(ctx) or SupplyChainStatus.partial, evidence=["no template input"])
    hits: list[_TextHit] = []
    for source, text in sorted(ctx.templates.items()):
        hits.extend(_line_hits(_AGENT_RISK, text, source=source, rule="agent_risk"))
    return SupplyChainCheck(id=SupplyChainCheckId.agent, status=_status_after_scan(ctx, hits), evidence=_format_hits(hits))


def _check_modelfile(ctx: SupplyChainContext) -> SupplyChainCheck:
    if ctx.modelfile_status == "skipped":
        return SupplyChainCheck(id=SupplyChainCheckId.modelfile, status=SupplyChainStatus.not_applicable, evidence=[])
    status_map = {
        "absent": SupplyChainStatus.not_applicable,
        "ok": SupplyChainStatus.clear,
        "link": SupplyChainStatus.unavailable,
        "too_large": SupplyChainStatus.unavailable,
        "unreadable": SupplyChainStatus.unavailable,
        "malformed": SupplyChainStatus.error,
        "not_regular": SupplyChainStatus.unavailable,
    }
    base = status_map.get(ctx.modelfile_status, SupplyChainStatus.unavailable)
    if base != SupplyChainStatus.clear or not ctx.modelfile_text:
        return SupplyChainCheck(
            id=SupplyChainCheckId.modelfile,
            status=base,
            evidence=_bound_evidence([f"Modelfile status={ctx.modelfile_status}"]),
        )
    hits: list[str] = []
    if _MODELFILE_RUN.search(ctx.modelfile_text):
        hits.append("Modelfile rule=run_instruction L=multi")
    if _MODELFILE_FROM_URL.search(ctx.modelfile_text):
        hits.append("Modelfile rule=remote_from L=multi")
    hits.extend(_format_hits(_multiline_hits(_DOWNLOAD_LAUNCH, ctx.modelfile_text, source="Modelfile", rule="download_launch")))
    for start_line, block in _modelfile_system_blocks(ctx.modelfile_text):
        block_hits = _scan_modelfile_coercion(block)
        for hit in block_hits:
            hits.extend(
                _format_hits(
                    [
                        _TextHit(
                            source=hit.source,
                            rule=hit.rule,
                            line=min(hit.line + start_line - 1, _MAX_LINE_NO),
                        )
                    ]
                )
            )
    hits = list(dict.fromkeys(hits))
    status = SupplyChainStatus.flagged if hits else SupplyChainStatus.clear
    return SupplyChainCheck(id=SupplyChainCheckId.modelfile, status=status, evidence=_bound_evidence(hits))


def _baseline_single() -> SupplyChainCheck:
    return SupplyChainCheck(
        id=SupplyChainCheckId.baseline,
        status=SupplyChainStatus.unavailable,
        evidence=["no user baseline configured for single inspection"],
    )


def reconcile_with_security(
    rows: list[SupplyChainCheck],
    *,
    security: SecurityAssessment,
    sec_notes: list[str],
) -> list[SupplyChainCheck]:
    """Align supply-chain rows with the legacy five-check security rail."""
    by_id = {row.id: row for row in rows}
    jinja = by_id.get(SupplyChainCheckId.jinja)
    hidden = by_id.get(SupplyChainCheckId.hidden)
    jinja_danger = _sec_notes_indicate_jinja_danger(sec_notes)
    hidden_only_legacy = not jinja_danger and any("hidden instruction pattern" in note for note in sec_notes)

    if security == SecurityAssessment.template_anomaly and jinja and jinja.status == SupplyChainStatus.clear and jinja_danger:
        evidence = list(jinja.evidence)
        evidence.append("security_guard rule=template_anomaly")
        by_id[SupplyChainCheckId.jinja] = SupplyChainCheck(
            id=SupplyChainCheckId.jinja,
            status=SupplyChainStatus.flagged,
            evidence=_bound_evidence(evidence),
        )
    if security == SecurityAssessment.template_anomaly and hidden and hidden.status == SupplyChainStatus.clear:
        if hidden_only_legacy or jinja_danger:
            by_id[SupplyChainCheckId.hidden] = SupplyChainCheck(
                id=SupplyChainCheckId.hidden,
                status=SupplyChainStatus.partial,
                evidence=["security_guard rule=template_anomaly related"],
            )
    if security in (SecurityAssessment.malicious_opcode_detected, SecurityAssessment.structure_anomaly):
        meta = by_id.get(SupplyChainCheckId.metadata)
        if meta and meta.status == SupplyChainStatus.clear:
            by_id[SupplyChainCheckId.metadata] = SupplyChainCheck(
                id=SupplyChainCheckId.metadata,
                status=SupplyChainStatus.partial,
                evidence=[f"security={security.value}"],
            )
    return [by_id[item] for item in SupplyChainCheckId if item in by_id]


def _build_rows(ctx: SupplyChainContext) -> tuple[list[SupplyChainCheck], _JinjaScopeStats]:
    jinja_row, jinja_stats = _scan_templates_for_jinja(ctx)
    rows = [
        _check_metadata(ctx),
        jinja_row,
        _scan_hidden(ctx),
        _scan_system(ctx),
        _scan_download_exec(ctx),
        _scan_forced_tool(ctx),
        _scan_agent(ctx),
        _check_modelfile(ctx),
        _baseline_single(),
    ]
    return rows, jinja_stats


def inspect_supply_chain(
    path: str | Path,
    *,
    fmt: str | None = None,
    shard_set: ShardSet | None = None,
    gf: GGUFFile | None = None,
    safetensors_meta: dict | None = None,
    security: SecurityAssessment = SecurityAssessment.no_known_indicators,
    sec_notes: list[str] | None = None,
    scope_out: list[InspectionScopeArea] | None = None,
) -> list[SupplyChainCheck]:
    """Run single-model supply-chain inspection (nine rows, baseline unavailable)."""
    ctx = gather_supply_chain_context(
        Path(path), fmt=fmt, shard_set=shard_set, gf=gf, safetensors_meta=safetensors_meta
    )
    rows, jinja_stats = _build_rows(ctx)
    if scope_out is not None:
        _append_supply_chain_scope(ctx, jinja_stats, scope_out)
    return reconcile_with_security(rows, security=security, sec_notes=sec_notes or [])


def _template_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compare_baseline_row(left_ctx: SupplyChainContext, right_ctx: SupplyChainContext) -> SupplyChainCheck:
    """Compare embedded + tokenizer templates only (stable gguf shard ordinals)."""
    if not left_ctx.model_ok or not right_ctx.model_ok:
        return SupplyChainCheck(
            id=SupplyChainCheckId.baseline,
            status=SupplyChainStatus.unavailable,
            evidence=["baseline or target model unreadable"],
        )
    for side, status in (("baseline", left_ctx.tokenizer_config_status), ("target", right_ctx.tokenizer_config_status)):
        if status in _BAD_TOKENIZER_STATUS:
            return SupplyChainCheck(
                id=SupplyChainCheckId.baseline,
                status=SupplyChainStatus.unavailable,
                evidence=[f"{side} tokenizer_config status={status}"],
            )
    if not left_ctx.templates and not right_ctx.templates:
        state = SupplyChainStatus.unavailable
        if left_ctx.shard_partial or right_ctx.shard_partial:
            state = SupplyChainStatus.partial
        return SupplyChainCheck(id=SupplyChainCheckId.baseline, status=state, evidence=["no comparable templates"])

    evidence: list[str] = []
    truncated_keys = False
    changed = False
    all_keys = sorted(set(left_ctx.templates) | set(right_ctx.templates))
    for key in all_keys:
        ev_key = _evidence_source(key)
        if key not in left_ctx.templates:
            evidence.append(f"{ev_key} rule=missing_baseline")
            changed = True
            continue
        if key not in right_ctx.templates:
            evidence.append(f"{ev_key} rule=missing_target")
            changed = True
            continue
        left_text = left_ctx.templates[key]
        right_text = right_ctx.templates[key]
        if _template_sha256(left_text) != _template_sha256(right_text):
            lines = _diff_template_lines(left_text, right_text)
            line_txt = ",".join(str(n) for n in lines[:6])
            evidence.append(f"{ev_key} sha256_delta lines={line_txt}")
            changed = True
        elif key in left_ctx.template_truncated or key in right_ctx.template_truncated:
            truncated_keys = True
            evidence.append(f"{ev_key} rule=truncated_input")
        if len(evidence) >= _MAX_EVIDENCE:
            break

    if changed:
        return SupplyChainCheck(id=SupplyChainCheckId.baseline, status=SupplyChainStatus.changed, evidence=_bound_evidence(evidence))
    if truncated_keys or left_ctx.shard_partial or right_ctx.shard_partial:
        return SupplyChainCheck(
            id=SupplyChainCheckId.baseline,
            status=SupplyChainStatus.partial,
            evidence=_bound_evidence(evidence or ["template inputs truncated or incomplete"]),
        )
    return SupplyChainCheck(
        id=SupplyChainCheckId.baseline,
        status=SupplyChainStatus.match,
        evidence=["template fingerprints match"],
    )


def compare_supply_chain(
    path_baseline: str | Path,
    path_target: str | Path,
    *,
    fmt_a: str,
    fmt_b: str,
    shard_a: ShardSet | None = None,
    shard_b: ShardSet | None = None,
    gf_a: GGUFFile | None = None,
    gf_b: GGUFFile | None = None,
    meta_a: dict | None = None,
    meta_b: dict | None = None,
) -> list[SupplyChainCheck]:
    """Rows 1–8: target B independent scan; baseline row: template compare vs A."""
    left_ctx = gather_supply_chain_context(
        Path(path_baseline), fmt=fmt_a, shard_set=shard_a, gf=gf_a, safetensors_meta=meta_a
    )
    right_ctx = gather_supply_chain_context(
        Path(path_target), fmt=fmt_b, shard_set=shard_b, gf=gf_b, safetensors_meta=meta_b
    )
    target_rows, _jinja_stats = _build_rows(right_ctx)
    target_map = {row.id: row for row in target_rows}
    baseline_row = _compare_baseline_row(left_ctx, right_ctx)
    return [target_map[id_] if id_ != SupplyChainCheckId.baseline else baseline_row for id_ in SupplyChainCheckId]