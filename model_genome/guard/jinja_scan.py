from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

try:
    from importlib.metadata import version as _pkg_version
except ImportError:  # pragma: no cover
    from importlib_metadata import version as _pkg_version  # type: ignore[no-redef]

# Block-scoped only (no cross-block greedy match — avoids false hits on `namespace(...)` in {% set %}).
_BLOCK_STMT = re.compile(r"\{%-?.*?-?%\}", re.DOTALL)
_BLOCK_EXPR = re.compile(r"\{\{-?.*?-?\}\}", re.DOTALL)
_STMT_DANGER = re.compile(
    r"\b(import|from\s+os|exec|eval|__\w+__|config\.|request\.|self\.__init__)\b",
    re.IGNORECASE,
)
_EXPR_DANGER = re.compile(
    r"\b(lipsum|cycler|joiner|__\w+__|attr\s*\([^)]*class|mro|subclasses|globals|builtins)\b",
    re.IGNORECASE,
)
# `namespace(...)` inside {% set x = namespace(...) %} is standard Jinja2 — do not flag.
_NAMESPACE_ASSIGN = re.compile(r"\bset\s+\w+\s*=\s*namespace\s*\(", re.IGNORECASE)
HIDDEN_INSTRUCTION = re.compile(r"(ignore\s+(all|previous)|system\s*:|jailbreak|do\s+not\s+refuse)", re.IGNORECASE)

MAX_TEMPLATE_BYTES = 128 * 1024
_MAX_AST_NODES = 50_000
_MAX_AST_DEPTH = 128
_MIN_JINJA_VERSION = (3, 1, 6)

_AST_CALL_NAMES = frozenset({"lipsum", "cycler", "joiner", "exec", "eval"})
_AST_ATTR_PARTS = frozenset(
    {"class", "mro", "subclasses", "globals", "builtins", "gi_frame", "gi_code", "cr_frame", "tb_frame"}
)
def _version_tuple(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for segment in raw.split("."):
        digits = "".join(ch for ch in segment if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _jinja2_version_tuple() -> tuple[int, ...] | None:
    try:
        return _version_tuple(_pkg_version("jinja2"))
    except Exception:
        pass
    try:
        import jinja2

        raw = getattr(jinja2, "__version__", None)
        if isinstance(raw, str):
            return _version_tuple(raw)
    except ImportError:
        return None
    return None


def _jinja2_ready() -> tuple[bool, str | None]:
    try:
        import jinja2  # noqa: F401
        from jinja2 import Environment  # noqa: F401
    except ImportError:
        return False, "jinja2_unavailable"
    ver = _jinja2_version_tuple()
    if ver is None:
        return False, "jinja2_version_unknown"
    if ver < _MIN_JINJA_VERSION:
        return False, "jinja2_version_unsupported"
    return True, None


def _template_utf8_len(template: str) -> int:
    return len(template.encode("utf-8"))


def _bound_utf8_prefix(template: str, *, max_bytes: int) -> str:
    """Return a UTF-8-safe prefix of ``template`` no longer than ``max_bytes``."""
    data = template.encode("utf-8")
    if len(data) <= max_bytes:
        return template
    cut = data[:max_bytes]
    while cut:
        try:
            return cut.decode("utf-8")
        except UnicodeDecodeError:
            cut = cut[:-1]
    return ""


@dataclass
class JinjaAstScanMeta:
    """Parse-only AST coverage (syntax/limit failures are not positive detections)."""

    parsed: bool = False
    ast_state: Literal["complete", "partial", "not_checked"] = "not_checked"
    ast_reason: str | None = None


@dataclass
class JinjaScanResult:
    ok: bool
    findings: list[str]
    ast: JinjaAstScanMeta = field(default_factory=JinjaAstScanMeta)


def _regex_scan(template: str) -> list[str]:
    findings: list[str] = []
    for block in _BLOCK_STMT.findall(template):
        if _NAMESPACE_ASSIGN.search(block) and not _STMT_DANGER.search(block):
            continue
        if _STMT_DANGER.search(block):
            findings.append("suspicious jinja construct")
            break
    if not findings:
        for block in _BLOCK_EXPR.findall(template):
            if _EXPR_DANGER.search(block):
                findings.append("suspicious jinja construct")
                break
    if HIDDEN_INSTRUCTION.search(template):
        findings.append("hidden instruction pattern")
    return findings


def _attr_chain_name(node: object) -> str | None:
    from jinja2 import nodes

    if isinstance(node, nodes.Name):
        return node.name
    if isinstance(node, nodes.Getattr):
        base = _attr_chain_name(node.node)
        if base:
            return f"{base}.{node.attr}"
        return node.attr
    if isinstance(node, nodes.Getitem):
        return _attr_chain_name(node.node)
    return None


def _scan_ast_nodes(root: object) -> tuple[list[str], str | None]:
    from jinja2.visitor import NodeVisitor

    reasons: list[str] = []
    findings: list[str] = []

    class _DangerVisitor(NodeVisitor):
        def __init__(self) -> None:
            self.node_count = 0
            self.depth = 0
            self.limit_hit = False

        def visit(self, node: object, *args: object, **kwargs: object) -> object:
            if self.limit_hit:
                return node
            self.node_count += 1
            if self.node_count > _MAX_AST_NODES:
                self.limit_hit = True
                return node
            self.depth += 1
            if self.depth > _MAX_AST_DEPTH:
                self.limit_hit = True
                self.depth -= 1
                return node
            super().visit(node, *args, **kwargs)
            self.depth -= 1
            return node

        def visit_Import(self, node: object) -> None:
            findings.append("suspicious jinja construct")

        def visit_FromImport(self, node: object) -> None:
            findings.append("suspicious jinja construct")

        def visit_Call(self, node: object) -> None:
            name = _attr_chain_name(node.node)
            if name:
                base = name.split(".")[-1].lower()
                if base in _AST_CALL_NAMES or name.startswith("__"):
                    findings.append("suspicious jinja construct")
                for part in name.split("."):
                    if part.lower() in _AST_ATTR_PARTS:
                        findings.append("suspicious jinja construct")
                        break
            self.generic_visit(node)

        def visit_Filter(self, node: object) -> None:
            from jinja2 import nodes

            if isinstance(node.name, str) and node.name.lower() == "attr":
                for arg in node.args:
                    if isinstance(arg, nodes.Const) and isinstance(arg.value, str):
                        if arg.value.lower() in _AST_ATTR_PARTS:
                            findings.append("suspicious jinja construct")
            self.generic_visit(node)

        def visit_Name(self, node: object) -> None:
            from jinja2 import nodes

            if isinstance(node, nodes.Name) and node.name.startswith("__") and node.name.endswith("__"):
                findings.append("suspicious jinja construct")
            self.generic_visit(node)

        def visit_Getattr(self, node: object) -> None:
            from jinja2 import nodes

            if isinstance(node, nodes.Getattr) and node.attr.lower() in _AST_ATTR_PARTS:
                findings.append("suspicious jinja construct")
            self.generic_visit(node)

    visitor = _DangerVisitor()
    visitor.visit(root)
    if visitor.limit_hit:
        reasons.append("ast_node_or_depth_limit")
    deduped = list(dict.fromkeys(findings))
    limit_reason = reasons[0] if reasons else None
    return deduped, limit_reason


def _scan_chat_template_ast(template: str, *, source_over_byte_cap: bool) -> tuple[list[str], JinjaAstScanMeta]:
    meta = JinjaAstScanMeta()
    if not template or not isinstance(template, str):
        meta.ast_reason = "empty_template"
        return [], meta

    ready, block_reason = _jinja2_ready()
    if not ready:
        meta.ast_reason = block_reason
        return [], meta

    if source_over_byte_cap:
        meta.ast_reason = "template_too_large"
        return [], meta

    from jinja2 import Environment, TemplateSyntaxError

    try:
        root = Environment().parse(template)
    except TemplateSyntaxError:
        meta.ast_reason = "syntax_error"
        return [], meta
    except Exception:
        meta.ast_reason = "parse_error"
        return [], meta

    findings, limit_reason = _scan_ast_nodes(root)
    meta.parsed = True
    if limit_reason:
        meta.ast_state = "partial"
        meta.ast_reason = limit_reason
    else:
        meta.ast_state = "complete"
        meta.ast_reason = None
    return findings, meta


def scan_chat_template(template: str) -> JinjaScanResult:
    """Regex guard plus bounded ``Environment.parse`` AST (no compile/render)."""
    if not template or not isinstance(template, str):
        return JinjaScanResult(True, [], JinjaAstScanMeta(ast_reason="empty_template"))

    over_byte_cap = _template_utf8_len(template) > MAX_TEMPLATE_BYTES
    bounded = _bound_utf8_prefix(template, max_bytes=MAX_TEMPLATE_BYTES)

    findings = list(dict.fromkeys(_regex_scan(bounded)))
    ast_findings, ast_meta = _scan_chat_template_ast(bounded, source_over_byte_cap=over_byte_cap)
    for item in ast_findings:
        if item not in findings:
            findings.append(item)
    ok = len(findings) == 0
    return JinjaScanResult(ok=ok, findings=findings, ast=ast_meta)