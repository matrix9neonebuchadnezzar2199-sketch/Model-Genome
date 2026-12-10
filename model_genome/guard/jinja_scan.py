from __future__ import annotations

import re
from dataclasses import dataclass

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


@dataclass
class JinjaScanResult:
    ok: bool
    findings: list[str]


def scan_chat_template(template: str) -> JinjaScanResult:
    if not template or not isinstance(template, str):
        return JinjaScanResult(True, [])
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
    if len(template) > 32_768:
        findings.append("template unusually large")
    return JinjaScanResult(ok=len(findings) == 0, findings=findings)