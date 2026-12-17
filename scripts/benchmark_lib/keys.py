"""Benchmark check_key registry (Phase 14 / 15 label alignment)."""

from __future__ import annotations

from model_genome.schema.report import SupplyChainCheckId

KNOWN_SUPPLY_CHAIN = frozenset(item.value for item in SupplyChainCheckId)

KNOWN_SCOPE_AREAS = frozenset(
    {
        "file_format",
        "pickle_zip",
        "gguf_header",
        "gguf_shards",
        "safetensors_header",
        "tensor_sample",
        "security_five",
        "supply_chain_nine",
        "sidecar",
        "jinja_ast",
        "jinja_regex_fallback",
    }
)

KNOWN_SECURITY = frozenset({"file_guard"})

SUPPLY_SIGNAL_CHECKS = frozenset(
    {
        "metadata",
        "jinja",
        "hidden",
        "system",
        "download_exec",
        "forced_tool",
        "agent",
        "modelfile",
    }
)

_ALLOWED_COHORTS = frozenset(
    {
        "supply_signal_rows_1_8",
        "template_comparison",
        "incomplete_scope",
        "benign_challenge",
        "paraphrase_intent",
    }
)

# Top-level aggregate metrics exclude supplemental cohorts (no score pooling).
_AGGREGATE_ELIGIBLE_COHORTS = frozenset(
    {
        "supply_signal_rows_1_8",
        "template_comparison",
        "incomplete_scope",
        "benign_challenge",
    }
)


def parse_check_key(check_key: str) -> tuple[str, str]:
    if ":" not in check_key:
        raise ValueError(f"invalid check_key (missing colon): {check_key}")
    family, name = check_key.split(":", 1)
    if not name:
        raise ValueError(f"invalid check_key (empty name): {check_key}")
    return family, name


def validate_check_key(check_key: str) -> None:
    family, name = parse_check_key(check_key)
    if family == "supply_chain":
        if name not in KNOWN_SUPPLY_CHAIN:
            raise ValueError(f"unknown supply_chain check: {name}")
        return
    if family == "scope":
        if name not in KNOWN_SCOPE_AREAS:
            raise ValueError(f"unknown scope area: {name}")
        return
    if family == "security":
        if name not in KNOWN_SECURITY:
            raise ValueError(f"unknown security category: {name}")
        return
    raise ValueError(f"unknown check_key family: {family}")


def validate_cohort(cohort: str) -> None:
    if cohort not in _ALLOWED_COHORTS:
        raise ValueError(f"unknown cohort: {cohort}")


def infer_cohort(case: dict[str, str]) -> str:
    if case.get("cohort"):
        return str(case["cohort"])
    check_key = case["check_key"]
    if check_key.startswith("scope:"):
        return "incomplete_scope"
    if check_key == "supply_chain:baseline":
        return "template_comparison"
    if str(case.get("case_id", "")).startswith("chal-"):
        return "benign_challenge"
    return "supply_signal_rows_1_8"