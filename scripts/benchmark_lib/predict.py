"""Map analyze/compare reports to benchmark prediction classes."""

from __future__ import annotations

from typing import Literal

from benchmark_lib.keys import parse_check_key
from model_genome.schema.report import InspectionJobResult, ModelCompareResult

PredictionClass = Literal["positive", "negative", "abstain"]

_POSITIVE_SUPPLY = frozenset({"flagged", "changed"})
_NEGATIVE_SUPPLY = frozenset({"clear", "match"})



def extract_supply_chain_status(report: InspectionJobResult | ModelCompareResult, check_id: str) -> str:
    by_id = {row.id.value if hasattr(row.id, "value") else str(row.id): row.status.value for row in report.supply_chain}
    if check_id not in by_id:
        raise KeyError(f"supply_chain row missing: {check_id}")
    return by_id[check_id]


def _classify_supply_status(status: str) -> PredictionClass:
    if status in _POSITIVE_SUPPLY:
        return "positive"
    if status in _NEGATIVE_SUPPLY:
        return "negative"
    return "abstain"


def extract_prediction(
    report: InspectionJobResult | ModelCompareResult,
    check_key: str,
) -> tuple[PredictionClass, str]:
    family, name = parse_check_key(check_key)
    if family == "supply_chain":
        raw = extract_supply_chain_status(report, name)
        return _classify_supply_status(raw), raw
    if family == "scope":
        areas = {row.area: row.state for row in report.inspection_scope}  # type: ignore[attr-defined]
        if name not in areas:
            return "abstain", "missing_area"
        state = areas[name]
        if state in ("partial", "not_checked"):
            return "positive", state
        if state == "complete":
            return "negative", state
        return "abstain", state
    if family == "security":
        findings = report.security_inspection.findings  # type: ignore[attr-defined]
        item = next((f for f in findings if f.category == name), None)
        if item is None:
            return "abstain", "missing_finding"
        raw = item.status
        if raw == "detected":
            return "positive", raw
        if raw == "clean":
            return "negative", raw
        return "abstain", raw
    raise ValueError(f"unsupported family in extract_prediction: {family}")