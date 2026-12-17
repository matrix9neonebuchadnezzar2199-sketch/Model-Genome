"""Validate frozen benchmark manifests before execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from benchmark_lib.keys import infer_cohort, validate_check_key, validate_cohort
from benchmark_lib.security import resolve_fixture_index_path, validate_fixture_slug

_ALLOWED_LABELS = frozenset({"positive", "negative"})
_ALLOWED_RUNNERS = frozenset({"analyze", "compare"})


def ground_truth_hash(cases: list[dict[str, Any]], fixtures: dict[str, Any]) -> str:
    """SHA-256 of frozen labels plus full fixture text."""
    case_blob = []
    for row in sorted(cases, key=lambda r: r["case_id"]):
        case_blob.append(
            {
                "case_id": row["case_id"],
                "fixture_id": row["fixture_id"],
                "check_key": row["check_key"],
                "label": row["label"],
                "expect_abstain": bool(row.get("expect_abstain", False)),
                "runner": row.get("runner", "analyze"),
                "cohort": row.get("cohort") or infer_cohort(row),
            }
        )
    fixture_blob = {key: fixtures[key] for key in sorted(fixtures)}
    payload = {"cases": case_blob, "fixtures": fixture_blob}
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def manifest_cases_hash(cases: list[dict[str, Any]]) -> str:
    """Backward-compatible alias when fixtures omitted."""
    canonical: list[dict[str, Any]] = []
    for row in sorted(cases, key=lambda r: r["case_id"]):
        canonical.append(
            {
                "case_id": row["case_id"],
                "fixture_id": row["fixture_id"],
                "check_key": row["check_key"],
                "label": row["label"],
                "expect_abstain": bool(row.get("expect_abstain", False)),
                "runner": row.get("runner", "analyze"),
                "cohort": row.get("cohort") or infer_cohort(row),
            }
        )
    blob = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_manifest(manifest: dict[str, Any], *, fixture_ids: set[str]) -> list[dict[str, Any]]:
    version = manifest.get("version")
    if version != 1:
        raise ValueError("manifest.version must be 1")
    fixture_index = manifest.get("fixture_index", "fixtures.json")
    if Path(str(fixture_index)).name != str(fixture_index):
        raise ValueError("manifest.fixture_index must be basename only")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("manifest.cases must be a non-empty list")
    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    for row in cases:
        if not isinstance(row, dict):
            raise ValueError("each case must be an object")
        case_id = row.get("case_id")
        if not case_id or not isinstance(case_id, str):
            raise ValueError("case_id is required")
        if case_id in seen_ids:
            raise ValueError(f"duplicate case_id: {case_id}")
        seen_ids.add(case_id)
        fixture_id = row.get("fixture_id")
        if not fixture_id:
            raise ValueError(f"{case_id}: fixture_id required")
        validate_fixture_slug(str(fixture_id))
        if fixture_id not in fixture_ids:
            raise ValueError(f"{case_id}: unknown fixture_id {fixture_id}")
        check_key = row.get("check_key")
        if not check_key:
            raise ValueError(f"{case_id}: check_key required")
        validate_check_key(str(check_key))
        label = row.get("label")
        if label not in _ALLOWED_LABELS:
            raise ValueError(f"{case_id}: label must be positive|negative")
        runner = row.get("runner", "analyze")
        if runner not in _ALLOWED_RUNNERS:
            raise ValueError(f"{case_id}: invalid runner")
        cohort = row.get("cohort") or infer_cohort({**row, "case_id": case_id})
        validate_cohort(str(cohort))
        expect_abstain = bool(row.get("expect_abstain", False))
        validated.append(
            {
                "case_id": case_id,
                "fixture_id": str(fixture_id),
                "check_key": str(check_key),
                "label": label,
                "expect_abstain": expect_abstain,
                "runner": runner,
                "cohort": str(cohort),
            }
        )
    return validated


def load_manifest_bundle(manifest_path: Path) -> tuple[dict[str, Any], Path, dict[str, dict[str, Any]]]:
    manifest = load_manifest(manifest_path)
    fixture_path = resolve_fixture_index_path(manifest_path, str(manifest.get("fixture_index", "fixtures.json")))
    from benchmark_lib.fixtures import load_fixture_index

    fixtures = load_fixture_index(fixture_path)
    return manifest, fixture_path, fixtures