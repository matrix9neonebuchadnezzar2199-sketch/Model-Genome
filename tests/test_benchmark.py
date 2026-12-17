"""Phase 15 benchmark harness shape and determinism tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from benchmark_lib.manifest import load_manifest, validate_manifest  # noqa: E402
from benchmark_lib.runner import run_benchmark  # noqa: E402
from benchmark_lib.security import resolve_fixture_index_path, validate_fixture_slug  # noqa: E402

_MANIFEST = _ROOT / "data" / "benchmark" / "manifest.json"
_FIXTURES = _ROOT / "data" / "benchmark" / "fixtures.json"


def test_manifest_validates_all_check_keys_and_slugs() -> None:
    manifest = load_manifest(_MANIFEST)
    fixtures = json.loads(_FIXTURES.read_text(encoding="utf-8"))["fixtures"]
    for fixture_id in fixtures:
        validate_fixture_slug(fixture_id)
    cases = validate_manifest(manifest, fixture_ids=set(fixtures))
    assert len(cases) >= 85
    assert all("cohort" in row for row in cases)


def test_fixture_index_must_be_sibling_only() -> None:
    with pytest.raises(ValueError, match="bare sibling"):
        resolve_fixture_index_path(_MANIFEST, "../fixtures.json")


def test_benchmark_metrics_shape_and_determinism() -> None:
    first = run_benchmark(_MANIFEST)
    second = run_benchmark(_MANIFEST)
    assert first["reproducible_metrics_sha256"] == second["reproducible_metrics_sha256"]
    m = first["metrics"]
    for key in ("tp", "tn", "fp", "fn", "precision", "recall", "fpr", "fnr", "conservative_recall"):
        assert key in m
    assert m.get("excluded_cohorts") == ["paraphrase_intent"]
    assert m.get("not_cross_task_accuracy") is True
    assert "wilson_ci" in m
    assert "by_cohort" in first
    assert "paraphrase_intent" in first["by_cohort"]
    assert first["peak_python_mib"] >= 0
    assert "peak_rss_mb" not in first
    assert m["coverage"]["errors"] == 0


def test_abstention_not_counted_as_tn() -> None:
    report = run_benchmark(_MANIFEST, subset="sc-modelfile-abstain")
    modelfile_rows = [row for row in report["cases"] if row["check_key"] == "supply_chain:modelfile"]
    assert len(modelfile_rows) == 3
    assert all(row["prediction"] == "abstain" for row in modelfile_rows)
    assert report["metrics"]["tn"] == 0
    assert report["metrics"]["abstentions"]["negative_labeled"] == 3


def test_manifest_unknown_check_key_rejected() -> None:
    manifest = load_manifest(_MANIFEST)
    bad = dict(manifest)
    bad["cases"] = list(manifest["cases"]) + [
        {
            "case_id": "bad-key",
            "fixture_id": "meta-neg-a",
            "check_key": "supply_chain:not_a_real_id",
            "label": "negative",
            "cohort": "supply_signal_rows_1_8",
        }
    ]
    fixtures = json.loads(_FIXTURES.read_text(encoding="utf-8"))["fixtures"]
    with pytest.raises(ValueError, match="unknown supply_chain"):
        validate_manifest(bad, fixture_ids=set(fixtures))


def test_forbidden_sidecar_rejected() -> None:
    from benchmark_lib.fixtures import load_fixture_index

    raw = json.loads(_FIXTURES.read_text(encoding="utf-8"))
    raw["fixtures"]["evil-sidecar"] = {
        "kind": "gguf",
        "sidecar": {"../../passwd": "x"},
    }
    path = _ROOT / "data" / "benchmark" / "_tmp_fixtures.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="forbidden sidecar"):
            load_fixture_index(path)
    finally:
        path.unlink(missing_ok=True)