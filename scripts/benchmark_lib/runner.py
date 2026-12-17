"""Execute benchmark cases and aggregate metrics."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import tracemalloc
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from benchmark_lib.fixtures import load_fixture_index, materialize_fixture, resolve_runner_path
from benchmark_lib.keys import _AGGREGATE_ELIGIBLE_COHORTS
from benchmark_lib.manifest import ground_truth_hash, load_manifest_bundle, validate_manifest
from benchmark_lib.metrics import ScoreBucket, bucket_to_metrics
from benchmark_lib.predict import extract_prediction
from model_genome.scan.compare import compare_models
from model_genome.scan.pipeline import analyze_path

_REPRO_EXCLUDE_KEYS = frozenset({"elapsed_sec", "peak_python_mib", "timing_note"})
_COHORT_NOTES = {
    "supply_signal_rows_1_8": "Supply-chain rows 1–8 (single-model static signals). Not malware detection.",
    "template_comparison": "Row 9 baseline / template comparison (A/B). Not malware detection.",
    "incomplete_scope": "Inspection-scope honesty (partial/not_checked). Not a malware-detection metric.",
    "benign_challenge": "Independent benign phrasing challenge (FPR stress). Labels frozen before runs.",
    "paraphrase_intent": (
        "Supplemental paraphrase intent classification (EN/JP). Frozen labels; excluded from top-level "
        "aggregate. Not malware detection."
    ),
}


@contextmanager
def _benchmark_mode() -> Iterator[None]:
    prior = os.environ.get("MODEL_GENOME_BENCHMARK")
    os.environ["MODEL_GENOME_BENCHMARK"] = "1"
    try:
        yield
    finally:
        if prior is None:
            os.environ.pop("MODEL_GENOME_BENCHMARK", None)
        else:
            os.environ["MODEL_GENOME_BENCHMARK"] = prior


def _stable_metrics_digest(report: dict[str, Any]) -> str:
    def scrub(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: scrub(v) for k, v in obj.items() if k not in _REPRO_EXCLUDE_KEYS}
        if isinstance(obj, list):
            return [scrub(x) for x in obj]
        return obj

    payload = scrub(
        {
            "ground_truth_hash": report.get("ground_truth_hash"),
            "by_cohort": report.get("by_cohort"),
            "metrics": report.get("metrics"),
            "per_check": report.get("per_check"),
            "cases": [
                {
                    "case_id": row.get("case_id"),
                    "cohort": row.get("cohort"),
                    "outcome": row.get("outcome"),
                    "prediction": row.get("prediction"),
                    "raw": row.get("raw"),
                }
                for row in report.get("cases", [])
            ],
        }
    )
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _score_row(*, label: str, expect_abstain: bool, prediction: str) -> str:
    if expect_abstain:
        return "abstain_expected_ok" if prediction == "abstain" else "abstain_expected_miss"
    if prediction == "abstain":
        return "abstained"
    if label == "positive":
        return "tp" if prediction == "positive" else "fn"
    return "tn" if prediction == "negative" else "fp"


def _apply_outcome(bucket: ScoreBucket, *, case_id: str, label: str, outcome: str) -> None:
    if outcome == "abstain_expected_ok":
        bucket.expected_abstain_ok.append(case_id)
        if label == "positive":
            bucket.abstain_positive += 1
        else:
            bucket.abstain_negative += 1
    elif outcome == "abstain_expected_miss":
        bucket.expected_abstain_miss.append(case_id)
        if label == "positive":
            bucket.fn += 1
        else:
            bucket.fp += 1
    elif outcome == "abstained":
        bucket.unexpected_abstain.append(case_id)
        if label == "positive":
            bucket.abstain_positive += 1
        else:
            bucket.abstain_negative += 1
    elif outcome in ("tp", "tn", "fp", "fn"):
        setattr(bucket, outcome, getattr(bucket, outcome) + 1)


def _outcome_case_ids(case_rows: list[dict[str, Any]], cohort: str) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = defaultdict(list)
    for row in case_rows:
        if row.get("cohort") != cohort:
            continue
        outcome = row.get("outcome")
        if outcome in ("tp", "tn", "fp", "fn", "abstained", "abstain_expected_miss"):
            buckets[str(outcome)].append(str(row["case_id"]))
    for key in buckets:
        buckets[key].sort()
    return dict(buckets)


def run_benchmark(
    manifest_path: Path,
    *,
    fixture_index_path: Path | None = None,
    subset: str | None = None,
    fail_fast: bool = False,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    if fixture_index_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fixture_path = fixture_index_path.resolve()
        if fixture_path.parent != manifest_path.parent:
            raise ValueError("fixture-index must be sibling of manifest")
        fixtures = load_fixture_index(fixture_path)
    else:
        manifest, _fixture_path, fixtures = load_manifest_bundle(manifest_path)

    cases = validate_manifest(manifest, fixture_ids=set(fixtures))
    if subset:
        cases = [row for row in cases if row["case_id"].startswith(subset)]
    gt_hash = ground_truth_hash(cases, fixtures)
    started = time.perf_counter()
    peak_python_mib = 0.0
    case_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    per_check: dict[str, ScoreBucket] = {}
    cohort_buckets: dict[str, ScoreBucket] = {}
    aggregate = ScoreBucket()

    tracemalloc.start()
    try:
        with _benchmark_mode():
            with tempfile.TemporaryDirectory(prefix="mg-bench-") as tmp:
                work_root = Path(tmp)
                materialized: dict[str, dict[str, str]] = {}
                for fixture_id in {row["fixture_id"] for row in cases}:
                    try:
                        materialized[fixture_id] = materialize_fixture(fixtures[fixture_id], work_root, fixture_id)
                    except Exception as exc:  # noqa: BLE001
                        materialized[fixture_id] = {"error": str(exc)}

                for row in cases:
                    case_id = row["case_id"]
                    cohort = row["cohort"]
                    check_key = row["check_key"]
                    check_bucket = per_check.setdefault(check_key, ScoreBucket())
                    cohort_bucket = cohort_buckets.setdefault(cohort, ScoreBucket())

                    paths = materialized.get(row["fixture_id"], {})
                    if "error" in paths:
                        errors.append(case_id)
                        case_rows.append(
                            {
                                "case_id": case_id,
                                "cohort": cohort,
                                "check_key": check_key,
                                "label": row["label"],
                                "expect_abstain": row["expect_abstain"],
                                "outcome": "error",
                                "error": paths["error"],
                            }
                        )
                        if fail_fast:
                            break
                        continue
                    try:
                        if row["runner"] == "compare":
                            path_a = resolve_runner_path(work_root, row["fixture_id"], paths["path_a"])
                            path_b = resolve_runner_path(work_root, row["fixture_id"], paths["path_b"])
                            report = compare_models(str(path_a), str(path_b))
                        else:
                            path = resolve_runner_path(work_root, row["fixture_id"], paths["path"])
                            report = analyze_path(str(path))
                        prediction, raw = extract_prediction(report, check_key)
                        outcome = _score_row(
                            label=row["label"],
                            expect_abstain=row["expect_abstain"],
                            prediction=prediction,
                        )
                        case_rows.append(
                            {
                                "case_id": case_id,
                                "cohort": cohort,
                                "check_key": check_key,
                                "label": row["label"],
                                "expect_abstain": row["expect_abstain"],
                                "prediction": prediction,
                                "raw": raw,
                                "outcome": outcome,
                            }
                        )
                        if outcome != "error":
                            _apply_outcome(
                                cohort_bucket, case_id=case_id, label=row["label"], outcome=outcome
                            )
                            if cohort in _AGGREGATE_ELIGIBLE_COHORTS:
                                _apply_outcome(
                                    aggregate, case_id=case_id, label=row["label"], outcome=outcome
                                )
                                _apply_outcome(
                                    check_bucket, case_id=case_id, label=row["label"], outcome=outcome
                                )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(case_id)
                        case_rows.append(
                            {
                                "case_id": case_id,
                                "cohort": cohort,
                                "check_key": check_key,
                                "label": row["label"],
                                "expect_abstain": row["expect_abstain"],
                                "outcome": "error",
                                "error": str(exc),
                            }
                        )
                        if fail_fast:
                            break
                peak_python_mib = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
    finally:
        tracemalloc.stop()

    elapsed = time.perf_counter() - started
    evaluated = sum(1 for row in case_rows if row.get("outcome") != "error")
    frozen_n = sum(1 for row in cases if row["cohort"] in _AGGREGATE_ELIGIBLE_COHORTS)
    metrics: dict[str, Any] = {
        "reporting_role": "legacy_partial_aggregate",
        "included_cohorts": sorted(_AGGREGATE_ELIGIBLE_COHORTS),
        "excluded_cohorts": ["paraphrase_intent"],
        "not_cross_task_accuracy": True,
        **bucket_to_metrics(aggregate),
    }
    metrics["coverage"] = {
        "cases_total": len(cases),
        "cases_frozen_aggregate": frozen_n,
        "cases_paraphrase_intent": sum(1 for row in cases if row["cohort"] == "paraphrase_intent"),
        "cases_evaluated": evaluated,
        "errors": len(errors),
        "error_case_ids": sorted(errors),
    }
    metrics["disclaimer"] = (
        "Legacy block pools only included_cohorts. Use by_cohort for honest per-task metrics."
    )
    by_cohort: dict[str, Any] = {}
    for name, bucket in sorted(cohort_buckets.items()):
        block = {
            "note": _COHORT_NOTES.get(name, ""),
            **bucket_to_metrics(bucket),
            "outcome_case_ids": _outcome_case_ids(case_rows, name),
        }
        by_cohort[name] = block

    report: dict[str, Any] = {
        "disclosure": manifest.get(
            "disclosure",
            "Artificial small dev suite; not production accuracy. IV-2 deferred.",
        ),
        "manifest_version": manifest.get("version"),
        "ground_truth_hash": gt_hash,
        "reproduction": {
            "cli": "python scripts/benchmark.py --manifest data/benchmark/manifest.json --report OUT.json",
            "manifest": "data/benchmark/manifest.json",
            "fixture_index": str(manifest.get("fixture_index", "fixtures.json")),
        },
        "metrics": metrics,
        "by_cohort": by_cohort,
        "per_check": {key: bucket_to_metrics(bucket) for key, bucket in sorted(per_check.items())},
        "cases": case_rows,
        "elapsed_sec": round(elapsed, 4),
        "peak_python_mib": round(peak_python_mib, 3),
        "timing_note": "peak_python_mib uses Python tracemalloc; platform variance expected",
        "abstention_explainer": (
            "Initial abstentions: baseline row-9 on single analyze is unavailable (no user baseline). "
            "Modelfile absent is not_applicable; degraded templates may be partial/unavailable. "
            "expect_abstain rows are excluded from TP/TN; expected vs unexpected abstentions are tracked."
        ),
    }
    report["reproducible_metrics_sha256"] = _stable_metrics_digest(report)
    return report