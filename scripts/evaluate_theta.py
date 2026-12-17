#!/usr/bin/env python3
"""Offline top-k accuracy from pre-generated Theta neighbor predictions (no inference).

This script **does not** load Theta weights or run ``encode_and_match``. Tensor
``sampling`` stats on inspection panels are unrelated to these accuracy metrics.

CLI (exact invocation)::

    python scripts/evaluate_theta.py \\
        --predictions PATH/to/preds.jsonl \\
        [--labels PATH/to/labels.jsonl] \\
        [--k 5] \\
        [--output PATH]

Arguments:
    --predictions   Required. JSONL; one object per line:
        ``{"id": "<str>", "neighbors": [{"model_id": "<str>", "score": <float>?}, ...]}``
        Neighbors are ranked by ``score`` descending when present; otherwise list order.
    --labels        Optional. JSONL; one object per line:
        ``{"id": "<str>", "true_model_id": "<str>"}``
        Lines with missing/empty ``true_model_id`` or ``true_model_id == "unknown"``
        (case-insensitive) are **excluded** from the denominator and counted in
        ``excluded_unknown_labels``. Omitted ``--labels`` yields metrics
        ``{"status": "unknown", "reason": "no labels"}`` (no accuracy scores).
    --k             Top-k for ``topk_accuracy`` (default: 5).
    --output        Write JSON report here; default stdout.

Exit codes:
    0 — success
    1 — malformed input (invalid JSONL or schema)
    2 — I/O error (missing file)

Stdout JSON shape (labels provided, denominator > 0)::

    {
      "metrics": {
        "top1_accuracy": <float>,
        "topk_accuracy": <float>,
        "k": <int>,
        "denominator": <int>,
        "excluded_unknown_labels": <int>,
        "disclosure": "unknown labels excluded from denominator"
      },
      "note": "sampling != accuracy; offline labeled evaluation only"
    }

When every labeled row is excluded or labels are absent, ``top1_accuracy`` and
``topk_accuracy`` are omitted (not fabricated as zero).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_UNKNOWN_TRUE = frozenset({"unknown", ""})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        rows.append(parsed)
    return rows


def _neighbor_ids(neighbors: object) -> list[str]:
    if not isinstance(neighbors, list):
        raise TypeError("neighbors must be a list")
    ranked: list[tuple[float, int, str]] = []
    for index, item in enumerate(neighbors):
        if not isinstance(item, dict):
            raise TypeError("neighbor entry must be an object")
        model_id = item.get("model_id")
        if model_id is None or str(model_id).strip() == "":
            raise ValueError("neighbor.model_id is required")
        score = item.get("score")
        if score is None:
            score = item.get("similarity_pct")
        order = float(score) if isinstance(score, (int, float)) else 0.0
        ranked.append((order, index, str(model_id)))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return [model_id for _, _, model_id in ranked]


def _parse_predictions(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    by_id: dict[str, list[str]] = {}
    for row in rows:
        row_id = row.get("id")
        if row_id is None or str(row_id).strip() == "":
            raise ValueError("prediction id is required")
        key = str(row_id)
        if key in by_id:
            raise ValueError(f"duplicate prediction id: {key}")
        by_id[key] = _neighbor_ids(row.get("neighbors"))
    return by_id


def _parse_labels(rows: list[dict[str, Any]]) -> dict[str, str]:
    by_id: dict[str, str] = {}
    for row in rows:
        row_id = row.get("id")
        if row_id is None or str(row_id).strip() == "":
            raise ValueError("label id is required")
        key = str(row_id)
        if key in by_id:
            raise ValueError(f"duplicate label id: {key}")
        true_id = row.get("true_model_id")
        if true_id is None:
            by_id[key] = ""
        else:
            by_id[key] = str(true_id)
    return by_id


def evaluate(
    predictions: dict[str, list[str]],
    labels: dict[str, str] | None,
    *,
    k: int,
) -> dict[str, Any]:
    if labels is None:
        return {
            "metrics": {"status": "unknown", "reason": "no labels"},
            "note": "sampling != accuracy; offline labeled evaluation only",
        }
    excluded = 0
    top1_hits = 0
    topk_hits = 0
    denominator = 0
    for row_id, true_model in labels.items():
        normalized = true_model.strip().lower()
        if normalized in _UNKNOWN_TRUE:
            excluded += 1
            continue
        if row_id not in predictions:
            raise ValueError(f"prediction missing for labeled id: {row_id}")
        neighbors = predictions[row_id]
        denominator += 1
        if neighbors and neighbors[0] == true_model:
            top1_hits += 1
        if true_model in neighbors[:k]:
            topk_hits += 1
    metrics: dict[str, Any] = {
        "k": k,
        "denominator": denominator,
        "excluded_unknown_labels": excluded,
        "disclosure": "unknown labels excluded from denominator",
    }
    if denominator > 0:
        metrics["top1_accuracy"] = top1_hits / denominator
        metrics["topk_accuracy"] = topk_hits / denominator
    return {
        "metrics": metrics,
        "note": "sampling != accuracy; offline labeled evaluation only",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Theta neighbor top-k accuracy (predictions JSONL only)."
    )
    parser.add_argument("--predictions", required=True, type=Path, help="Predictions JSONL path")
    parser.add_argument("--labels", type=Path, default=None, help="Optional labels JSONL path")
    parser.add_argument("--k", type=int, default=5, help="Top-k for topk_accuracy (default: 5)")
    parser.add_argument("--output", type=Path, default=None, help="Write report JSON (default: stdout)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.k < 1:
        print("error: --k must be >= 1", file=sys.stderr)
        return 1
    try:
        pred_rows = _read_jsonl(args.predictions)
        predictions = _parse_predictions(pred_rows)
        label_rows: list[dict[str, Any]] | None = None
        if args.labels is not None:
            label_rows = _read_jsonl(args.labels)
        labels = _parse_labels(label_rows) if label_rows is not None else None
        report = evaluate(predictions, labels, k=args.k)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        sys.stdout.write(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())