#!/usr/bin/env python3
"""Phase 15 synthetic offline benchmark CLI (deterministic, in-process analyze_path)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = Path(__file__).resolve().parent
for entry in (_SCRIPTS, _REPO):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from benchmark_lib.runner import run_benchmark  # noqa: E402


def _pct(value: object) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{float(value) * 100:.1f}%"
    return "N/A"


def _wilson_ci(value: object) -> str:
    if value is None or value == "undefined":
        return "N/A"
    if isinstance(value, dict) and "low" in value and "high" in value:
        return f"{float(value['low']) * 100:.1f}–{float(value['high']) * 100:.1f}%"
    return "N/A"


def _paraphrase_positive_hits(report: dict[str, Any]) -> tuple[int, int]:
    total = 0
    hits = 0
    for row in report.get("cases", []):
        if row.get("cohort") != "paraphrase_intent" or row.get("label") != "positive":
            continue
        total += 1
        if row.get("outcome") == "tp":
            hits += 1
    return hits, total


def _markdown_report(report: dict) -> str:
    coverage = report["metrics"]["coverage"]
    para_hits, para_total = _paraphrase_positive_hits(report)
    lines = [
        "# Model-Genome benchmark run (synthetic dev suite)",
        "",
        report.get("disclosure", ""),
        "",
        report.get("abstention_explainer", ""),
        "",
        "Do not combine cohorts into one accuracy figure. See per-cohort table below.",
        "",
        f"- Ground truth hash: `{report.get('ground_truth_hash', '')}`",
        f"- Reproducible metrics SHA-256: `{report.get('reproducible_metrics_sha256', '')}`",
        f"- Cases: {coverage['cases_total']} total ({coverage.get('cases_paraphrase_intent', 0)} paraphrase_intent supplemental)",
        f"- Errors: {coverage['errors']}",
        "",
        "## Metrics by cohort",
        "",
        "| Cohort | TP | TN | FP | FN | Abstain | Precision | Recall | FPR | FNR | Wilson recall 95% |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for cohort, block in report.get("by_cohort", {}).items():
        abst = block.get("abstentions", {}).get("total", 0)
        wilson = block.get("wilson_ci", {})
        note_extra = ""
        if cohort == "paraphrase_intent":
            note_extra = f"; paraphrase positives {para_hits}/{para_total}"
        lines.append(
            f"| `{cohort}` | {block['tp']} | {block['tn']} | {block['fp']} | {block['fn']} | {abst} | "
            f"{_pct(block.get('precision'))} | {_pct(block.get('recall'))}{note_extra} | "
            f"{_pct(block.get('fpr'))} | {_pct(block.get('fnr'))} | {_wilson_ci(wilson.get('recall'))} |"
        )
    lines.extend(["", "### Cohort detail (case IDs)", ""])
    for cohort, block in report.get("by_cohort", {}).items():
        outcome_ids = block.get("outcome_case_ids", {})
        detail = block.get("abstentions_detail", {})
        lines.append(f"**{cohort}** — {block.get('note', '')}")
        lines.append(
            f"TP `{outcome_ids.get('tp', [])}` TN `{outcome_ids.get('tn', [])}` "
            f"FP `{outcome_ids.get('fp', [])}` FN `{outcome_ids.get('fn', [])}`"
        )
        if cohort == "paraphrase_intent":
            lines.append(
                f"Known paraphrase intent recall on frozen positives: **{para_hits}/{para_total}** "
                f"(miss: `{outcome_ids.get('fn', [])}`)."
            )
        lines.append(
            f"Abstain expected OK `{detail.get('expected_ok_case_ids', [])}` miss "
            f"`{detail.get('expected_miss_case_ids', [])}` unexpected `{detail.get('unexpected_case_ids', [])}`"
        )
        lines.append("")
    legacy = report.get("metrics", {})
    lines.extend(
        [
            "## Legacy JSON pool (not for Markdown accuracy)",
            "",
            f"`metrics.reporting_role`: {legacy.get('reporting_role')} — "
            f"includes `{legacy.get('included_cohorts')}`, excludes `{legacy.get('excluded_cohorts')}`.",
            "",
            "## Reproduction",
            "",
            "```text",
            report.get("reproduction", {}).get("cli", ""),
            "```",
            "",
        ]
    )
    trimmed = list(lines)
    while trimmed and trimmed[-1].strip() == "":
        trimmed.pop()
    return "\n".join(line.rstrip() for line in trimmed) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline synthetic check-level benchmark.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to manifest.json")
    parser.add_argument("--fixture-index", type=Path, default=None, help="Override fixtures.json path")
    parser.add_argument("--report", type=Path, required=True, help="Write JSON report")
    parser.add_argument("--markdown", type=Path, default=None, help="Optional markdown summary")
    parser.add_argument("--subset", type=str, default=None, help="Only run case_id prefixes")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on first fixture/analyze error")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.manifest.is_file():
        print(f"error: manifest not found: {args.manifest}", file=sys.stderr)
        return 2
    if args.fixture_index is not None:
        manifest_dir = args.manifest.resolve().parent
        if args.fixture_index.resolve().parent != manifest_dir:
            print("error: fixture-index must be sibling of manifest", file=sys.stderr)
            return 1
    try:
        report = run_benchmark(
            args.manifest.resolve(),
            fixture_index_path=args.fixture_index.resolve() if args.fixture_index else None,
            subset=args.subset,
            fail_fast=args.fail_fast,
        )
    except (ValueError, TypeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(payload + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown_report(report), encoding="utf-8")
    return 0 if report["metrics"]["coverage"]["errors"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())