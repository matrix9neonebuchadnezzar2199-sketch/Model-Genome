#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.user_story_catalog import STORIES  # noqa: E402

OUT = ROOT / "docs" / "user-stories"
MATRIX = OUT / "user-stories-matrix.csv"
RESULTS = OUT / "test-results.csv"
SUMMARY = OUT / "summary.md"

_MATRIX_FIELDS = [
    "story_id",
    "epic",
    "feature",
    "route",
    "persona",
    "user_story",
    "precondition",
    "steps",
    "expected_behavior",
    "apis",
    "impl_status",
    "test_method",
    "test_refs",
    "test_result",
]

_PATH_RE = re.compile(r"(?:[A-Za-z]:)?[\\/][^\s:,]+")
_FAILED_RE = re.compile(r"::(?P<name>\w+)\s+-\s+(?P<msg>.+)$")


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


def _sanitize_log_line(line: str) -> str:
    line = _PATH_RE.sub("", line)
    return _collapse_ws(line.strip())


def _short_pytest_error(stdout: str, stderr: str, target: str) -> str:
    combined = (stdout or "") + "\n" + (stderr or "")
    fallback = target.rsplit("::", 1)[-1] if "::" in target else target.rsplit("/", 1)[-1]
    for line in reversed(combined.splitlines()):
        clean = _sanitize_log_line(line)
        if not clean:
            continue
        if "FAILED" not in clean and "ERROR" not in clean and "AssertionError" not in clean:
            continue
        match = _FAILED_RE.search(clean)
        if match:
            return f"{match.group('name')}:{_collapse_ws(match.group('msg'))[:100]}"
        if len(clean) > 120:
            clean = clean[:120]
        return f"{fallback}:{clean}"
    return f"{fallback}:pytest failed"


def _story_row(story: dict, test_result: str) -> dict:
    row = {k: story.get(k, "") for k in _MATRIX_FIELDS if k != "test_result"}
    row["test_result"] = test_result
    return row


def run_probe() -> tuple[bool, str]:
    r = subprocess.run(
        [sys.executable, str(ROOT / "TEST.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (r.stdout or "") + (r.stderr or "")
    tail = _sanitize_log_line(out.strip()[-200:]) if out.strip() else "ok"
    return r.returncode == 0, tail


def run_pytest(target: str, cache: dict[str, tuple[bool, str]]) -> tuple[bool, str]:
    if target in cache:
        return cache[target]
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", target],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if r.returncode == 0:
        cache[target] = (True, "")
    else:
        cache[target] = (False, _short_pytest_error(r.stdout, r.stderr, target))
    return cache[target]


def _evaluate_story(
    story: dict,
    *,
    probe_ok: bool,
    pytest_cache: dict[str, tuple[bool, str]],
) -> tuple[str, str]:
    refs = (story.get("test_refs") or "").strip()
    if refs:
        targets = [t.strip() for t in refs.split(";") if t.strip()]
        if not targets:
            return "skip", ""
        errors: list[str] = []
        for t in targets:
            ok, err = run_pytest(t, pytest_cache)
            if not ok:
                errors.append(err)
        if errors:
            return "fail", errors[0]
        return "pass", ""
    method = story.get("test_method", "")
    if method in ("unit", "api"):
        if probe_ok:
            return "pass", ""
        return "fail", "probe:TEST.py failed"
    return "skip", ""


def _epic_lines(rows: list[dict]) -> list[str]:
    by_epic: dict[str, Counter[str]] = {}
    for row in rows:
        epic = row.get("epic") or "?"
        by_epic.setdefault(epic, Counter())[row["test_result"]] += 1
    lines: list[str] = []
    for epic in sorted(by_epic):
        counts = by_epic[epic]
        lines.append(
            f"- {epic}: pass {counts.get('pass', 0)} skip {counts.get('skip', 0)} fail {counts.get('fail', 0)}"
        )
    return lines


def write_outputs(
    rows: list[dict],
    *,
    probe_log: str = "",
    failures: list[tuple[str, str]] | None = None,
) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with MATRIX.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_MATRIX_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    now = datetime.now(timezone.utc).isoformat()
    with RESULTS.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["story_id", "result", "at"])
        for r in rows:
            w.writerow([r["story_id"], r["test_result"], now])
    totals = Counter(r["test_result"] for r in rows)
    fail = totals.get("fail", 0)
    body = [
        "# User story summary",
        "",
        "- catalog: scripts/user_story_catalog.py (v1.4.0 WS DNA-030..036)",
        f"- generated: {now}",
        f"- total: {len(rows)} pass: {totals.get('pass', 0)} skip: {totals.get('skip', 0)} fail: {fail}",
        f"- probe: {probe_log or 'ok'}",
        "",
        "## by epic",
        *_epic_lines(rows),
    ]
    if failures:
        body.extend(["", "## failures"])
        for story_id, detail in failures:
            body.append(f"- {story_id}: {detail}")
    SUMMARY.write_text("\n".join(body) + "\n", encoding="utf-8")
    return 1 if fail else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run All_Status user stories for Model-Genome")
    parser.add_argument(
        "--matrix-only",
        action="store_true",
        help="Regenerate CSV/matrix from catalog without running TEST.py or pytest",
    )
    args = parser.parse_args()

    if args.matrix_only:
        rows = [_story_row(s, "pending") for s in STORIES]
        write_outputs(rows)
        return 0

    probe_ok, probe_log = run_probe()
    pytest_cache: dict[str, tuple[bool, str]] = {}
    rows: list[dict] = []
    failures: list[tuple[str, str]] = []
    for story in STORIES:
        result, detail = _evaluate_story(story, probe_ok=probe_ok, pytest_cache=pytest_cache)
        rows.append(_story_row(story, result))
        if result == "fail" and detail:
            failures.append((story["story_id"], detail))
    return write_outputs(rows, probe_log=probe_log, failures=failures)


if __name__ == "__main__":
    raise SystemExit(main())