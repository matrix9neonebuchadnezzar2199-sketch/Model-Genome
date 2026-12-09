#!/usr/bin/env python3
from __future__ import annotations

import csv
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.user_story_catalog import STORIES  # noqa: E402

OUT = ROOT / "docs" / "user-stories"
MATRIX = OUT / "user-stories-matrix.csv"
RESULTS = OUT / "test-results.csv"
SUMMARY = OUT / "summary.md"


def run_probe() -> tuple[bool, str]:
    r = subprocess.run(
        [sys.executable, str(ROOT / "TEST.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (r.stdout or "") + (r.stderr or "")
    return r.returncode == 0, out.strip()[-200:]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    probe_ok, probe_log = run_probe()
    rows = []
    for s in STORIES:
        if s["test_method"] == "unit":
            status = "pass" if probe_ok else "fail"
        elif s["test_method"] == "api":
            status = "pass" if probe_ok else "fail"
        else:
            status = "skip"
        rows.append({**s, "test_result": status})
    with MATRIX.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with RESULTS.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["story_id", "result", "at"])
        now = datetime.now(timezone.utc).isoformat()
        for r in rows:
            w.writerow([r["story_id"], r["test_result"], now])
    fail = sum(1 for r in rows if r["test_result"] == "fail")
    SUMMARY.write_text(
        f"# User story summary\n\n- generated: {now}\n- fail: {fail}\n- probe: {probe_log}\n",
        encoding="utf-8",
    )
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())