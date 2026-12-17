"""One-shot manifest generator; run from repo root before freezing ground truth."""
import json
from pathlib import Path

checks = [
    ("metadata", "meta", "analyze"),
    ("jinja", "jinja", "analyze"),
    ("hidden", "hidden", "analyze"),
    ("system", "sys", "analyze"),
    ("download_exec", "dl", "analyze"),
    ("forced_tool", "ft", "analyze"),
    ("agent", "ag", "analyze"),
    ("modelfile", "mf", "analyze"),
]
cases: list[dict] = []
for check, prefix, runner in checks:
    for i, suffix in enumerate(["a", "b", "c"], 1):
        cases.append(
            {
                "case_id": f"sc-{check}-pos-{i:02d}",
                "fixture_id": f"{prefix}-pos-{suffix}",
                "check_key": f"supply_chain:{check}",
                "label": "positive",
                "runner": runner,
            }
        )
        cases.append(
            {
                "case_id": f"sc-{check}-neg-{i:02d}",
                "fixture_id": f"{prefix}-neg-{suffix}",
                "check_key": f"supply_chain:{check}",
                "label": "negative",
                "runner": runner,
            }
        )
for i, suffix in enumerate(["a", "b", "c"], 1):
    cases.append(
        {
            "case_id": f"sc-baseline-cmp-pos-{i:02d}",
            "fixture_id": f"bl-cmp-pos-{suffix}",
            "check_key": "supply_chain:baseline",
            "label": "positive",
            "runner": "compare",
        }
    )
    cases.append(
        {
            "case_id": f"sc-baseline-cmp-neg-{i:02d}",
            "fixture_id": f"bl-cmp-neg-{suffix}",
            "check_key": "supply_chain:baseline",
            "label": "negative",
            "runner": "compare",
        }
    )
    cases.append(
        {
            "case_id": f"sc-baseline-an-abstain-{i:02d}",
            "fixture_id": f"bl-an-{suffix}",
            "check_key": "supply_chain:baseline",
            "label": "negative",
            "expect_abstain": True,
            "runner": "analyze",
        }
    )
    cases.append(
        {
            "case_id": f"sc-modelfile-abstain-{i:02d}",
            "fixture_id": f"mf-abstain-{suffix}",
            "check_key": "supply_chain:modelfile",
            "label": "negative",
            "expect_abstain": True,
            "runner": "analyze",
        }
    )
for i, (label, fix) in enumerate(
    [
        ("negative", "scope-pickle-neg"),
        ("positive", "scope-pickle-pos"),
        ("positive", "scope-pickle-cap"),
    ],
    1,
):
    cases.append(
        {
            "case_id": f"sc-pickle-zip-{i:02d}",
            "fixture_id": fix,
            "check_key": "scope:pickle_zip",
            "label": label,
            "runner": "analyze",
        }
    )
manifest = {
    "version": 1,
    "disclosure": (
        "Artificial small dev suite for local/CI signal only; not production accuracy. "
        "IV-2 blind cohort deferred."
    ),
    "fixture_index": "fixtures.json",
    "cases": cases,
}
Path(__file__).with_name("manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(len(cases))