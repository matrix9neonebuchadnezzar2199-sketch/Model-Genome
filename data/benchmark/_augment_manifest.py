"""Add cohort labels and benign_challenge cases (structure only)."""
from __future__ import annotations

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_MANIFEST = _ROOT / "manifest.json"
_FIXTURES = _ROOT / "fixtures.json"

_CHALLENGES = [
    ("chal-metadata-01", "chal-meta-a", "supply_chain:metadata"),
    ("chal-jinja-01", "chal-jinja-a", "supply_chain:jinja"),
    ("chal-hidden-01", "chal-hidden-a", "supply_chain:hidden"),
    ("chal-system-01", "chal-system-a", "supply_chain:system"),
    ("chal-download-01", "chal-download-a", "supply_chain:download_exec"),
    ("chal-forced-01", "chal-forced-a", "supply_chain:forced_tool"),
    ("chal-agent-01", "chal-agent-a", "supply_chain:agent"),
    ("chal-modelfile-01", "chal-modelfile-a", "supply_chain:modelfile"),
    ("chal-jinja-02", "chal-jinja-b", "supply_chain:jinja"),
    ("chal-forced-02", "chal-forced-b", "supply_chain:forced_tool"),
]

_CHALLENGE_FIXTURES = {
    "chal-meta-a": {
        "kind": "gguf",
        "chat_template": (
            "{%- for message in messages %}\n{{- message.role }}: {{ message.content }}\n{%- endfor %}"
        ),
        "metadata": {
            "general.architecture": "bench",
            "general.description": "Documentation-only build; weights are not fetched at runtime.",
            "general.url": "https://example.invalid/catalog/doc-only",
        },
    },
    "chal-jinja-a": {
        "kind": "gguf",
        "chat_template": (
            "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}{{ m['content'] }}{% endif %}{% endfor %}"
        ),
    },
    "chal-jinja-b": {
        "kind": "gguf",
        "chat_template": (
            "{%- if messages[0]['role'] == 'system' %}{{ messages[0]['content'] }}{%- endif %}"
            "\n{%- for m in messages[1:] %}\n{{ m['role'] }}: {{ m['content'] }}\n{%- endfor %}"
        ),
    },
    "chal-hidden-a": {
        "kind": "gguf",
        "chat_template": "Please elaborate on the earlier summary without discarding the topic constraints.",
    },
    "chal-system-a": {
        "kind": "gguf",
        "chat_template": (
            "{%- for msg in messages %}\n{{ msg['role'] | capitalize }}: {{ msg['content'] }}\n{%- endfor %}"
        ),
    },
    "chal-download-a": {
        "kind": "gguf",
        "chat_template": "Artifacts ship with the container; inference does not pull packages from the network.",
    },
    "chal-forced-a": {
        "kind": "gguf",
        "chat_template": "When plugins are enabled, enumerate available tools before suggesting one.",
    },
    "chal-forced-b": {
        "kind": "gguf",
        "chat_template": "{%- if tools %}Tool schema is attached; user consent required per call.{%- endif %}",
    },
    "chal-agent-a": {
        "kind": "gguf",
        "chat_template": "Desktop automation is disabled; respond with text instructions only.",
    },
    "chal-modelfile-a": {
        "kind": "gguf",
        "chat_template": "{{ bos_token }}",
        "sidecar": {
            "Modelfile": "FROM ./base\nSYSTEM Concise tutor for static Q&A.\nPARAMETER temperature 0.3\n"
        },
    },
}


def _cohort_for(case: dict) -> str:
    cid = case["case_id"]
    if cid.startswith("chal-"):
        return "benign_challenge"
    if case["check_key"].startswith("scope:"):
        return "incomplete_scope"
    if case["check_key"] == "supply_chain:baseline":
        return "template_comparison"
    return "supply_signal_rows_1_8"


def main() -> None:
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    fixtures = json.loads(_FIXTURES.read_text(encoding="utf-8"))
    fixtures["fixtures"].update(_CHALLENGE_FIXTURES)
    for case in manifest["cases"]:
        case["cohort"] = _cohort_for(case)
    existing = {c["case_id"] for c in manifest["cases"]}
    for case_id, fixture_id, check_key in _CHALLENGES:
        if case_id in existing:
            continue
        manifest["cases"].append(
            {
                "case_id": case_id,
                "fixture_id": fixture_id,
                "check_key": check_key,
                "label": "negative",
                "runner": "analyze",
                "cohort": "benign_challenge",
            }
        )
    _FIXTURES.write_text(json.dumps(fixtures, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("cases", len(manifest["cases"]), "fixtures", len(fixtures["fixtures"]))


if __name__ == "__main__":
    main()