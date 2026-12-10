"""v0.9.1–v0.9.2 regression: enroll, HTML escape, history rotation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from model_genome.broker.app import app
from model_genome.cli import main
from model_genome.history import list_entries, record_analysis
from model_genome.references.store import delete_user_reference, enroll_model, list_user_references
from model_genome.report_export import render_analysis_html, render_compare_html
from model_genome.scan.pipeline import analyze_path
from model_genome.schema.report import ModelCompareResult
from tests.fixtures.gguf_builder import write_minimal_gguf

_SCRIPT = "<script>alert(1)</script>"
_ESCAPED_SCRIPT = "&lt;script&gt;alert(1)&lt;/script&gt;"


def _enrolled_match(client: TestClient, model: Path, model_id: str) -> None:
    enrolled = client.post(
        "/api/references/enroll",
        json={"path": str(model), "model_id": model_id, "repo": "lab/repo"},
    )
    assert enrolled.status_code == 200, enrolled.text
    assert enrolled.json()["tensor_hashes"] >= 1
    analyzed = client.post("/api/analyze", json={"path": str(model)})
    assert analyzed.status_code == 200, analyzed.text
    lineage = analyzed.json()["dna_lineage"]
    assert lineage["primary_match"] == model_id
    assert lineage["primary_pct"] == 100.0
    assert lineage["method_summary"] == "tensor_blake2b"


def test_cli_enroll_then_exact_dna_then_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "cli.gguf"
    write_minimal_gguf(model)
    before = model.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        ["model-genome", "--enroll", str(model), "--name", "lab/cli-model", "--repo", "lab/repo"],
    )
    main()
    assert model.read_bytes() == before
    listed = list_user_references()
    assert [row["model_id"] for row in listed] == ["lab/cli-model"]
    report = analyze_path(str(model))
    assert report.dna_lineage.primary_match == "lab/cli-model"
    assert report.dna_lineage.primary_pct == 100.0
    assert report.dna_lineage.method_summary == "tensor_blake2b"
    assert delete_user_reference("lab/cli-model") is True
    assert list_user_references() == []
    again = analyze_path(str(model))
    assert again.dna_lineage.primary_match != "lab/cli-model"


def test_cli_enroll_requires_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "cli.gguf"
    write_minimal_gguf(model)
    monkeypatch.setattr(sys, "argv", ["model-genome", "--enroll", str(model)])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2


def test_api_enroll_blake2b_then_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "api.gguf"
    write_minimal_gguf(model)
    before = model.read_bytes()
    client = TestClient(app)
    _enrolled_match(client, model, "lab/api-model")
    assert model.read_bytes() == before
    listed = client.get("/api/references")
    assert listed.status_code == 200
    ids = [row["model_id"] for row in listed.json()["user"]]
    assert ids == ["lab/api-model"]
    removed = client.delete("/api/references/lab/api-model")
    assert removed.status_code == 200, removed.text
    assert client.get("/api/references").json()["user"] == []
    missing = client.delete("/api/references/lab/api-model")
    assert missing.status_code == 404


@pytest.mark.parametrize(
    "model_id",
    ["../escape", "has space", "", "bad\nid", "a\\b"],
)
def test_enroll_rejects_invalid_model_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str
) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "api.gguf"
    write_minimal_gguf(model)
    with pytest.raises(ValueError):
        enroll_model(model, model_id)
    response = TestClient(app).post(
        "/api/references/enroll",
        json={"path": str(model), "model_id": model_id},
    )
    assert response.status_code == 400


def test_enroll_rejects_non_gguf_and_missing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    other = tmp_path / "notes.txt"
    other.write_text("not a model\n", encoding="utf-8")
    client = TestClient(app)
    rejected = client.post(
        "/api/references/enroll",
        json={"path": str(other), "model_id": "lab/notes"},
    )
    assert rejected.status_code == 400
    assert "GGUF" in rejected.json()["detail"]
    missing = client.post(
        "/api/references/enroll",
        json={"path": str(tmp_path / "absent.gguf"), "model_id": "lab/absent"},
    )
    assert missing.status_code == 400


def test_export_html_escapes_script_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "xss.gguf"
    write_minimal_gguf(model)
    report = analyze_path(str(model))
    report.notes = [_SCRIPT]
    report.dna_lineage.primary_match = _SCRIPT
    report.file_guard["before_sha256"] = "<img src=x onerror=alert(1)>"
    page = render_analysis_html(report)
    assert "<script>" not in page
    assert "<img" not in page
    assert page.count(_ESCAPED_SCRIPT) >= 2

    compared = render_compare_html(
        ModelCompareResult(path_a=_SCRIPT, path_b="b&b.gguf", similarity_pct=12.5)
    )
    assert "<script>" not in compared
    assert _ESCAPED_SCRIPT in compared
    assert "b&amp;b.gguf" in compared

    client = TestClient(app)
    exported = client.post(
        "/api/export/html",
        json={"kind": "analyze", "payload": report.model_dump()},
    )
    assert exported.status_code == 200, exported.text
    assert "<script>" not in exported.json()["html"]
    assert _ESCAPED_SCRIPT in exported.json()["html"]
    bad_kind = client.post("/api/export/html", json={"kind": "nope", "payload": {}})
    assert bad_kind.status_code == 400
    bad_payload = client.post("/api/export/html", json={"kind": "analyze", "payload": {}})
    assert bad_payload.status_code == 400


def test_cli_analyze_writes_json_and_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "out.gguf"
    write_minimal_gguf(model)
    out_json = tmp_path / "report.json"
    out_html = tmp_path / "report.html"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "model-genome",
            "--analyze",
            str(model),
            "--out-json",
            str(out_json),
            "--out-html",
            str(out_html),
        ],
    )
    main()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["job"]["status"] == "completed"
    page = out_html.read_text(encoding="utf-8")
    assert "Model-Genome Analysis Report" in page
    assert "<script>" not in page
    assert list_entries()


def test_history_rotates_to_fifty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "hist.gguf"
    write_minimal_gguf(model)
    report = analyze_path(str(model))
    ids = [record_analysis(report, path=f"model-{index}.gguf") for index in range(51)]
    entries = list_entries()
    assert len(entries) == 50
    assert entries[0]["entry_id"] == ids[-1]
    assert entries[-1]["entry_id"] == ids[1]
    kept = {row["entry_id"] for row in entries}
    assert ids[0] not in kept
    assert ids[1] in kept

    client = TestClient(app)
    removed = client.delete(f"/api/history/{ids[-1]}")
    assert removed.status_code == 200, removed.text
    assert client.get(f"/api/history/{ids[-1]}").status_code == 404
    assert client.get(f"/api/history/{ids[0]}").status_code == 404
    assert len(client.get("/api/history").json()["entries"]) == 49


def test_history_api_records_analyze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_DNA_MODELS_DIR", str(tmp_path))
    model = tmp_path / "once.gguf"
    write_minimal_gguf(model)
    client = TestClient(app)
    analyzed = client.post("/api/analyze", json={"path": str(model)})
    assert analyzed.status_code == 200, analyzed.text
    listed = client.get("/api/history")
    assert listed.status_code == 200
    rows = listed.json()["entries"]
    assert len(rows) == 1
    assert rows[0]["kind"] == "analyze"
    assert rows[0]["label"] == model.name
    fetched = client.get(f"/api/history/{rows[0]['entry_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["result"]["job"]["status"] == "completed"
